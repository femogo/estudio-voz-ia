"""Guardia de subidas: corta antes de leer el cuerpo.

Sin esto, un envío de 3 GB se recibe entero y se rechaza al final, después
de haber ocupado el disco y el tiempo del usuario. Aquí se mira la
cabecera Content-Length y se responde 413 sin llegar a leer nada.

El límite exacto por fichero se aplica luego en `storage`, que es donde se
conoce el tamaño real de cada uno; esta capa pone el techo del envío.
"""

from __future__ import annotations

import json
import logging
import shutil
from typing import Any

from . import config

log = logging.getLogger("musica.subidas")

METODOS_CON_CUERPO = {"POST", "PUT", "PATCH"}


def legible(n: float) -> str:
    """Tamaño en algo que se pueda leer de un vistazo."""
    for unidad in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unidad == "TB":
            entero = unidad in ("B", "KB")
            return f"{n:.0f} {unidad}" if entero else f"{n:.1f} {unidad}".replace(".", ",")
        n /= 1024
    return f"{n:.1f} TB"


def espacio_libre() -> int:
    return shutil.disk_usage(config.DATA).free


def hay_sitio(bytes_necesarios: int) -> bool:
    return espacio_libre() - bytes_necesarios >= config.MARGEN_DISCO


class SubidaRechazada(Exception):
    """Lleva encima todo lo que la interfaz necesita para explicarse."""

    def __init__(self, codigo: int, mensaje: str, **datos: Any) -> None:
        super().__init__(mensaje)
        self.codigo = codigo
        self.detalle = {"mensaje": mensaje, **datos}


def demasiado_grande(fichero: str, tamano: int, limite: config.LimiteSubida) -> SubidaRechazada:
    return SubidaRechazada(
        413,
        f"«{fichero}» ocupa {legible(tamano)} y el máximo por fichero es "
        f"{legible(limite.bytes)}.",
        fichero=fichero,
        tamano=tamano,
        tamano_legible=legible(tamano),
        maximo=limite.bytes,
        maximo_legible=legible(limite.bytes),
        entidad=limite.entidad,
    )


def sin_espacio(necesarios: int) -> SubidaRechazada:
    libre = espacio_libre()
    return SubidaRechazada(
        507,
        f"No hay sitio en disco: hacen falta {legible(necesarios)} y quedan "
        f"{legible(libre)}, de los que se reservan {legible(config.MARGEN_DISCO)}.",
        necesarios=necesarios,
        necesarios_legible=legible(necesarios),
        libre=libre,
        libre_legible=legible(libre),
        margen=config.MARGEN_DISCO,
    )


class GuardiaDeSubidas:
    """Middleware ASGI. Va por delante de todo, sin tocar el cuerpo."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope.get("method") not in METODOS_CON_CUERPO:
            await self.app(scope, receive, send)
            return

        limite = config.limite_de_ruta(scope.get("path", ""))
        if limite is None:
            await self.app(scope, receive, send)
            return

        cabeceras = {k.decode("latin-1").lower(): v.decode("latin-1")
                     for k, v in scope.get("headers", [])}
        try:
            longitud = int(cabeceras.get("content-length", "0"))
        except ValueError:
            longitud = 0

        rechazo: SubidaRechazada | None = None
        if longitud > limite.bytes_peticion:
            rechazo = SubidaRechazada(
                413,
                f"El envío ocupa {legible(longitud)}. El máximo es "
                f"{legible(limite.bytes)} por fichero y {limite.ficheros} ficheros "
                f"por envío ({legible(limite.bytes_peticion)} en total).",
                tamano=longitud,
                tamano_legible=legible(longitud),
                maximo=limite.bytes,
                maximo_legible=legible(limite.bytes),
                maximo_peticion=limite.bytes_peticion,
                maximo_peticion_legible=legible(limite.bytes_peticion),
                ficheros=limite.ficheros,
                entidad=limite.entidad,
            )
        elif longitud and not hay_sitio(longitud):
            rechazo = sin_espacio(longitud)

        if rechazo is None:
            await self.app(scope, receive, send)
            return

        log.warning("Subida rechazada (%d): %s", rechazo.codigo, rechazo.detalle["mensaje"])
        cuerpo = json.dumps({"detail": rechazo.detalle}).encode()
        await send({
            "type": "http.response.start",
            "status": rechazo.codigo,
            "headers": [
                (b"content-type", b"application/json; charset=utf-8"),
                (b"content-length", str(len(cuerpo)).encode()),
                # Sin esto el navegador puede seguir empujando gigabytes
                # contra una conexión que ya no los quiere.
                (b"connection", b"close"),
            ],
        })
        await send({"type": "http.response.body", "body": cuerpo})
