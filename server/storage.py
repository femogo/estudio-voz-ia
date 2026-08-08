"""Guardado de ficheros subidos: por contenido, no por extensión.

La extensión de un fichero subido es una sugerencia del cliente, no un
hecho. Aquí se mira lo que hay dentro.

Nada se carga entero en memoria: Starlette vuelca cada parte a un fichero
temporal en cuanto pasa de 1 MB (y `config` lleva ese temporal a data/), y
de ahí se copia a trozos comprobando tamaño y espacio según se escribe.
"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import BinaryIO

from . import config
from .uploads import SubidaRechazada, demasiado_grande, hay_sitio, sin_espacio

TROZO = 4 * 1024 * 1024

# Cada cuántos bytes se vuelve a mirar el disco mientras se escribe.
CADA = 64 * 1024 * 1024

# Formatos que aceptamos, con la firma que los delata.
FORMATOS = {
    "wav": "WAV",
    "mp3": "MP3",
    "m4a": "M4A/AAC",
    "flac": "FLAC",
    "ogg": "OGG",
}


class SubidaInvalida(ValueError):
    pass


def formato_real(cabecera: bytes) -> str | None:
    """Identifica el formato por los primeros bytes. None si no lo reconoce."""
    if len(cabecera) < 12:
        return None

    if cabecera[:4] == b"RIFF" and cabecera[8:12] == b"WAVE":
        return "wav"
    if cabecera[:4] == b"fLaC":
        return "flac"
    if cabecera[:4] == b"OggS":
        return "ogg"
    if cabecera[4:8] == b"ftyp":
        marca = cabecera[8:12]
        if marca[:3] in (b"M4A", b"M4B", b"mp4") or marca in (b"isom", b"iso2", b"mp42", b"dash"):
            return "m4a"
        return None
    if cabecera[:3] == b"ID3":
        return "mp3"
    # MP3 sin etiqueta: sincronismo de trama 11 bits a uno.
    if cabecera[0] == 0xFF and (cabecera[1] & 0xE0) == 0xE0:
        return "mp3"
    return None


def _tamano(origen: BinaryIO) -> int | None:
    """Lo que ocupa sin leerlo, si se puede saber."""
    try:
        actual = origen.tell()
        origen.seek(0, 2)
        total = origen.tell()
        origen.seek(actual)
        return total
    except (OSError, AttributeError):
        return None


def guardar_audio(
    origen: BinaryIO,
    carpeta: Path,
    entidad: str,
    nombre_base: str = "original",
    nombre_original: str = "audio",
) -> tuple[Path, str]:
    """Vuelca un audio subido comprobando formato, tamaño y espacio.

    Devuelve (ruta, formato). Lanza SubidaInvalida si no es audio y
    SubidaRechazada si no cabe o no hay sitio.
    """
    limite = config.limite(entidad)

    # Si el fichero temporal sabe lo que ocupa, se decide antes de copiar.
    declarado = _tamano(origen)
    if declarado is not None:
        if declarado > limite.bytes:
            raise demasiado_grande(nombre_original, declarado, limite)
        if not hay_sitio(declarado):
            raise sin_espacio(declarado)

    carpeta.mkdir(parents=True, exist_ok=True)
    temporal = config.PARCIALES / f"{uuid.uuid4().hex}.parcial"

    formato: str | None = None
    total = 0
    proximo_control = CADA
    try:
        with temporal.open("wb") as destino:
            while True:
                trozo = origen.read(TROZO)
                if not trozo:
                    break

                if formato is None:
                    formato = formato_real(trozo[:32])
                    if formato is None:
                        raise SubidaInvalida(
                            "El contenido del fichero no es un audio reconocible. "
                            f"Se aceptan {', '.join(FORMATOS.values())}."
                        )

                total += len(trozo)
                # Red de seguridad: el tamaño declarado puede faltar o mentir.
                if total > limite.bytes:
                    raise demasiado_grande(nombre_original, total, limite)
                if total >= proximo_control:
                    if not hay_sitio(TROZO):
                        raise sin_espacio(total)
                    proximo_control += CADA

                destino.write(trozo)

        if formato is None or total == 0:
            raise SubidaInvalida("El fichero está vacío.")

        final = carpeta / f"{nombre_base}.{formato}"
        shutil.move(str(temporal), final)
        return final, formato
    finally:
        temporal.unlink(missing_ok=True)


def limpiar_parciales() -> int:
    """Un SIGKILL a media subida deja restos; con ficheros de 500 MB eso
    llena el disco en cuatro sustos. Sólo se toca lo que escribimos aquí."""
    borrados = 0
    for resto in config.PARCIALES.glob("*.parcial"):
        try:
            resto.unlink()
            borrados += 1
        except OSError:
            pass
    return borrados


def carpeta_perfil(perfil_id: str) -> Path:
    return config.PERFILES / perfil_id


def carpeta_salida(trabajo_id: str) -> Path:
    carpeta = config.SALIDAS / trabajo_id
    carpeta.mkdir(parents=True, exist_ok=True)
    return carpeta


__all__ = [
    "FORMATOS", "SubidaInvalida", "SubidaRechazada",
    "formato_real", "guardar_audio", "limpiar_parciales",
    "carpeta_perfil", "carpeta_salida",
]
