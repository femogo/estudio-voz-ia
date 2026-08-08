"""Gestor de modelos: uno cargado a la vez, y fuera de la VRAM si nadie lo usa.

Con 8 GB no caben dos modelos grandes, así que cargar uno descarga el
anterior. Un vigilante libera la VRAM tras unos minutos sin uso, para que
la tarjeta quede disponible para lo que haga falta.

    gestor.registrar("voz", cargar_chatterbox)

    with gestor.usar("voz") as modelo:
        ...            # mientras dure el bloque, nadie lo descarga
"""

from __future__ import annotations

import gc
import logging
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from . import config

log = logging.getLogger("musica.modelos")


class SinVRAM(RuntimeError):
    """La GPU se ha quedado sin memoria. Lleva un mensaje para el usuario."""


def vram() -> dict[str, Any] | None:
    """Memoria de la GPU en MB, o None si no hay CUDA."""
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    libre, total = torch.cuda.mem_get_info()
    return {
        "total_mb": round(total / 2**20),
        "libre_mb": round(libre / 2**20),
        "usada_mb": round((total - libre) / 2**20),
    }


def _vram_texto() -> str:
    v = vram()
    return f"{v['usada_mb']}/{v['total_mb']} MB usados" if v else "sin GPU"


@contextmanager
def vigilar_memoria(que: str) -> Iterator[None]:
    """Traduce un desbordamiento de VRAM en algo que se pueda leer."""
    try:
        import torch
        oom = torch.cuda.OutOfMemoryError
    except ImportError:
        oom = ()

    try:
        yield
    except oom as exc:  # type: ignore[misc]
        liberar_vram()
        v = vram()
        libre = f"{v['libre_mb']} MB libres de {v['total_mb']} MB" if v else "desconocida"
        raise SinVRAM(
            f"No cabe en la GPU: {que}. Memoria tras liberar: {libre}. "
            "Prueba con un texto más corto, un audio de referencia de menos de 30 s, "
            "o espera a que termine lo que haya en la cola."
        ) from exc


def liberar_vram() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except ImportError:
        pass


class GestorModelos:
    def __init__(self, minutos_inactividad: int | None = None) -> None:
        self.minutos = (
            config.MINUTOS_INACTIVIDAD if minutos_inactividad is None else minutos_inactividad
        )
        self._cargadores: dict[str, Callable[[], Any]] = {}
        self._nombre: str | None = None
        self._modelo: Any = None
        self._ultimo_uso = 0.0
        self._cargado_en = 0.0
        self._candado = threading.RLock()
        self._vigilante: threading.Thread | None = None
        self._parar = threading.Event()

    def registrar(self, nombre: str, cargador: Callable[[], Any]) -> None:
        self._cargadores[nombre] = cargador

    @contextmanager
    def usar(self, nombre: str) -> Iterator[Any]:
        """Devuelve el modelo cargado y lo protege del vigilante mientras se usa."""
        if nombre not in self._cargadores:
            raise KeyError(f"Modelo '{nombre}' no registrado")

        with self._candado:
            if self._nombre != nombre:
                self._descargar_sin_candado()
                self._cargar(nombre)
            self._ultimo_uso = time.monotonic()
            try:
                yield self._modelo
            finally:
                self._ultimo_uso = time.monotonic()

    def _cargar(self, nombre: str) -> None:
        antes = _vram_texto()
        log.info("Cargando el modelo '%s'. VRAM antes: %s", nombre, antes)
        t0 = time.monotonic()

        with vigilar_memoria(f"cargar el modelo '{nombre}'"):
            self._modelo = self._cargadores[nombre]()

        self._nombre = nombre
        self._cargado_en = time.time()
        segundos = time.monotonic() - t0
        log.info("Modelo '%s' cargado en %.1f s. VRAM después: %s",
                 nombre, segundos, _vram_texto())

    def descargar(self) -> None:
        with self._candado:
            self._descargar_sin_candado()

    def _descargar_sin_candado(self) -> None:
        if self._modelo is None:
            return
        nombre, antes = self._nombre, _vram_texto()
        self._modelo = None
        self._nombre = None
        liberar_vram()
        log.info("Modelo '%s' descargado. VRAM antes: %s, después: %s",
                 nombre, antes, _vram_texto())

    # ── vigilante de inactividad ──────────────────────────────────────

    def arrancar(self) -> None:
        if self.minutos <= 0:
            log.info("Descarga por inactividad desactivada")
            return
        self._vigilante = threading.Thread(target=self._bucle, name="vigilante", daemon=True)
        self._vigilante.start()

    def parar(self) -> None:
        self._parar.set()

    def _bucle(self) -> None:
        limite = self.minutos * 60
        while not self._parar.wait(20):
            if self._modelo is None:
                continue
            if time.monotonic() - self._ultimo_uso < limite:
                continue
            # Si está en uso, el candado estará tomado: se reintenta luego.
            if not self._candado.acquire(blocking=False):
                continue
            try:
                if self._modelo is not None and time.monotonic() - self._ultimo_uso >= limite:
                    log.info("Modelo '%s' inactivo %d min: se descarga", self._nombre, self.minutos)
                    self._descargar_sin_candado()
            finally:
                self._candado.release()

    # ── estado ────────────────────────────────────────────────────────

    def estado(self) -> dict[str, Any]:
        inactivo = None
        if self._modelo is not None:
            inactivo = round(time.monotonic() - self._ultimo_uso)
        return {
            "cargado": self._nombre,
            "cargado_desde": self._cargado_en or None,
            "segundos_inactivo": inactivo,
            "minutos_inactividad": self.minutos,
        }


gestor = GestorModelos()
