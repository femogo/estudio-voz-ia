"""Cola de trabajos del estudio.

Un solo worker y ejecución estrictamente secuencial: hay una GPU de 8 GB y
dos trabajos a la vez sólo consiguen que ninguno quepa. El estado vive en
SQLite, así que sobrevive a un reinicio del servidor; los trabajos que se
quedaron 'en_curso' al morir el proceso se marcan como fallidos al arrancar.

Los módulos registran un manejador por tipo:

    cola.registrar("voz.sintesis", sintetizar)

    def sintetizar(trabajo: Trabajo, progreso: Progreso) -> str:
        progreso.paso(10, "Cargando el modelo")
        ...
        return str(ruta_del_resultado)
"""

from __future__ import annotations

import asyncio
import json
import logging
import queue
import shutil
import threading
import traceback
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from . import config, db

log = logging.getLogger("musica.cola")

PENDIENTE = "pendiente"
EN_CURSO = "en_curso"
TERMINADO = "terminado"
FALLIDO = "fallido"
CANCELADO = "cancelado"

# Estados en los que un trabajo ya no se moverá.
CERRADOS = (TERMINADO, FALLIDO, CANCELADO)


def _ahora() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class TrabajoEnCurso(Exception):
    """Se ha intentado borrar un trabajo que la GPU está ejecutando."""


class TrabajoDesconocido(Exception):
    pass


class Cancelado(Exception):
    """Lo lanza un manejador al ver que le han pedido parar.

    No es un fallo: la cola lo distingue y marca el trabajo como cancelado,
    sin traza de error. Un manejador que sepa dejar restos a medias (pesos
    de un entrenamiento, un wav a medio escribir) debe limpiarlos antes de
    dejarlo salir; para eso está `Progreso.comprobar()`, que se llama en
    puntos donde el estado en disco es coherente.
    """


@dataclass(frozen=True)
class Trabajo:
    id: str
    tipo: str
    estado: str
    progreso: int
    mensaje: str
    entrada: dict[str, Any] = field(default_factory=dict)
    resultado: str | None = None
    error: str | None = None
    creado: str = ""
    iniciado: str | None = None
    terminado: str | None = None

    @classmethod
    def de_fila(cls, fila) -> Trabajo:
        return cls(
            id=fila["id"],
            tipo=fila["tipo"],
            estado=fila["estado"],
            progreso=fila["progreso"],
            mensaje=fila["mensaje"],
            entrada=json.loads(fila["entrada"] or "{}"),
            resultado=fila["resultado"],
            error=fila["error"],
            creado=fila["creado"],
            iniciado=fila["iniciado"],
            terminado=fila["terminado"],
        )

    def como_dict(self) -> dict[str, Any]:
        d = {
            "id": self.id,
            "tipo": self.tipo,
            "estado": self.estado,
            "progreso": self.progreso,
            "mensaje": self.mensaje,
            "entrada": self.entrada,
            "error": self.error,
            "creado": self.creado,
            "iniciado": self.iniciado,
            "terminado": self.terminado,
        }
        # La ruta en disco no sale al exterior; se sirve por endpoint.
        d["tiene_resultado"] = bool(self.resultado)
        return d


class Progreso:
    """Lo que un manejador usa para contar por dónde va y para saber si le
    han pedido parar."""

    def __init__(self, cola: Cola, trabajo_id: str) -> None:
        self._cola = cola
        self._id = trabajo_id
        self._ultimo = -1
        self._detalle: dict[str, Any] = {}

    def paso(self, porcentaje: float, mensaje: str | None = None,
             **detalle: Any) -> None:
        pct = max(0, min(100, int(porcentaje)))
        if detalle:
            # Lo que no cabe en un porcentaje: época actual, tiempo
            # restante estimado, etapa... Viaja con el trabajo hasta la
            # interfaz por el mismo SSE.
            self._detalle.update(detalle)
            self._cola._detalles[self._id] = dict(self._detalle)
        # Evita machacar la base de datos con la misma cifra repetida.
        if pct == self._ultimo and mensaje is None and not detalle:
            return
        self._ultimo = pct
        self._cola._actualizar(self._id, progreso=pct, mensaje=mensaje)

    def cancelado(self) -> bool:
        return self._cola._cancelacion_pedida(self._id)

    def comprobar(self) -> None:
        """Sale del manejador si han pedido cancelar.

        Se llama sólo donde lo que hay en disco está entero: entre épocas,
        entre bloques de audio. Así cancelar nunca deja un checkpoint a
        medio escribir.
        """
        if self.cancelado():
            raise Cancelado()


class Cola:
    def __init__(self) -> None:
        self._manejadores: dict[str, Callable[[Trabajo, Progreso], str | None]] = {}
        self._pendientes: queue.Queue[str] = queue.Queue()
        self._hilo: threading.Thread | None = None
        self._parar = threading.Event()
        self._en_curso: str | None = None
        self._suscriptores: set[asyncio.Queue] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._candado = threading.Lock()
        # Ids con cancelación pedida. El worker los mira; no los mata.
        self._cancelar: set[str] = set()
        # Detalle extra del trabajo en curso (época, etapa, tiempo restante).
        # No va a SQLite: cambia cada pocos segundos y sólo importa en vivo.
        self._detalles: dict[str, dict[str, Any]] = {}

    # ── registro ──────────────────────────────────────────────────────

    def registrar(self, tipo: str, manejador: Callable[[Trabajo, Progreso], str | None]) -> None:
        self._manejadores[tipo] = manejador

    # ── ciclo de vida ─────────────────────────────────────────────────

    def arrancar(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._recuperar()
        self._hilo = threading.Thread(target=self._bucle, name="cola", daemon=True)
        self._hilo.start()

    def parar(self) -> None:
        self._parar.set()
        self._pendientes.put("")  # despierta al worker
        # Cierra los SSE abiertos. Ojo: uvicorn espera a las conexiones
        # ANTES de ejecutar el cierre del ciclo de vida, así que en un
        # apagado suyo esto llega tarde y quien corta de verdad es
        # --timeout-graceful-shutdown. Sin ese margen, un navegador con la
        # página abierta deja el proceso vivo y la VRAM ocupada.
        self._emitir_bruto({"evento": "apagando"})

    def apagando(self) -> bool:
        return self._parar.is_set()

    def _recuperar(self) -> None:
        """El proceso murió a medias: nadie estaba ejecutando nada."""
        con = db.conexion()
        motivo = "El servidor se reinició mientras el trabajo estaba en curso."
        huerfanos = con.execute(
            "UPDATE trabajos SET estado=?, mensaje=?, error=?, terminado=?"
            " WHERE estado=? RETURNING id",
            (FALLIDO, motivo, motivo, _ahora(), EN_CURSO),
        ).fetchall()
        if huerfanos:
            log.warning("%d trabajo(s) en curso marcados como fallidos tras el reinicio",
                        len(huerfanos))

        for fila in con.execute(
            "SELECT id FROM trabajos WHERE estado=? ORDER BY creado", (PENDIENTE,)
        ).fetchall():
            self._pendientes.put(fila["id"])

    # ── API pública ───────────────────────────────────────────────────

    def encolar(self, tipo: str, entrada: dict[str, Any], mensaje: str = "En espera") -> Trabajo:
        if tipo not in self._manejadores:
            raise TrabajoDesconocido(f"No hay manejador para el tipo '{tipo}'")

        trabajo_id = uuid.uuid4().hex[:12]
        db.conexion().execute(
            "INSERT INTO trabajos (id, tipo, estado, progreso, mensaje, entrada, creado)"
            " VALUES (?,?,?,?,?,?,?)",
            (trabajo_id, tipo, PENDIENTE, 0, mensaje, json.dumps(entrada), _ahora()),
        )
        self._pendientes.put(trabajo_id)
        trabajo = self.obtener(trabajo_id)
        self._emitir(trabajo)
        return trabajo

    def obtener(self, trabajo_id: str) -> Trabajo:
        fila = db.conexion().execute(
            "SELECT * FROM trabajos WHERE id=?", (trabajo_id,)
        ).fetchone()
        if fila is None:
            raise TrabajoDesconocido(trabajo_id)
        return Trabajo.de_fila(fila)

    def listar(self, tipo: str | None = None, limite: int = 100) -> list[Trabajo]:
        sql = "SELECT * FROM trabajos"
        args: list[Any] = []
        if tipo:
            sql += " WHERE tipo=?"
            args.append(tipo)
        sql += " ORDER BY creado DESC LIMIT ?"
        args.append(limite)
        return [Trabajo.de_fila(f) for f in db.conexion().execute(sql, args).fetchall()]

    def cancelar(self, trabajo_id: str) -> Trabajo:
        """Pide parar. Si aún no había empezado, se corta de inmediato.

        Un trabajo en curso no se mata: se le pide, y él sale por su
        propio pie en el siguiente punto seguro. Matar el hilo dejaría a
        medias justo lo que no debe quedarse a medias —un checkpoint del
        entrenamiento, un modelo en la VRAM— y además el worker es único.
        """
        trabajo = self.obtener(trabajo_id)
        if trabajo.estado in CERRADOS:
            return trabajo

        if trabajo.estado == PENDIENTE:
            self._actualizar(trabajo_id, estado=CANCELADO, mensaje="Cancelado antes de empezar",
                             terminado=_ahora())
            return self.obtener(trabajo_id)

        with self._candado:
            self._cancelar.add(trabajo_id)
        self._actualizar(trabajo_id, mensaje="Cancelando…")
        log.info("Cancelación pedida para el trabajo %s", trabajo_id)
        return self.obtener(trabajo_id)

    def _cancelacion_pedida(self, trabajo_id: str) -> bool:
        with self._candado:
            return trabajo_id in self._cancelar

    def detalle(self, trabajo_id: str) -> dict[str, Any]:
        return self._detalles.get(trabajo_id, {})

    def borrar(self, trabajo_id: str) -> None:
        trabajo = self.obtener(trabajo_id)
        if trabajo.estado == EN_CURSO:
            raise TrabajoEnCurso(trabajo_id)

        db.conexion().execute("DELETE FROM trabajos WHERE id=?", (trabajo_id,))
        # Se lleva por delante lo que hubiera producido.
        carpeta = config.SALIDAS / trabajo_id
        if carpeta.is_dir():
            shutil.rmtree(carpeta, ignore_errors=True)
        self._emitir_bruto({"evento": "borrado", "id": trabajo_id})

    def longitud(self) -> int:
        fila = db.conexion().execute(
            "SELECT COUNT(*) AS n FROM trabajos WHERE estado IN (?,?)", (PENDIENTE, EN_CURSO)
        ).fetchone()
        return fila["n"]

    def en_curso(self) -> str | None:
        return self._en_curso

    # ── suscripción para SSE ──────────────────────────────────────────

    def suscribir(self) -> asyncio.Queue:
        cola = asyncio.Queue(maxsize=200)
        with self._candado:
            self._suscriptores.add(cola)
        return cola

    def desuscribir(self, cola: asyncio.Queue) -> None:
        with self._candado:
            self._suscriptores.discard(cola)

    def _emitir(self, trabajo: Trabajo) -> None:
        dato = {"evento": "trabajo", **trabajo.como_dict()}
        detalle = self._detalles.get(trabajo.id)
        if detalle:
            dato["detalle"] = detalle
        self._emitir_bruto(dato)

    def _emitir_bruto(self, dato: dict[str, Any]) -> None:
        """Del hilo del worker al bucle de asyncio, que es donde viven los SSE."""
        loop = self._loop
        if loop is None or loop.is_closed():
            return

        def repartir() -> None:
            with self._candado:
                destinos = list(self._suscriptores)
            for cola in destinos:
                try:
                    cola.put_nowait(dato)
                except asyncio.QueueFull:
                    pass  # un cliente lento no bloquea a la GPU

        try:
            loop.call_soon_threadsafe(repartir)
        except RuntimeError:
            pass

    # ── worker ────────────────────────────────────────────────────────

    def _actualizar(self, trabajo_id: str, **campos: Any) -> None:
        campos = {k: v for k, v in campos.items() if v is not None}
        if not campos:
            return
        asignaciones = ", ".join(f"{k}=?" for k in campos)
        db.conexion().execute(
            f"UPDATE trabajos SET {asignaciones} WHERE id=?",
            (*campos.values(), trabajo_id),
        )
        try:
            self._emitir(self.obtener(trabajo_id))
        except TrabajoDesconocido:
            pass

    def _bucle(self) -> None:
        while not self._parar.is_set():
            trabajo_id = self._pendientes.get()
            if self._parar.is_set() or not trabajo_id:
                break
            try:
                self._ejecutar(trabajo_id)
            except Exception:
                log.exception("El worker ha fallado con el trabajo %s", trabajo_id)

    def _ejecutar(self, trabajo_id: str) -> None:
        try:
            trabajo = self.obtener(trabajo_id)
        except TrabajoDesconocido:
            return  # lo borraron mientras esperaba
        if trabajo.estado != PENDIENTE:
            return

        self._en_curso = trabajo_id
        self._actualizar(trabajo_id, estado=EN_CURSO, iniciado=_ahora(),
                         mensaje="Empezando", progreso=1)
        log.info("Trabajo %s (%s) en curso", trabajo_id, trabajo.tipo)

        progreso = Progreso(self, trabajo_id)
        try:
            resultado = self._manejadores[trabajo.tipo](trabajo, progreso)
        except Cancelado:
            log.info("Trabajo %s cancelado a petición", trabajo_id)
            self._actualizar(
                trabajo_id,
                estado=CANCELADO,
                mensaje="Cancelado",
                terminado=_ahora(),
            )
        except Exception as exc:
            traza = traceback.format_exc()
            log.error("Trabajo %s fallido: %s\n%s", trabajo_id, exc, traza)
            self._actualizar(
                trabajo_id,
                estado=FALLIDO,
                mensaje=_mensaje_de_error(exc),
                error=traza,
                terminado=_ahora(),
            )
        else:
            self._actualizar(
                trabajo_id,
                estado=TERMINADO,
                progreso=100,
                mensaje="Terminado",
                resultado=str(resultado) if resultado else "",
                terminado=_ahora(),
            )
            log.info("Trabajo %s terminado", trabajo_id)
        finally:
            self._en_curso = None
            with self._candado:
                self._cancelar.discard(trabajo_id)
            self._detalles.pop(trabajo_id, None)


def _mensaje_de_error(exc: Exception) -> str:
    """Lo que ve el usuario. La traza completa se guarda aparte."""
    texto = str(exc).strip()
    return texto[:400] if texto else exc.__class__.__name__


cola = Cola()
