"""Endpoints genéricos de trabajos. Los usa cualquier módulo."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse

from . import config
from .jobs import TrabajoDesconocido, TrabajoEnCurso, cola

router = APIRouter(prefix="/api/jobs", tags=["trabajos"])


def _con_detalle(trabajo) -> dict:
    """El trabajo más lo que sólo existe en vivo: época, etapa, restante."""
    datos = trabajo.como_dict()
    detalle = cola.detalle(trabajo.id)
    if detalle:
        datos["detalle"] = detalle
    return datos


@router.get("")
def listar(tipo: str | None = None, limite: int = 100) -> dict:
    limite = max(1, min(limite, 500))
    # Quien abre la página a media faena tiene que ver por qué época va,
    # no esperar al siguiente evento del SSE.
    return {"trabajos": [_con_detalle(t) for t in cola.listar(tipo, limite)]}


@router.get("/stream")
async def stream(peticion: Request) -> StreamingResponse:
    """Progreso en directo por SSE."""
    suscripcion = cola.suscribir()

    async def eventos() -> AsyncIterator[str]:
        try:
            # Estado inicial, para que quien se conecte no empiece a ciegas.
            for trabajo in reversed(cola.listar(limite=25)):
                yield f"data: {json.dumps({'evento': 'trabajo', **trabajo.como_dict()})}\n\n"

            while not cola.apagando():
                if await peticion.is_disconnected():
                    break
                try:
                    dato = await asyncio.wait_for(suscripcion.get(), timeout=5)
                except asyncio.TimeoutError:
                    yield ": latido\n\n"  # mantiene viva la conexión
                    continue
                if dato.get("evento") == "apagando":
                    break
                yield f"data: {json.dumps(dato)}\n\n"
        finally:
            cola.desuscribir(suscripcion)

    return StreamingResponse(
        eventos(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no",
                 "Connection": "keep-alive"},
    )


@router.get("/{trabajo_id}")
def obtener(trabajo_id: str) -> dict:
    try:
        return _con_detalle(cola.obtener(trabajo_id))
    except TrabajoDesconocido:
        raise HTTPException(404, "No existe ese trabajo")


@router.post("/{trabajo_id}/cancelar")
def cancelar(trabajo_id: str) -> dict:
    """Pide parar. El trabajo sale en el siguiente punto seguro, no de golpe."""
    try:
        return cola.cancelar(trabajo_id).como_dict()
    except TrabajoDesconocido:
        raise HTTPException(404, "No existe ese trabajo")


@router.get("/{trabajo_id}/ficheros")
def ficheros(trabajo_id: str) -> dict:
    """Todo lo que ha producido el trabajo, no sólo su resultado principal.

    Una síntesis deja un wav y ya está; una canción deja la mezcla, cada
    stem y la voz convertida. El endpoint es genérico: lo que haya en la
    carpeta de salida.
    """
    try:
        trabajo = cola.obtener(trabajo_id)
    except TrabajoDesconocido:
        raise HTTPException(404, "No existe ese trabajo")

    carpeta = config.SALIDAS / trabajo_id
    principal = Path(trabajo.resultado).name if trabajo.resultado else None
    salida = []
    if carpeta.is_dir():
        for ruta in sorted(carpeta.iterdir()):
            if ruta.is_file() and not ruta.name.startswith("."):
                salida.append({
                    "nombre": ruta.name,
                    "bytes": ruta.stat().st_size,
                    "principal": ruta.name == principal,
                })
    return {"ficheros": salida}


@router.get("/{trabajo_id}/ficheros/{nombre}")
def fichero(trabajo_id: str, nombre: str, descargar: bool = False) -> FileResponse:
    try:
        cola.obtener(trabajo_id)
    except TrabajoDesconocido:
        raise HTTPException(404, "No existe ese trabajo")

    carpeta = (config.SALIDAS / trabajo_id).resolve()
    ruta = (carpeta / nombre).resolve()
    # El nombre viene de la URL: se comprueba que no se salga de la carpeta.
    if not ruta.is_file() or carpeta not in ruta.parents:
        raise HTTPException(404, "Ese trabajo no ha producido ese fichero")

    return FileResponse(
        ruta,
        media_type="audio/wav",
        filename=f"{trabajo_id}-{ruta.name}" if descargar else None,
    )


@router.get("/{trabajo_id}/resultado")
def resultado(trabajo_id: str, descargar: bool = False) -> FileResponse:
    try:
        trabajo = cola.obtener(trabajo_id)
    except TrabajoDesconocido:
        raise HTTPException(404, "No existe ese trabajo")

    if not trabajo.resultado:
        raise HTTPException(409, "Ese trabajo todavía no ha producido nada")

    ruta = Path(trabajo.resultado)
    if not ruta.is_file():
        raise HTTPException(410, "El resultado ya no está en disco")

    return FileResponse(
        ruta,
        media_type="audio/wav",
        filename=f"{trabajo_id}{ruta.suffix}" if descargar else None,
    )


@router.delete("/{trabajo_id}")
def borrar(trabajo_id: str) -> dict:
    try:
        cola.borrar(trabajo_id)
    except TrabajoDesconocido:
        raise HTTPException(404, "No existe ese trabajo")
    except TrabajoEnCurso:
        raise HTTPException(
            409, "El trabajo se está ejecutando en la GPU; espera a que termine."
        )
    return {"borrado": trabajo_id}
