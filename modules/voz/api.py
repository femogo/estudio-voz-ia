"""Módulo de voz: perfiles, síntesis y biblioteca."""

from __future__ import annotations

import json
import logging
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from server import config, db, storage
from server.jobs import Progreso, Trabajo, cola
from server.models import gestor
from server.storage import SubidaInvalida
from server.uploads import SubidaRechazada

from . import analysis
from .engine import MotorChatterbox, MotorVoz, Parametros, trocear

log = logging.getLogger("musica.voz")

router = APIRouter(prefix="/api/voz", tags=["voz"])

TIPO_SINTESIS = "voz.sintesis"
MODELO = "voz"
ENTIDAD = "voz.muestra"

# Nueve minutos de wav sin pérdidas son unos 83 MB, y hay quien sube la
# grabación entera de una sesión. El guardia usa estas rutas para cortar
# los envíos que no caben antes de leerlos.
LIMITE = config.registrar_subida(
    ENTIDAD, mb=500, ficheros=8, rutas=("/api/voz/perfiles",),
)


def _ahora() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _id() -> str:
    return uuid.uuid4().hex[:12]


# ── perfiles ──────────────────────────────────────────────────────────


def _muestras_de(perfil_id: str) -> list[dict[str, Any]]:
    filas = db.conexion().execute(
        "SELECT * FROM muestras WHERE perfil=? ORDER BY creado", (perfil_id,)
    ).fetchall()
    return [
        {
            "id": f["id"],
            "original": f["original"],
            "veredicto": f["veredicto"],
            "analisis": json.loads(f["analisis"] or "{}"),
            "creado": f["creado"],
            # Si se guardó el audio tal cual llegó, esta muestra sirve
            # además para entrenar una voz en el módulo de canto.
            "material": bool(f["material"] and Path(f["material"]).is_file()),
        }
        for f in filas
    ]


def _perfil_dict(fila) -> dict[str, Any]:
    muestras = _muestras_de(fila["id"])
    return {
        "id": fila["id"],
        "nombre": fila["nombre"],
        "notas": fila["notas"],
        "creado": fila["creado"],
        "muestras": muestras,
        "usable": any(m["veredicto"] != analysis.INSERVIBLE for m in muestras),
    }


@router.get("/perfiles")
def listar_perfiles() -> dict:
    filas = db.conexion().execute("SELECT * FROM perfiles ORDER BY creado DESC").fetchall()
    return {"perfiles": [_perfil_dict(f) for f in filas]}


@router.get("/perfiles/{perfil_id}")
def ver_perfil(perfil_id: str) -> dict:
    fila = db.conexion().execute("SELECT * FROM perfiles WHERE id=?", (perfil_id,)).fetchone()
    if fila is None:
        raise HTTPException(404, "No existe ese perfil")
    return _perfil_dict(fila)


@router.post("/perfiles", status_code=201)
def crear_perfil(
    nombre: str = Form(...),
    notas: str = Form(""),
    ficheros: list[UploadFile] = File(...),
) -> dict:
    nombre = nombre.strip()
    if not nombre:
        raise HTTPException(422, "El perfil necesita un nombre")

    perfil_id = _id()
    db.conexion().execute(
        "INSERT INTO perfiles (id, nombre, notas, creado) VALUES (?,?,?,?)",
        (perfil_id, nombre[:80], notas.strip()[:400], _ahora()),
    )
    try:
        resultado = _añadir_muestras(perfil_id, ficheros)
    except Exception:
        db.conexion().execute("DELETE FROM perfiles WHERE id=?", (perfil_id,))
        shutil.rmtree(storage.carpeta_perfil(perfil_id), ignore_errors=True)
        raise
    return {"perfil": ver_perfil(perfil_id), "rechazados": resultado["rechazados"]}


@router.post("/perfiles/{perfil_id}/muestras")
def añadir_muestras(perfil_id: str, ficheros: list[UploadFile] = File(...)) -> dict:
    ver_perfil(perfil_id)  # 404 si no existe
    resultado = _añadir_muestras(perfil_id, ficheros)
    return {"perfil": ver_perfil(perfil_id), "rechazados": resultado["rechazados"]}


def _añadir_muestras(perfil_id: str, ficheros: list[UploadFile]) -> dict[str, Any]:
    if len(ficheros) > LIMITE.ficheros:
        raise HTTPException(413, {
            "mensaje": f"Has enviado {len(ficheros)} ficheros y el máximo por envío "
                       f"es {LIMITE.ficheros}.",
            "ficheros": len(ficheros),
            "maximo_ficheros": LIMITE.ficheros,
        })

    carpeta = storage.carpeta_perfil(perfil_id)
    rechazados: list[dict[str, Any]] = []
    aceptados = 0
    codigo_peor = 422

    for subido in ficheros:
        nombre_original = (subido.filename or "audio")[:120]
        muestra_id = _id()
        crudo: Path | None = None
        try:
            crudo, _formato = storage.guardar_audio(
                subido.file, carpeta, ENTIDAD,
                nombre_base=f"{muestra_id}.material", nombre_original=nombre_original,
            )
            informe = analysis.analizar(crudo)
            destino = carpeta / f"{muestra_id}.wav"
            analysis.normalizar(crudo, destino)
        except SubidaRechazada as exc:
            # Demasiado grande o sin espacio: el detalle lleva las cifras.
            rechazados.append({"fichero": nombre_original, "motivo": str(exc), **exc.detalle})
            codigo_peor = exc.codigo
            if crudo is not None:
                crudo.unlink(missing_ok=True)
            continue
        except (SubidaInvalida, analysis.AudioIlegible) as exc:
            rechazados.append({"fichero": nombre_original, "motivo": str(exc)})
            if crudo is not None:
                crudo.unlink(missing_ok=True)
            continue
        except Exception as exc:
            log.exception("Fallo analizando %s", nombre_original)
            rechazados.append({"fichero": nombre_original, "motivo": f"No se ha podido procesar: {exc}"})
            if crudo is not None:
                crudo.unlink(missing_ok=True)
            continue

        # El original se queda. Antes se borraba en cuanto estaba la
        # referencia de 24 kHz, que es cuanto necesita Chatterbox; pero
        # entrenar una voz de canto pide minutos de audio y la banda alta
        # que ese remuestreo se lleva por delante, así que el material de
        # partida hay que conservarlo tal y como llegó.
        db.conexion().execute(
            "INSERT INTO muestras (id, perfil, fichero, original, material,"
            " analisis, veredicto, creado) VALUES (?,?,?,?,?,?,?,?)",
            (muestra_id, perfil_id, str(destino), nombre_original, str(crudo),
             json.dumps(informe.como_dict()), informe.veredicto, _ahora()),
        )
        aceptados += 1

    if aceptados == 0 and rechazados:
        raise HTTPException(codigo_peor, {"mensaje": "No se ha podido usar ningún fichero",
                                          "rechazados": rechazados})
    return {"aceptados": aceptados, "rechazados": rechazados}


@router.delete("/perfiles/{perfil_id}")
def borrar_perfil(perfil_id: str) -> dict:
    ver_perfil(perfil_id)
    db.conexion().execute("DELETE FROM muestras WHERE perfil=?", (perfil_id,))
    db.conexion().execute("DELETE FROM perfiles WHERE id=?", (perfil_id,))
    shutil.rmtree(storage.carpeta_perfil(perfil_id), ignore_errors=True)
    return {"borrado": perfil_id}


@router.delete("/perfiles/{perfil_id}/muestras/{muestra_id}")
def borrar_muestra(perfil_id: str, muestra_id: str) -> dict:
    fila = db.conexion().execute(
        "SELECT * FROM muestras WHERE id=? AND perfil=?", (muestra_id, perfil_id)
    ).fetchone()
    if fila is None:
        raise HTTPException(404, "No existe esa muestra")
    Path(fila["fichero"]).unlink(missing_ok=True)
    if fila["material"]:
        Path(fila["material"]).unlink(missing_ok=True)
    db.conexion().execute("DELETE FROM muestras WHERE id=?", (muestra_id,))
    return {"borrado": muestra_id}


@router.get("/perfiles/{perfil_id}/muestras/{muestra_id}/audio")
def audio_muestra(perfil_id: str, muestra_id: str) -> FileResponse:
    fila = db.conexion().execute(
        "SELECT * FROM muestras WHERE id=? AND perfil=?", (muestra_id, perfil_id)
    ).fetchone()
    if fila is None:
        raise HTTPException(404, "No existe esa muestra")
    ruta = Path(fila["fichero"])
    if not ruta.is_file():
        raise HTTPException(410, "El audio ya no está en disco")
    return FileResponse(ruta, media_type="audio/wav")


def _mejor_muestra(perfil_id: str, muestra_id: str | None = None) -> Path:
    """La referencia que se usará: la elegida, o la mejor que haya."""
    muestras = db.conexion().execute(
        "SELECT * FROM muestras WHERE perfil=?", (perfil_id,)
    ).fetchall()
    if not muestras:
        raise HTTPException(422, "El perfil no tiene ningún audio de referencia")

    if muestra_id:
        elegida = next((m for m in muestras if m["id"] == muestra_id), None)
        if elegida is None:
            raise HTTPException(404, "Esa muestra no es de este perfil")
        return Path(elegida["fichero"])

    orden = {analysis.UTILIZABLE: 0, analysis.MEJORABLE: 1, analysis.INSERVIBLE: 2}

    def puntuar(m) -> tuple[int, float]:
        info = json.loads(m["analisis"] or "{}")
        # A igualdad de veredicto, la que más se acerque a 15 s.
        distancia = abs(info.get("duracion_s", 0) - 15)
        return orden.get(m["veredicto"], 3), distancia

    mejor = min(muestras, key=puntuar)
    if mejor["veredicto"] == analysis.INSERVIBLE:
        raise HTTPException(
            422, "Todas las muestras del perfil están marcadas como inservibles. "
                 "Sube una grabación mejor antes de sintetizar."
        )
    return Path(mejor["fichero"])


# ── síntesis ──────────────────────────────────────────────────────────


class PeticionSintesis(BaseModel):
    texto: str
    perfil: str
    muestra: str | None = None
    velocidad: float = Field(1.0, ge=0.6, le=1.6)
    semilla: int | None = None
    expresividad: float = Field(0.5, ge=0.25, le=1.0)
    guia: float = Field(0.5, ge=0.0, le=1.0)


@router.post("/sintesis", status_code=202)
def sintetizar(peticion: PeticionSintesis) -> dict:
    texto = peticion.texto.strip()
    if not texto:
        raise HTTPException(422, "No hay texto que leer")
    if len(texto) > config.MAX_CARACTERES:
        raise HTTPException(
            422, f"El texto supera los {config.MAX_CARACTERES} caracteres."
        )

    perfil = ver_perfil(peticion.perfil)
    referencia = _mejor_muestra(peticion.perfil, peticion.muestra)
    fragmentos = trocear(texto)

    trabajo = cola.encolar(
        TIPO_SINTESIS,
        {
            "texto": texto,
            "perfil": peticion.perfil,
            "perfil_nombre": perfil["nombre"],
            "referencia": str(referencia),
            "fragmentos": len(fragmentos),
            "velocidad": peticion.velocidad,
            "semilla": peticion.semilla,
            "expresividad": peticion.expresividad,
            "guia": peticion.guia,
        },
        mensaje=f"En espera · {len(fragmentos)} fragmento(s)",
    )
    return trabajo.como_dict()


def _cargar_motor() -> MotorVoz:
    return MotorChatterbox.cargar()


def _manejar_sintesis(trabajo: Trabajo, progreso: Progreso) -> str:
    entrada = trabajo.entrada
    referencia = Path(entrada["referencia"])
    if not referencia.is_file():
        raise FileNotFoundError(
            "El audio de referencia ya no está en disco; el perfil pudo borrarse."
        )

    parametros = Parametros(
        velocidad=entrada.get("velocidad", 1.0),
        semilla=entrada.get("semilla"),
        expresividad=entrada.get("expresividad", 0.5),
        guia=entrada.get("guia", 0.5),
        idioma=config.IDIOMA,
    )
    destino = storage.carpeta_salida(trabajo.id) / "voz.wav"

    progreso.paso(3, "Cargando el modelo de voz")

    def avance(hechos: int, total: int, _texto: str) -> None:
        # El 8-92 % es la síntesis; lo de fuera es carga y escritura.
        progreso.paso(8 + 84 * hechos / max(total, 1),
                      f"Fragmento {min(hechos + 1, total)} de {total}")

    with gestor.usar(MODELO) as motor:
        progreso.paso(8, "Preparando la voz de referencia")
        motor.sintetizar(entrada["texto"], referencia, parametros, destino, avance)

    progreso.paso(96, "Guardando el audio")
    return str(destino)


def registrar() -> None:
    """Engancha el módulo a la infraestructura compartida."""
    gestor.registrar(MODELO, _cargar_motor)
    cola.registrar(TIPO_SINTESIS, _manejar_sintesis)
