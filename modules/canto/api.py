"""Módulo de canto: voces entrenadas, conversión de canciones y de voces secas."""

from __future__ import annotations

import json
import logging
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from server import config, db, storage
from server.jobs import Cancelado, Progreso, Trabajo, cola
from server.storage import SubidaInvalida
from server.uploads import SubidaRechazada

from . import dataset, engine, rvc, tono

log = logging.getLogger("musica.canto")

router = APIRouter(prefix="/api/canto", tags=["canto"])

TIPO_CANCION = "canto.cancion"
TIPO_VOZ = "canto.voz"
TIPO_ENTRENAR = "canto.entrenamiento"
ENTIDAD = "cancion.pista"

# Una canción entera en wav sin comprimir son unos 50 MB por minuto, y
# los stems que devuelve la separación pesan lo mismo cada uno. Quien
# sube una pista ya separada para convertirla directamente puede traer
# tranquilamente un wav de diez minutos, así que el techo de esta entidad
# no tiene nada que ver con el de una muestra de voz.
LIMITE = config.registrar_subida(
    ENTIDAD, mb=1500, ficheros=4,
    rutas=("/api/canto/canciones", "/api/canto/voces-secas"),
)

# Aviso legal de la interfaz. Una línea, sin sermón.
AVISO_LEGAL = (
    "Usa sólo voces tuyas o con permiso de quien las puso. Convertir la voz de "
    "una canción comercial no cambia sus derechos."
)


def _ahora() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _id() -> str:
    return uuid.uuid4().hex[:12]


# ── voces entrenadas ──────────────────────────────────────────────────


def _voz_dict(fila) -> dict[str, Any]:
    modelo = Path(fila["modelo"])
    return {
        "id": fila["id"],
        "nombre": fila["nombre"],
        "perfil": fila["perfil"],
        "epocas": fila["epocas"],
        "minutos": round(fila["minutos"], 1),
        "sample_rate": fila["sample_rate"],
        "tono": json.loads(fila["tono"] or "{}"),
        "estado": fila["estado"],
        "creado": fila["creado"],
        "lista": fila["estado"] == "lista" and modelo.is_file(),
    }


def _reconciliar() -> None:
    """Cierra las voces que se quedaron colgadas en «entrenando».

    Una voz sólo debe estar en ese estado mientras su trabajo esté vivo.
    Si el trabajo acabó, falló, se canceló o lo borraron, y aun así la
    voz sigue diciendo que se está entrenando, es que la limpieza no
    llegó a ejecutarse: pasa cuando se cancela un trabajo que todavía
    estaba en la cola, porque su manejador no llega a arrancar.
    """
    colgadas = db.conexion().execute(
        "SELECT v.id FROM voces v LEFT JOIN trabajos t ON t.id = v.trabajo"
        " WHERE v.estado='entrenando'"
        "   AND (t.id IS NULL OR t.estado NOT IN ('pendiente','en_curso'))"
    ).fetchall()
    for fila in colgadas:
        db.conexion().execute("UPDATE voces SET estado='fallida' WHERE id=?", (fila["id"],))
        shutil.rmtree(config.VOCES / fila["id"], ignore_errors=True)
        log.info("Voz %s estaba colgada en «entrenando» sin trabajo vivo", fila["id"])


@router.get("/voces")
def listar_voces() -> dict:
    _reconciliar()
    filas = db.conexion().execute("SELECT * FROM voces ORDER BY creado DESC").fetchall()
    return {"voces": [_voz_dict(f) for f in filas]}


@router.get("/voces/{voz_id}")
def ver_voz(voz_id: str) -> dict:
    fila = db.conexion().execute("SELECT * FROM voces WHERE id=?", (voz_id,)).fetchone()
    if fila is None:
        raise HTTPException(404, "No existe esa voz")
    return _voz_dict(fila)


@router.delete("/voces/{voz_id}")
def borrar_voz(voz_id: str) -> dict:
    ver_voz(voz_id)
    db.conexion().execute("DELETE FROM voces WHERE id=?", (voz_id,))
    shutil.rmtree(config.VOCES / voz_id, ignore_errors=True)
    return {"borrado": voz_id}


def _voz_utilizable(voz_id: str) -> tuple[Path, Path | None]:
    voz = ver_voz(voz_id)
    if not voz["lista"]:
        raise HTTPException(409, "Esa voz todavía no está entrenada.")
    carpeta = config.VOCES / voz_id
    modelos = list(carpeta.glob("*.pth"))
    if not modelos:
        raise HTTPException(410, "El modelo de esa voz ya no está en disco.")
    indices = list(carpeta.glob("*.index"))
    return modelos[0], indices[0] if indices else None


# ── perfiles reutilizados del módulo de voz ───────────────────────────


@router.get("/perfiles")
def perfiles_entrenables() -> dict:
    """Los perfiles del módulo de voz, con lo que hace falta saber aquí.

    Se reutilizan tal cual: un perfil es un perfil, lo use quien lo use.
    Lo que cambia es qué se mira de él. Para leer un texto basta con diez
    segundos de referencia; para entrenar una voz que cante hacen falta
    minutos y, sobre todo, que el material contenga canto.
    """
    filas = db.conexion().execute("SELECT * FROM perfiles ORDER BY creado DESC").fetchall()
    salida = []
    for fila in filas:
        muestras = db.conexion().execute(
            "SELECT * FROM muestras WHERE perfil=? ORDER BY creado", (fila["id"],)
        ).fetchall()
        material = [m for m in muestras if m["material"] and Path(m["material"]).is_file()]
        segundos = sum(json.loads(m["analisis"] or "{}").get("duracion_s", 0) for m in material)
        salida.append({
            "id": fila["id"],
            "nombre": fila["nombre"],
            "notas": fila["notas"],
            "creado": fila["creado"],
            "muestras": len(muestras),
            "con_material": len(material),
            "minutos": round(segundos / 60, 1),
            # El análisis de tesitura tarda más de un minuto, así que no se
            # hace al listar: se guarda la primera vez que se pide.
            "tono": _tono_guardado(fila["id"]),
            "entrenable": bool(material),
        })
    return {"perfiles": salida, "aviso": AVISO_LEGAL}


def _material_de(perfil_id: str) -> list[Path]:
    filas = db.conexion().execute(
        "SELECT material FROM muestras WHERE perfil=? ORDER BY creado", (perfil_id,)
    ).fetchall()
    return [Path(f["material"]) for f in filas
            if f["material"] and Path(f["material"]).is_file()]


def _tono_guardado(perfil_id: str) -> dict[str, Any] | None:
    fila = db.conexion().execute(
        "SELECT tono FROM voces WHERE perfil=? AND tono!='{}' ORDER BY creado DESC LIMIT 1",
        (perfil_id,),
    ).fetchone()
    return json.loads(fila["tono"]) if fila else None


@router.post("/perfiles/{perfil_id}/tesitura")
def medir_tesitura(perfil_id: str) -> dict:
    """Mide si el material del perfil trae canto o sólo habla."""
    material = _material_de(perfil_id)
    if not material:
        raise HTTPException(
            422,
            "Este perfil no conserva el audio original de sus muestras, así que no "
            "se puede medir su tesitura ni entrenar con él. Vuelve a subir la "
            "grabación desde el módulo de voz.",
        )
    resultado = tono.analizar(material[0])
    return {"tono": resultado.como_dict(), "aviso": tono.aviso_para_interfaz(resultado)}


# ── entrenamiento ─────────────────────────────────────────────────────


class PeticionEntrenamiento(BaseModel):
    perfil: str
    nombre: str = ""
    epocas: int = Field(100, ge=1, le=1000)
    sample_rate: int = Field(40000)
    batch: int = Field(4, ge=1, le=16)
    guardar_cada: int = Field(10, ge=1, le=100)
    separar_musica: bool = False
    # La cadena de limpieza es opcional a propósito: una grabación hecha
    # en sala seca no la necesita y aplicarla sólo le quita cuerpo.
    limpiar: bool = False


@router.post("/entrenamientos", status_code=202)
def entrenar(peticion: PeticionEntrenamiento) -> dict:
    material = _material_de(peticion.perfil)
    if not material:
        raise HTTPException(
            422,
            "Este perfil no conserva el audio original de sus muestras. Vuelve a "
            "subir la grabación desde el módulo de voz para poder entrenar con ella.",
        )

    perfil = db.conexion().execute(
        "SELECT * FROM perfiles WHERE id=?", (peticion.perfil,)
    ).fetchone()
    if perfil is None:
        raise HTTPException(404, "No existe ese perfil")

    if peticion.sample_rate not in (32000, 40000, 48000):
        raise HTTPException(422, "La frecuencia debe ser 32000, 40000 o 48000.")

    voz_id = _id()
    nombre = (peticion.nombre.strip() or perfil["nombre"])[:80]
    db.conexion().execute(
        "INSERT INTO voces (id, nombre, perfil, modelo, indice, epocas, minutos,"
        " sample_rate, tono, estado, creado) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (voz_id, nombre, peticion.perfil, "", "", peticion.epocas, 0.0,
         peticion.sample_rate, "{}", "entrenando", _ahora()),
    )

    trabajo = cola.encolar(
        TIPO_ENTRENAR,
        {
            "voz": voz_id,
            "voz_nombre": nombre,
            "perfil": peticion.perfil,
            "material": [str(m) for m in material],
            "epocas": peticion.epocas,
            "sample_rate": peticion.sample_rate,
            "batch": peticion.batch,
            "guardar_cada": peticion.guardar_cada,
            "separar_musica": peticion.separar_musica,
            "limpiar": peticion.limpiar,
        },
        mensaje=f"En espera · {peticion.epocas} épocas",
    )
    db.conexion().execute("UPDATE voces SET trabajo=? WHERE id=?", (trabajo.id, voz_id))
    return {"trabajo": trabajo.como_dict(), "voz": ver_voz(voz_id)}


def _manejar_entrenamiento(trabajo: Trabajo, progreso: Progreso) -> str:
    entrada = trabajo.entrada
    voz_id = entrada["voz"]
    nombre_interno = f"musica_{voz_id}"
    carpeta_dataset = config.ENTRENAMIENTO / voz_id

    def comprobar() -> None:
        progreso.comprobar()

    try:
        # 1. Material listo para Applio. 0-10 %.
        progreso.paso(2, "Preparando el material de entrenamiento")
        material = dataset.preparar(
            [Path(m) for m in entrada["material"]],
            carpeta_dataset,
            separar_musica=entrada.get("separar_musica", False),
            limpiar=entrada.get("limpiar", False),
            avance=lambda f, m: progreso.paso(2 + 8 * f, m),
            comprobar=comprobar,
        )

        # 2. La tesitura del material, que se guarda con el modelo.
        progreso.paso(10, "Midiendo la tesitura del material")
        tesitura = tono.analizar(material.ficheros[0])
        if not tesitura.canta:
            log.warning("El material de la voz %s es habla: %s", voz_id, tesitura.motivos)

        # 3. Entrenar. 10-97 %.
        def avance(pct: float, mensaje: str, estado: rvc.Progreso) -> None:
            progreso.paso(10 + 87 * pct / 100, mensaje, **estado.como_dict())

        resultado = rvc.entrenar(
            nombre_interno, material.carpeta,
            epocas=entrada["epocas"],
            sample_rate=entrada["sample_rate"],
            batch=entrada["batch"],
            guardar_cada=entrada["guardar_cada"],
            avance=avance,
            comprobar=comprobar,
        )

        # 4. Guardar lo que sirve en data/voces/.
        progreso.paso(97, "Guardando la voz")
        destino = config.VOCES / voz_id
        destino.mkdir(parents=True, exist_ok=True)
        modelo = destino / f"{voz_id}.pth"
        shutil.copy(resultado.modelo, modelo)
        indice = ""
        if resultado.indice:
            indice = str(destino / f"{voz_id}.index")
            shutil.copy(resultado.indice, indice)

        db.conexion().execute(
            "UPDATE voces SET modelo=?, indice=?, minutos=?, tono=?, estado='lista'"
            " WHERE id=?",
            (str(modelo), indice, material.minutos,
             json.dumps(tesitura.como_dict()), voz_id),
        )
        return str(modelo)

    except Cancelado:
        # Cancelar no debe dejar una voz a medias en la lista.
        db.conexion().execute("DELETE FROM voces WHERE id=?", (voz_id,))
        shutil.rmtree(config.VOCES / voz_id, ignore_errors=True)
        raise
    except Exception:
        db.conexion().execute("UPDATE voces SET estado='fallida' WHERE id=?", (voz_id,))
        raise
    finally:
        # Los trozos y los rasgos ocupan más que el modelo y no sirven de
        # nada una vez entrenado.
        shutil.rmtree(carpeta_dataset, ignore_errors=True)
        liberado = rvc.retirar(nombre_interno)
        if liberado:
            log.info("Liberados %.0f MB del directorio de trabajo", liberado / 2**20)


# ── conversión ────────────────────────────────────────────────────────


def _guardar_subida(subido: UploadFile, carpeta: Path) -> tuple[Path, str]:
    nombre_original = (subido.filename or "audio")[:120]
    try:
        return storage.guardar_audio(
            subido.file, carpeta, ENTIDAD,
            nombre_base="original", nombre_original=nombre_original,
        )[0], nombre_original
    except SubidaRechazada as exc:
        raise HTTPException(exc.codigo, exc.detalle)
    except SubidaInvalida as exc:
        raise HTTPException(422, str(exc))


def _parametros_de(transposicion: int, algoritmo: str, fuerza: float,
                   proteccion: float) -> rvc.Parametros:
    return rvc.Parametros(
        transposicion=transposicion, algoritmo=algoritmo,
        fuerza=fuerza, proteccion=proteccion,
    ).normalizar()


@router.post("/canciones", status_code=202)
def convertir_cancion(
    voz: str = Form(...),
    fichero: UploadFile = File(...),
    transposicion: int = Form(0),
    algoritmo: str = Form(rvc.ALGORITMO_POR_DEFECTO),
    fuerza: float = Form(0.7),
    proteccion: float = Form(0.33),
    balance: float = Form(0.5),
) -> dict:
    """Flujo principal: canción entera → pistas → voz convertida → mezcla."""
    _voz_utilizable(voz)
    entrada_id = _id()
    carpeta = config.TEMP / "canto" / entrada_id
    ruta, nombre_original = _guardar_subida(fichero, carpeta)

    p = _parametros_de(transposicion, algoritmo, fuerza, proteccion)
    trabajo = cola.encolar(
        TIPO_CANCION,
        {
            "voz": voz, "origen": str(ruta), "nombre": nombre_original,
            "balance": max(0.0, min(1.0, balance)), **p.como_dict(),
        },
        mensaje=f"En espera · {nombre_original}",
    )
    return trabajo.como_dict()


@router.post("/voces-secas", status_code=202)
def convertir_voz_seca(
    voz: str = Form(...),
    fichero: UploadFile = File(...),
    transposicion: int = Form(0),
    algoritmo: str = Form(rvc.ALGORITMO_POR_DEFECTO),
    fuerza: float = Form(0.7),
    proteccion: float = Form(0.33),
) -> dict:
    """Flujo secundario: una voz ya seca, sin separación previa."""
    _voz_utilizable(voz)
    entrada_id = _id()
    carpeta = config.TEMP / "canto" / entrada_id
    ruta, nombre_original = _guardar_subida(fichero, carpeta)

    p = _parametros_de(transposicion, algoritmo, fuerza, proteccion)
    trabajo = cola.encolar(
        TIPO_VOZ,
        {"voz": voz, "origen": str(ruta), "nombre": nombre_original, **p.como_dict()},
        mensaje=f"En espera · {nombre_original}",
    )
    return trabajo.como_dict()


def _preparar_conversion(trabajo: Trabajo) -> tuple[Path, Path, Path | None, rvc.Parametros]:
    entrada = trabajo.entrada
    origen = Path(entrada["origen"])
    if not origen.is_file():
        raise FileNotFoundError("El audio subido ya no está en disco.")

    carpeta = config.VOCES / entrada["voz"]
    modelos = list(carpeta.glob("*.pth"))
    if not modelos:
        raise FileNotFoundError("El modelo de esa voz ya no está en disco.")
    indices = list(carpeta.glob("*.index"))

    p = rvc.Parametros(
        transposicion=entrada.get("transposicion", 0),
        algoritmo=entrada.get("algoritmo", rvc.ALGORITMO_POR_DEFECTO),
        fuerza=entrada.get("fuerza", 0.7),
        proteccion=entrada.get("proteccion", 0.33),
    ).normalizar()
    return origen, modelos[0], (indices[0] if indices else None), p


def _manejar_cancion(trabajo: Trabajo, progreso: Progreso) -> str:
    origen, modelo, indice, p = _preparar_conversion(trabajo)
    salida = storage.carpeta_salida(trabajo.id)

    progreso.paso(2, "Preparando la canción")
    resultado = engine.cancion_completa(
        origen, salida, modelo, indice, p,
        balance=trabajo.entrada.get("balance", 0.5),
        avance=lambda f, m: progreso.paso(2 + 96 * f, m),
        comprobar=progreso.comprobar,
    )
    _aplanar(salida, resultado)
    origen.unlink(missing_ok=True)
    return str(resultado.cancion)


def _manejar_voz(trabajo: Trabajo, progreso: Progreso) -> str:
    origen, modelo, indice, p = _preparar_conversion(trabajo)
    salida = storage.carpeta_salida(trabajo.id)

    progreso.paso(2, "Preparando la voz")
    resultado = engine.voz_sola(
        origen, salida, modelo, indice, p,
        avance=lambda f, m: progreso.paso(2 + 96 * f, m),
        comprobar=progreso.comprobar,
    )
    origen.unlink(missing_ok=True)
    return str(resultado.cancion)


def _aplanar(salida: Path, resultado: engine.Resultado) -> None:
    """Sube los stems a la carpeta del trabajo, que es lo que se sirve.

    El endpoint genérico de ficheros lista lo que hay en la carpeta del
    trabajo y no baja a los subdirectorios, así que las pistas se suben
    con un prefijo que dice lo que son.
    """
    for nombre, ruta in list(resultado.stems.items()):
        if not ruta.is_file():
            continue
        destino = salida / f"pista-{nombre}.wav"
        shutil.move(str(ruta), destino)
        resultado.stems[nombre] = destino
    shutil.rmtree(salida / "pistas", ignore_errors=True)


# ── información para la interfaz ──────────────────────────────────────


@router.get("/opciones")
def opciones() -> dict:
    """Todo lo que la página necesita para pintarse sin adivinar nada."""
    por_defecto = rvc.Parametros()
    return {
        "algoritmos": [
            {"id": clave, "explicacion": texto,
             "recomendado": clave == rvc.ALGORITMO_POR_DEFECTO}
            for clave, texto in rvc.ALGORITMOS_TONO.items()
        ],
        "parametros": {
            "transposicion": {"min": -24, "max": 24, "paso": 1,
                              "por_defecto": por_defecto.transposicion,
                              "explicacion": "Sube o baja la melodía en semitonos. "
                                             "Doce es una octava."},
            "fuerza": {"min": 0.0, "max": 1.0, "paso": 0.05,
                       "por_defecto": por_defecto.fuerza,
                       "explicacion": "Cuánto se parece a la voz entrenada. Más alto "
                                      "se parece más y arrastra más sus manías."},
            "proteccion": {"min": 0.0, "max": 0.5, "paso": 0.01,
                           "por_defecto": por_defecto.proteccion,
                           "explicacion": "Deja pasar sin tocar las consonantes y las "
                                          "respiraciones, donde más se notan los artefactos."},
            "balance": {"min": 0.0, "max": 1.0, "paso": 0.05, "por_defecto": 0.5,
                        "explicacion": "Reparto entre la voz y el instrumental en la "
                                       "mezcla final."},
        },
        "aviso": AVISO_LEGAL,
        "disponible": rvc.disponible(),
        "entidad": ENTIDAD,
    }


def registrar() -> None:
    """Engancha el módulo a la infraestructura compartida.

    Aquí no se toca la base de datos: `registrar()` corre al importar el
    módulo, y el esquema no está al día hasta que el ciclo de vida llama
    a `db.iniciar()`. La reconciliación de voces colgadas la hace
    `listar_voces`, que es justo cuando importa que estén al día.
    """
    rvc.registrar_plaza()
    cola.registrar(TIPO_CANCION, _manejar_cancion)
    cola.registrar(TIPO_VOZ, _manejar_voz)
    cola.registrar(TIPO_ENTRENAR, _manejar_entrenamiento)
