"""Musica — servidor del estudio.

Sirve la interfaz, la infraestructura común (cola de trabajos, gestor de
modelos) y los módulos registrados en MODULES.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import api, config, db, separacion, storage
from .jobs import cola
from .models import gestor, vram
from .uploads import GuardiaDeSubidas, SubidaRechazada, espacio_libre

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("musica")

# ── Registro de módulos ───────────────────────────────────────────────
# href=None → la tarjeta se muestra como hueco reservado.
MODULES: list[dict] = [
    {
        "index": 1,
        "name": "Clonación de voz",
        "description": "Clona una voz a partir de unas grabaciones y le hace leer cualquier texto.",
        "state": "Disponible",
        "href": "/modules/voz/",
        "tipos": ["voz.sintesis"],  # trabajos que iluminan la tarjeta
    },
    {
        "index": 2,
        "name": "Canto con tu voz",
        "description": "Separa una canción, le pone tu voz y la vuelve a mezclar.",
        "state": "Disponible",
        "href": "/modules/canto/",
        "tipos": ["canto.cancion", "canto.voz", "canto.entrenamiento"],
    },
]


@asynccontextmanager
async def ciclo(app: FastAPI):
    db.iniciar()
    restos = storage.limpiar_parciales()
    if restos:
        log.info("Limpiados %d fichero(s) a medio subir de una ejecución anterior", restos)
    cola.arrancar(asyncio.get_running_loop())
    # La separación de fuentes es infraestructura, no de un módulo: la
    # usará todo el que necesite partir una canción en pistas.
    separacion.registrar()
    gestor.arrancar()
    log.info("Estudio en marcha. Modelos en %s", config.MODELOS)
    try:
        yield
    finally:
        cola.parar()
        gestor.parar()
        gestor.descargar()


app = FastAPI(title="Musica", version="0.2.0", docs_url="/api/docs", redoc_url=None,
              lifespan=ciclo)

# Delante de todo: corta las subidas que no caben antes de leer el cuerpo.
app.add_middleware(GuardiaDeSubidas)


@app.exception_handler(SubidaRechazada)
def subida_rechazada(peticion: Request, exc: SubidaRechazada) -> JSONResponse:
    return JSONResponse({"detail": exc.detalle}, status_code=exc.codigo)


@app.get("/api/limites")
def limites() -> dict:
    """Lo que el cliente necesita para avisar antes de empezar a subir."""
    return {
        "entidades": {
            nombre: {
                "max_fichero": lim.bytes,
                "max_fichero_mb": lim.mb,
                "max_ficheros": lim.ficheros,
                "max_peticion": lim.bytes_peticion,
                "formatos": sorted(storage.FORMATOS),
            }
            for nombre, lim in config.LIMITES.items()
        },
        "disco_libre": espacio_libre(),
        "margen_disco": config.MARGEN_DISCO,
    }


app.include_router(api.router)

# Los módulos se enganchan aquí, antes de montar los estáticos: el mount de
# "/" es un comodín y se traga cualquier ruta que se registre después.
from modules.canto import api as canto  # noqa: E402
from modules.voz import api as voz  # noqa: E402

app.include_router(voz.router)
voz.registrar()

app.include_router(canto.router)
canto.registrar()


@app.get("/api/modules")
def modules() -> dict:
    return {"modules": MODULES}


@app.get("/api/health")
def health() -> JSONResponse:
    return JSONResponse({
        "status": "ok",
        "gpu": gpu_info(),
        "vram": vram(),
        "modelo": gestor.estado(),
        "cola": {"longitud": cola.longitud(), "en_curso": cola.en_curso()},
    })


def gpu_info() -> dict | None:
    """Nombre y memoria de la GPU vía nvidia-smi, o None si no hay ninguna."""
    import shutil
    import subprocess

    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.run(
            [smi, "--query-gpu=name,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip().splitlines()[0]
    except (subprocess.SubprocessError, IndexError):
        return None

    name, total, used, util = (f.strip() for f in out.split(","))
    return {
        "name": name,
        "memory_total_mb": int(total),
        "memory_used_mb": int(used),
        "utilization_pct": int(util),
    }


# Las páginas de los módulos y, al final, la web. El orden importa: lo
# último montado en "/" no debe tapar nada.
app.mount("/modules/voz", StaticFiles(directory=config.RAIZ / "modules" / "voz" / "web",
                                      html=True), name="voz")
app.mount("/modules/canto", StaticFiles(directory=config.RAIZ / "modules" / "canto" / "web",
                                        html=True), name="canto")
app.mount("/", StaticFiles(directory=config.WEB, html=True), name="web")
