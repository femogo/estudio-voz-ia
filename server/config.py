"""Ajustes del estudio y disposición de data/.

Se importa antes que cualquier librería de modelos: aquí se fija HF_HOME
para que los pesos caigan dentro de data/ y no en ~/.cache.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
WEB = RAIZ / "web"
DATA = RAIZ / "data"

# Un subdirectorio por tipo de entidad. Nunca dentro de modules/.
PERFILES = DATA / "perfiles"      # voces de referencia
SALIDAS = DATA / "salidas"        # audio generado
TEMP = DATA / "temp"              # subidas a medio validar
PARCIALES = TEMP / "parciales"    # lo nuestro a medio escribir, se limpia al arrancar
MODELOS = DATA / "modelos"        # pesos descargados
BD = DATA / "musica.db"

for _d in (DATA, PERFILES, SALIDAS, TEMP, PARCIALES, MODELOS):
    _d.mkdir(parents=True, exist_ok=True)

# Caché de Hugging Face dentro del proyecto, para que los pesos queden
# junto al resto de datos y bajo el mismo .gitignore.
os.environ.setdefault("HF_HOME", str(MODELOS))


def _entero(nombre: str, por_defecto: int) -> int:
    try:
        return int(os.environ[nombre])
    except (KeyError, ValueError):
        return por_defecto


# Minutos de inactividad tras los cuales un modelo se descarga de la VRAM.
MINUTOS_INACTIVIDAD = _entero("MUSICA_MINUTOS_INACTIVIDAD", 10)

# ── Límites de subida, por tipo de entidad ────────────────────────────
#
# Un stem de una canción no pesa lo mismo que una muestra de voz, así que
# cada entidad declara el suyo al arrancar su módulo:
#
#     config.registrar_subida("voz.muestra", mb=500, ficheros=8,
#                             rutas=("/api/voz/perfiles",))
#
# y se puede ajustar sin tocar el código con
# MUSICA_MAX_SUBIDA_VOZ_MUESTRA_MB / MUSICA_MAX_FICHEROS_VOZ_MUESTRA.
# MUSICA_MAX_SUBIDA_MB cambia el valor por defecto de todas a la vez.

MEGA = 1024 * 1024


@dataclass(frozen=True)
class LimiteSubida:
    entidad: str
    mb: int              # por fichero
    ficheros: int        # por envío
    rutas: tuple[str, ...]

    @property
    def bytes(self) -> int:
        return self.mb * MEGA

    @property
    def bytes_peticion(self) -> int:
        """Techo del envío entero, con margen para las fronteras multipart."""
        return self.bytes * self.ficheros + 1 * MEGA


LIMITES: dict[str, LimiteSubida] = {}


def _variable(entidad: str, prefijo: str) -> str:
    return f"{prefijo}_{entidad.upper().replace('.', '_')}"


def registrar_subida(entidad: str, mb: int, ficheros: int = 8,
                     rutas: tuple[str, ...] = ()) -> LimiteSubida:
    limite = LimiteSubida(
        entidad=entidad,
        mb=_entero(_variable(entidad, "MUSICA_MAX_SUBIDA") + "_MB",
                   _entero("MUSICA_MAX_SUBIDA_MB", mb)),
        ficheros=_entero(_variable(entidad, "MUSICA_MAX_FICHEROS"), ficheros),
        rutas=rutas,
    )
    LIMITES[entidad] = limite
    return limite


def limite(entidad: str) -> LimiteSubida:
    try:
        return LIMITES[entidad]
    except KeyError:
        raise KeyError(f"La entidad '{entidad}' no ha declarado su límite de subida")


def limite_de_ruta(ruta: str) -> LimiteSubida | None:
    """El límite que corresponde a una ruta, para poder cortar antes de leer."""
    for lim in LIMITES.values():
        if any(ruta.startswith(prefijo) for prefijo in lim.rutas):
            return lim
    return None


# Espacio que se reserva siempre libre en disco: si una subida lo invadiría,
# se rechaza antes de empezar.
MARGEN_DISCO_MB = _entero("MUSICA_MARGEN_DISCO_MB", 2048)
MARGEN_DISCO = MARGEN_DISCO_MB * MEGA

# Los ficheros a medio subir de Starlette van al directorio temporal del
# sistema. Se traen a data/ para que el hueco que ocupan sea el mismo que
# mide la comprobación de espacio, y para no llenar /tmp.
os.environ.setdefault("TMPDIR", str(TEMP))
tempfile.tempdir = str(TEMP)

# Límite de texto por síntesis.
MAX_CARACTERES = _entero("MUSICA_MAX_CARACTERES", 20_000)

# Con ficheros de cientos de MB, decodificar entero en memoria no es opción.
# El análisis va por trozos, pero además se le pone un techo de duración; y
# de la referencia sólo se guarda el principio, porque el modelo escucha
# los primeros 10 segundos y el resto es peso muerto.
SEGUNDOS_ANALISIS = _entero("MUSICA_SEGUNDOS_ANALISIS", 600)
SEGUNDOS_REFERENCIA = _entero("MUSICA_SEGUNDOS_REFERENCIA", 60)

# Idioma por defecto del motor de voz.
IDIOMA = os.environ.get("MUSICA_IDIOMA", "es")

# ── Canto ─────────────────────────────────────────────────────────────
#
# Una canción no se procesa de una vez: se lee en ventanas con solape y
# las salidas se cosen con crossfade. Estas cifras son las que fijan el
# pico de memoria, que no depende de lo que dure la canción.
SEGUNDOS_BLOQUE_SEPARACION = _entero("MUSICA_SEGUNDOS_BLOQUE_SEPARACION", 30)
SEGUNDOS_BLOQUE_CONVERSION = _entero("MUSICA_SEGUNDOS_BLOQUE_CONVERSION", 40)

# Dónde viven las voces entrenadas y el material con el que se entrenan.
VOCES = DATA / "voces"          # modelos RVC entrenados (.pth + .index)
ENTRENAMIENTO = DATA / "entrenamiento"  # datasets troceados, se limpian al acabar

for _d in (VOCES, ENTRENAMIENTO):
    _d.mkdir(parents=True, exist_ok=True)

# El servicio de RVC vive en su propio entorno: sus dependencias fijan
# torch 2.11 y numpy 2, y aquí mandan torch 2.6 y numpy 1.26 porque es lo
# que pide Chatterbox. Se hablan por subproceso, no por importación.
APPLIO = RAIZ / "servicios" / "applio"
PYTHON_RVC = Path(os.environ.get("MUSICA_PYTHON_RVC", APPLIO / ".venv" / "bin" / "python"))
