"""El motor de canto, detrás de una interfaz propia.

Igual que en el módulo de voz, el resto del módulo sólo conoce
`MotorCanto`: entrenar una voz y convertir un audio. Debajo hay Applio,
pero eso no sale de este fichero.

## Por qué por subproceso y no importándolo

Applio 3.6.4 fija `torch==2.11.0` y `numpy==2.4.6`. El entorno principal
del estudio está en `torch==2.6.0+cu124` y `numpy==1.26.4` porque es lo
que quedó al instalar Chatterbox, y numpy 1 y numpy 2 no conviven en un
mismo intérprete. Meter Applio en el entorno principal significaría
romper el módulo de voz, que funciona.

Así que Applio vive en `servicios/applio/` con su propio venv y se le
habla desde fuera: por CLI para las tareas largas de entrenamiento —cada
una es un proceso que empieza y acaba— y por un proceso vivo con
protocolo de líneas JSON para convertir, donde importa no volver a
cargar el modelo en cada bloque. Ver `servicios/rvc_worker.py`.

Los dos entornos comparten GPU pero nunca a la vez: quien entra pasa
antes por el gestor de modelos, que descarga lo que hubiera.

## Sobre la elección

Se miró qué había vivo a día de hoy:

- **Applio** (IAHispano), MIT, con movimiento la semana pasada. No usa
  fairseq —el motivo por el que media docena de forks de RVC se quedaron
  clavados en Python 3.10 y torch viejo—, soporta Python 3.12 y expone
  una CLI documentada con entrenamiento e inferencia. Es el elegido.
- **RVC-Project/Retrieval-based-Voice-Conversion-WebUI**, el original,
  MIT y con muchas más estrellas, pero arrastra fairseq y más de 500
  incidencias abiertas.
- **rvc-python** y el paquete `rvc`: sólo inferencia, no entrenan.
- Los muchos `Applio-RVC-Fork` que aparecen al buscar son copias
  abandonadas de una versión de 2023 que fija `torch==2.0.0`.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from server import config
from server.models import gestor

log = logging.getLogger("musica.canto.rvc")

# RVC no vive en este proceso, pero sí ocupa la misma GPU. Para que el
# gestor de modelos pueda cumplir su promesa —nunca dos a la vez— tiene
# que saber que existe, así que reserva plaza como cualquier otro. Su
# "carga" no ocupa VRAM aquí: lo único que importa es el efecto de pedir
# la plaza, que es descargar lo que hubiera antes de que el subproceso
# empiece a pedirle memoria a la tarjeta.
MODELO = "canto"


class _Plaza:
    """Marcador. Ocupa el hueco del gestor mientras Applio usa la GPU."""

    def __repr__(self) -> str:
        return "<RVC en su propio proceso>"

APPLIO = config.APPLIO
PYTHON = config.PYTHON_RVC
TRABAJADOR = config.RAIZ / "servicios" / "rvc_worker.py"


class RVCNoDisponible(RuntimeError):
    """El servicio de canto no está instalado o su entorno no arranca."""


class ErrorRVC(RuntimeError):
    """Algo ha fallado dentro del entorno de Applio."""


def disponible() -> bool:
    return PYTHON.is_file() and (APPLIO / "core.py").is_file()


def _exigir_disponible() -> None:
    if not disponible():
        raise RVCNoDisponible(
            "El servicio de conversión de voz no está instalado. Falta "
            f"{PYTHON} o {APPLIO / 'core.py'}."
        )
    preparar_entorno()


def preparar_entorno() -> None:
    """Deja el directorio de Applio como él espera encontrárselo.

    `assets/config.json` lo crea normalmente su instalador interactivo
    copiando la plantilla. Sin él, el entrenamiento llega hasta el final
    y falla justo al guardar el modelo, que es el peor momento posible
    para descubrirlo.
    """
    config_json = APPLIO / "assets" / "config.json"
    plantilla = APPLIO / "assets" / "config_template.json"
    if not config_json.is_file() and plantilla.is_file():
        shutil.copy(plantilla, config_json)
        log.info("Creado %s a partir de la plantilla", config_json)


# ── parámetros que se pueden tocar ────────────────────────────────────

# Cada algoritmo con su frase: la sigla sola no le dice nada a nadie.
ALGORITMOS_TONO: dict[str, str] = {
    "rmvpe": "El más fiable con música de fondo y el que mejor aguanta las notas largas.",
    "crepe": "Una red neuronal muy precisa en notas limpias; se confunde si hay ruido y va más lenta.",
    "crepe-tiny": "La versión ligera de crepe: bastante más rápida y algo menos exacta.",
    "fcpe": "El más rápido de todos, pensado para tiempo real; pierde detalle en los agudos.",
}

ALGORITMO_POR_DEFECTO = "rmvpe"

# El embebedor que saca el contenido fonético del audio. contentvec es el
# de siempre y con el que están entrenados los modelos preentrenados.
EMBEBEDOR = "contentvec"


@dataclass
class Parametros:
    """Lo que el usuario puede tocar en una conversión.

    Los valores por defecto están puestos para que no haya que tocar nada
    y salga algo razonable a la primera.
    """

    # Semitonos. 0 deja la melodía donde está; ±12 es una octava. Sirve
    # para acercar la tesitura de la canción a la de la voz entrenada.
    transposicion: int = 0
    algoritmo: str = ALGORITMO_POR_DEFECTO
    # Cuánto se tira del índice de la voz entrenada. Bajo deja más del
    # timbre original, alto se parece más a la voz clonada y arrastra más
    # sus manías. 0,7 es el punto donde suena a uno mismo sin sonar
    # metálico.
    fuerza: float = 0.7
    # Deja pasar sin tocar las consonantes y las respiraciones, que es
    # donde la conversión mete artefactos más audibles.
    proteccion: float = 0.33
    # Sigue la dinámica del original en vez de aplanarla.
    envolvente: float = 1.0

    def normalizar(self) -> Parametros:
        algoritmo = self.algoritmo if self.algoritmo in ALGORITMOS_TONO else ALGORITMO_POR_DEFECTO
        return Parametros(
            transposicion=int(_acotar(self.transposicion, -24, 24)),
            algoritmo=algoritmo,
            fuerza=_acotar(self.fuerza, 0.0, 1.0),
            proteccion=_acotar(self.proteccion, 0.0, 0.5),
            envolvente=_acotar(self.envolvente, 0.0, 1.0),
        )

    def como_dict(self) -> dict[str, Any]:
        return asdict(self)


def _acotar(valor: float, minimo: float, maximo: float) -> float:
    return float(max(minimo, min(maximo, float(valor))))


# ── subprocesos ───────────────────────────────────────────────────────


def _entorno() -> dict[str, str]:
    entorno = dict(os.environ)
    # Que los pesos de Applio no se vayan a ~/.cache.
    entorno["HF_HOME"] = str(config.MODELOS)
    entorno["PYTHONUNBUFFERED"] = "1"
    # El venv del estudio no debe colarse en el intérprete de Applio.
    entorno.pop("VIRTUAL_ENV", None)
    entorno.pop("PYTHONPATH", None)
    return entorno


# core.py atrapa los fallos de sus propios subprocesos, imprime una
# frase y sale con código 0. Es decir: el código de salida no vale para
# saber si la etapa ha hecho algo. Así que se mira lo que escribe y,
# sobre todo, se comprueba después que ha dejado los ficheros que tenía
# que dejar.
_FRACASOS = re.compile(
    r"(failed|no audio files found|error occurred|traceback \(most recent)",
    re.IGNORECASE,
)


def _ejecutar(
    orden: list[str],
    etapa: str,
    linea: Callable[[str], None] | None = None,
    comprobar: Callable[[], None] | None = None,
    verificar: Callable[[], str | None] | None = None,
) -> None:
    """Lanza un paso de Applio y va leyendo lo que escribe.

    El proceso arranca en su propia sesión para poder matar de una vez
    todo lo que cuelgue de él: `core.py` lanza a su vez los scripts de
    entrenamiento, y matar sólo al padre dejaría al nieto entrenando
    contra una GPU que ya se ha dado por libre.

    `verificar()` devuelve un motivo si la etapa no ha dejado lo que
    debía. Es la única comprobación de verdad que hay, porque el código
    de salida de core.py siempre es 0.
    """
    _exigir_disponible()
    log.info("RVC · %s: %s", etapa, " ".join(str(o) for o in orden[1:4]))

    proceso = subprocess.Popen(
        [str(o) for o in orden],
        cwd=str(APPLIO),
        env=_entorno(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )

    ultimas: list[str] = []
    quejas: list[str] = []
    cancelado = False
    try:
        for texto in proceso.stdout:  # type: ignore[union-attr]
            texto = texto.rstrip()
            if not texto:
                continue
            ultimas.append(texto)
            del ultimas[:-40]
            if _FRACASOS.search(texto):
                quejas.append(texto)
            if linea:
                linea(texto)
            if comprobar:
                try:
                    comprobar()
                except Exception:
                    cancelado = True
                    _matar(proceso)
                    raise
    finally:
        if proceso.stdout:
            proceso.stdout.close()
        if not cancelado:
            proceso.wait()

    if proceso.returncode != 0:
        cola = "\n".join(ultimas[-15:])
        raise ErrorRVC(f"{etapa} ha fallado (código {proceso.returncode}).\n{cola}")

    falta = verificar() if verificar else None
    if falta:
        detalle = quejas[-3:] or ultimas[-8:]
        raise ErrorRVC(f"{etapa}: {falta}\n" + "\n".join(detalle))


def _matar(proceso: subprocess.Popen) -> None:
    """Se pide primero por las buenas; si en cinco segundos sigue vivo, no."""
    try:
        os.killpg(os.getpgid(proceso.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    try:
        proceso.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proceso.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proceso.wait()


# ── conversión ────────────────────────────────────────────────────────


class Convertidor:
    """Un proceso de Applio vivo al que se le van pidiendo bloques."""

    def __init__(self, proceso: subprocess.Popen) -> None:
        self._p = proceso
        self._candado = threading.Lock()

    def convertir(self, entrada: Path, salida: Path, modelo: Path,
                  indice: Path | None, p: Parametros) -> Path:
        peticion = {
            "orden": "convertir",
            "entrada": str(entrada),
            "salida": str(salida),
            "modelo": str(modelo),
            "indice": str(indice) if indice else "",
            "transposicion": p.transposicion,
            "algoritmo": p.algoritmo,
            "fuerza": p.fuerza,
            "proteccion": p.proteccion,
            "envolvente": p.envolvente,
            "embebedor": EMBEBEDOR,
        }
        respuesta = self._pedir(peticion)
        if not respuesta.get("ok"):
            raise ErrorRVC(respuesta.get("error", "la conversión ha fallado"))
        if not salida.is_file():
            raise ErrorRVC("La conversión ha dicho que sí pero no ha dejado ningún fichero.")
        return salida

    def _pedir(self, peticion: dict[str, Any]) -> dict[str, Any]:
        with self._candado:
            if self._p.poll() is not None:
                raise ErrorRVC(
                    f"El servicio de conversión se ha muerto (código {self._p.returncode}). "
                    "El detalle está en el log del estudio."
                )
            self._p.stdin.write(json.dumps(peticion) + "\n")  # type: ignore[union-attr]
            self._p.stdin.flush()  # type: ignore[union-attr]
            linea = self._p.stdout.readline()  # type: ignore[union-attr]

        if not linea:
            raise ErrorRVC("El servicio de conversión ha cerrado la conexión sin contestar.")
        try:
            return json.loads(linea)
        except json.JSONDecodeError as exc:
            raise ErrorRVC(f"El servicio de conversión ha contestado algo ilegible: {linea[:200]}") from exc


@contextmanager
def en_la_gpu(que: str) -> Iterator[None]:
    """Reserva la GPU para RVC y la deja libre al salir.

    Entrar descarga lo que el gestor tuviera cargado —Chatterbox o el
    separador— antes de que el subproceso pida un solo byte de VRAM.
    Salir suelta la plaza en el acto en vez de esperar al temporizador de
    inactividad, porque quien viene detrás suele ser el paso siguiente
    del mismo trabajo y no puede esperar diez minutos.
    """
    with gestor.usar(MODELO):
        log.info("GPU reservada para RVC (%s)", que)
        try:
            yield
        finally:
            gestor.descargar()


@contextmanager
def convertidor() -> Iterator[Convertidor]:
    """Levanta el proceso de conversión y se asegura de enterrarlo.

    La plaza en el gestor se coge antes de arrancar el subproceso y se
    suelta después de enterrarlo, no antes: mientras Applio siga vivo la
    VRAM sigue siendo suya, y soltar la plaza antes dejaría un hueco por
    el que otro modelo podría entrar a una tarjeta que en realidad está
    ocupada.
    """
    _exigir_disponible()
    with en_la_gpu("conversión"):
        yield from _convertidor_vivo()


def _convertidor_vivo() -> Iterator[Convertidor]:
    proceso = subprocess.Popen(
        [str(PYTHON), str(TRABAJADOR)],
        cwd=str(APPLIO),
        env=_entorno(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        start_new_session=True,
    )

    # Lo que el trabajador cuenta por stderr va al log, y hay que ir
    # vaciándolo: si nadie lee, el tubo se llena y el proceso se planta.
    def volcar() -> None:
        for texto in proceso.stderr:  # type: ignore[union-attr]
            texto = texto.rstrip()
            if texto:
                log.debug("rvc: %s", texto)

    threading.Thread(target=volcar, name="rvc-stderr", daemon=True).start()

    try:
        yield Convertidor(proceso)
    finally:
        try:
            if proceso.poll() is None:
                proceso.stdin.write('{"orden": "salir"}\n')  # type: ignore[union-attr]
                proceso.stdin.flush()  # type: ignore[union-attr]
                proceso.wait(timeout=15)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
        finally:
            if proceso.poll() is None:
                _matar(proceso)
            # Sin esto la VRAM del proceso de Applio tarda en volver.
            log.info("Servicio de conversión cerrado (código %s)", proceso.returncode)


# ── entrenamiento ─────────────────────────────────────────────────────

# Applio deja lo suyo en servicios/applio/logs/<nombre>/. De ahí se copia
# lo que hay que conservar a data/voces/, que es donde vive lo del
# estudio; el resto son features y trozos que ocupan mucho y no sirven
# para nada una vez entrenado.
def carpeta_applio(nombre: str) -> Path:
    return APPLIO / "logs" / nombre


_EPOCA = re.compile(r"\bepoch=(\d+)\b")
_PASO = re.compile(r"\bstep=(\d+)\b")


@dataclass
class Progreso:
    """Por dónde va el entrenamiento."""

    epoca: int = 0
    epocas: int = 0
    paso: int = 0
    segundos_por_epoca: float = 0.0
    restante_s: float | None = None
    etapa: str = ""

    def como_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Entrenamiento:
    """Lo que ha salido de entrenar."""

    modelo: Path
    indice: Path | None
    epocas: int
    sample_rate: int
    minutos_audio: float
    extras: dict[str, Any] = field(default_factory=dict)


# El reparto del 0-100 % entre las cuatro etapas. El entrenamiento se
# lleva la mayor parte porque es lo que de verdad tarda.
_PESOS = {"preparar": (0, 8), "extraer": (8, 20), "entrenar": (20, 96), "indice": (96, 100)}


def entrenar(
    nombre: str,
    dataset: Path,
    epocas: int,
    sample_rate: int = 40000,
    batch: int = 4,
    guardar_cada: int = 10,
    avance: Callable[[float, str, Progreso], None] | None = None,
    comprobar: Callable[[], None] | None = None,
) -> Entrenamiento:
    """Entrena una voz con los audios que haya en `dataset`.

    Las cuatro etapas de RVC, cada una un proceso: trocear y limpiar el
    dataset, sacar los rasgos y el tono, entrenar, y construir el índice
    de búsqueda que luego da el parecido.

    `comprobar()` se llama con cada línea que escriben: si lanza, se mata
    el árbol de procesos y se sale. Lo que ya esté guardado en disco es
    un checkpoint completo —Applio escribe cada `guardar_cada` épocas y
    no deja el fichero a medias—, así que no queda nada corrompido.
    """
    _exigir_disponible()
    estado = Progreso(epocas=epocas)
    # Los procesos de Applio corren con cwd en su propio directorio, así
    # que cualquier ruta relativa que se le pase apunta a otro sitio.
    dataset = dataset.resolve()

    with en_la_gpu("entrenamiento"):
        return _entrenar(nombre, dataset, epocas, sample_rate, batch,
                         guardar_cada, estado, avance, comprobar)


def _entrenar(
    nombre: str,
    dataset: Path,
    epocas: int,
    sample_rate: int,
    batch: int,
    guardar_cada: int,
    estado: Progreso,
    avance: Callable[[float, str, Progreso], None] | None,
    comprobar: Callable[[], None] | None,
) -> Entrenamiento:

    def parte(etapa: str, fraccion: float, mensaje: str) -> None:
        desde, hasta = _PESOS[etapa]
        estado.etapa = etapa
        if avance:
            avance(desde + (hasta - desde) * max(0.0, min(1.0, fraccion)), mensaje, estado)

    # ── 1. preparar el dataset ────────────────────────────────────────
    parte("preparar", 0.0, "Preparando el material de entrenamiento")
    _ejecutar(
        [PYTHON, "core.py", "preprocess",
         "--model_name", nombre,
         "--dataset_path", str(dataset),
         "--sample_rate", str(sample_rate),
         "--cpu_cores", str(min(os.cpu_count() or 4, 8)),
         # Trocea por donde hay silencio en vez de a cuchillo.
         "--cut_preprocess", "Automatic",
         "--process_effects", "True",
         # La limpieza va aparte y es opcional: aquí no se toca.
         "--noise_reduction", "False",
         "--noise_reduction_strength", "0.5",
         "--chunk_len", "3.0",
         "--overlap_len", "0.3",
         "--normalization_mode", "none"],
        etapa="Preparación del dataset",
        linea=lambda t: parte("preparar", 0.5, "Troceando y filtrando silencios"),
        comprobar=comprobar,
        verificar=lambda: _hay(
            carpeta_applio(nombre) / "sliced_audios",
            "no ha salido ningún trozo de audio. Comprueba que el material tiene "
            "voz audible y dura lo suficiente.",
        ),
    )

    # ── 2. rasgos y tono ──────────────────────────────────────────────
    parte("extraer", 0.0, "Analizando tono y timbre")
    _ejecutar(
        [PYTHON, "core.py", "extract",
         "--model_name", nombre,
         "--f0_method", "rmvpe",
         "--cpu_cores", str(min(os.cpu_count() or 4, 8)),
         "--gpu", "0",
         "--sample_rate", str(sample_rate),
         "--embedder_model", EMBEBEDOR,
         "--include_mutes", "2"],
        etapa="Extracción de rasgos",
        linea=lambda t: parte("extraer", 0.5, "Analizando tono y timbre"),
        comprobar=comprobar,
        verificar=lambda: _hay(
            carpeta_applio(nombre) / "f0",
            "no se ha podido extraer el tono del material.",
        ),
    )

    # ── 3. entrenar ───────────────────────────────────────────────────
    parte("entrenar", 0.0, "Entrenando · época 0")
    tiempos: list[float] = []
    ultima_marca = time.monotonic()

    def por_linea(texto: str) -> None:
        nonlocal ultima_marca
        m = _EPOCA.search(texto)
        if not m:
            return
        epoca = int(m.group(1))
        if epoca <= estado.epoca:
            return

        ahora = time.monotonic()
        tiempos.append(ahora - ultima_marca)
        ultima_marca = ahora
        del tiempos[:-20]  # la media de las últimas, no de todas

        estado.epoca = epoca
        p = _PASO.search(texto)
        if p:
            estado.paso = int(p.group(1))
        estado.segundos_por_epoca = sum(tiempos) / len(tiempos)
        quedan = max(epocas - epoca, 0)
        estado.restante_s = estado.segundos_por_epoca * quedan

        parte("entrenar", epoca / max(epocas, 1),
              f"Entrenando · época {epoca} de {epocas}")

    _ejecutar(
        [PYTHON, "core.py", "train",
         "--model_name", nombre,
         "--save_every_epoch", str(guardar_cada),
         "--total_epoch", str(epocas),
         "--sample_rate", str(sample_rate),
         "--batch_size", str(batch),
         "--gpu", "0",
         "--pretrained", "True",
         "--save_only_latest", "True",
         "--save_every_weights", "False",
         "--vocoder", "HiFi-GAN",
         # Recalcula activaciones en vez de guardarlas: más lento por
         # época, pero es lo que hace que quepa en 8 GB.
         "--checkpointing", "True",
         "--cache_data_in_gpu", "False",
         "--cleanup", "False",
         "--index_algorithm", "Auto"],
        etapa="Entrenamiento",
        linea=por_linea,
        comprobar=comprobar,
        verificar=lambda: None if _pesos_de(nombre) else
            "ha terminado sin dejar ningún modelo.",
    )

    # `train` ya construye el índice al terminar; si no apareciera, se
    # pide aparte antes de dar el modelo por bueno.
    carpeta = carpeta_applio(nombre)
    if not list(carpeta.glob("*.index")):
        parte("indice", 0.0, "Construyendo el índice de la voz")
        _ejecutar(
            [PYTHON, "core.py", "index", "--model_name", nombre, "--index_algorithm", "Auto"],
            etapa="Índice", comprobar=comprobar,
        )

    parte("indice", 1.0, "Voz entrenada")
    return _recoger(nombre, epocas, sample_rate)


def _hay(carpeta: Path, motivo: str) -> str | None:
    """None si la carpeta existe y tiene algo dentro; si no, el motivo."""
    if carpeta.is_dir() and any(carpeta.iterdir()):
        return None
    return motivo


def _pesos_de(nombre: str) -> list[Path]:
    """Los .pth que sirven. G_ y D_ son del optimizador, no son el modelo."""
    carpeta = carpeta_applio(nombre)
    if not carpeta.is_dir():
        return []
    return [p for p in carpeta.glob("*.pth") if not p.name.startswith(("G_", "D_"))]


def _recoger(nombre: str, epocas: int, sample_rate: int) -> Entrenamiento:
    """Busca lo que ha dejado Applio y comprueba que sirve."""
    carpeta = carpeta_applio(nombre)
    pesos = _pesos_de(nombre)
    if not pesos:
        raise ErrorRVC(
            "El entrenamiento ha terminado pero no ha dejado ningún modelo utilizable. "
            "Suele significar que no había suficiente audio aprovechable."
        )
    modelo = max(pesos, key=lambda p: p.stat().st_mtime)
    indices = sorted(carpeta.glob("*.index"), key=lambda p: p.stat().st_size, reverse=True)

    return Entrenamiento(
        modelo=modelo,
        indice=indices[0] if indices else None,
        epocas=epocas,
        sample_rate=sample_rate,
        minutos_audio=0.0,
    )


def registrar_plaza() -> None:
    """Da de alta a RVC en el gestor de modelos. Lo llama el módulo."""
    gestor.registrar(MODELO, _Plaza)


def retirar(nombre: str) -> int:
    """Se lleva por delante todo el directorio de trabajo de Applio.

    Se llama cuando el entrenamiento ha terminado —y el modelo y el
    índice ya están copiados a `data/voces/`— o cuando se ha cancelado o
    ha fallado, que es cuando no hay nada que guardar. En ninguno de los
    tres casos queda ahí algo que sirva: los trozos y los rasgos son
    material intermedio, los checkpoints `G_`/`D_` sólo valen para
    reanudar un entrenamiento que ya no se va a reanudar, y el modelo es
    una copia del que se acaba de guardar.

    Y pesan: una voz de nueve minutos deja 1,7 GB ahí dentro.

    Devuelve los bytes liberados.
    """
    carpeta = carpeta_applio(nombre)
    if not carpeta.is_dir():
        return 0
    liberado = sum(f.stat().st_size for f in carpeta.rglob("*") if f.is_file())
    shutil.rmtree(carpeta, ignore_errors=True)
    return liberado
