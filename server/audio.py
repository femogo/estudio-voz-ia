"""Lectura y escritura de audio a trozos, para todo el estudio.

Esto vivía dentro de `modules/voz/analysis.py` porque de momento sólo lo
usaba el análisis de las muestras. En cuanto apareció la separación de
pistas dejó de ser cosa de un módulo: una canción de cinco minutos en wav
son cientos de MB en float32 y este proceso además sostiene un modelo en
la GPU, así que nadie puede permitirse decodificar el fichero entero.

La regla es la misma en todas partes: se lee por bloques, se procesa por
bloques y se escribe por bloques. `bloques_solapados` añade lo que hace
falta cuando el proceso de en medio es una red neuronal a la que hay que
darle contexto: ventanas con solape y un crossfade que las cose sin que
se oiga la costura.
"""

from __future__ import annotations

import json
import logging
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger("musica.audio")

# Lo que se pide a ffmpeg de una vez. Cuatro MB de float32 son ~0,5 M
# muestras: suficiente para que el coste por lectura no se note y poco
# para que el pico de memoria dé igual.
LECTURA = 4 * 1024 * 1024


class AudioIlegible(ValueError):
    """El fichero no tiene una pista de audio que se pueda decodificar."""


@dataclass(frozen=True)
class Ficha:
    """Lo que ffprobe cuenta del fichero antes de tocar una sola muestra."""

    sample_rate: int
    canales: int
    duracion_s: float


def inspeccionar(ruta: Path) -> Ficha:
    orden = [
        "ffprobe", "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=sample_rate,channels:format=duration",
        "-of", "json", str(ruta),
    ]
    try:
        salida = subprocess.run(orden, capture_output=True, timeout=60, check=True).stdout
        datos = json.loads(salida)
        flujo = datos["streams"][0]
        return Ficha(
            sample_rate=int(flujo["sample_rate"]),
            canales=int(flujo["channels"]),
            duracion_s=float(datos.get("format", {}).get("duration", 0.0) or 0.0),
        )
    except (subprocess.SubprocessError, KeyError, IndexError,
            ValueError, json.JSONDecodeError) as exc:
        raise AudioIlegible("El fichero no contiene una pista de audio legible.") from exc


def trozos_pcm(ruta: Path, canales: int, sample_rate: int,
               segundos: float | None = None,
               desde: float | None = None) -> Iterator[np.ndarray]:
    """Va soltando el audio decodificado en bloques de unos 4 MB.

    Nunca hay más de un bloque en memoria. Cada bloque llega con forma
    (muestras, canales); el troceo por bytes no respeta la frontera entre
    muestras, así que la cola suelta se guarda para el siguiente.
    """
    orden = ["ffmpeg", "-v", "error"]
    # -ss antes de -i es el salto rápido: ffmpeg se coloca por índice en
    # vez de decodificar y tirar todo lo anterior.
    if desde:
        orden += ["-ss", f"{desde:.3f}"]
    if segundos:
        orden += ["-t", f"{segundos:.3f}"]
    orden += ["-i", str(ruta), "-f", "f32le",
              "-ac", str(canales), "-ar", str(sample_rate), "-"]

    proceso = subprocess.Popen(orden, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    ancho = 4 * canales
    resto = b""
    codigo, error = 0, ""
    try:
        while True:
            bruto = proceso.stdout.read(LECTURA)
            if not bruto:
                break
            bruto = resto + bruto
            sobra = len(bruto) % ancho
            bruto, resto = (bruto[:-sobra], bruto[-sobra:]) if sobra else (bruto, b"")
            if bruto:
                yield np.frombuffer(bruto, dtype=np.float32).reshape(-1, canales)
        error = proceso.stderr.read().decode("utf-8", "replace").strip()
        codigo = proceso.wait()
    finally:
        proceso.stdout.close()
        proceso.stderr.close()
        if proceso.poll() is None:
            proceso.kill()
            proceso.wait()

    if codigo != 0:
        ultima = error.splitlines()[-1] if error else "error desconocido"
        raise AudioIlegible(f"ffmpeg no ha podido leer el audio: {ultima}")


def decodificar(ruta: Path, segundos: float | None = None) -> tuple[np.ndarray, int]:
    """Decodifica a mono y en memoria. Sólo para tramos ya acotados."""
    ficha = inspeccionar(ruta)
    trozos = [t.mean(axis=1) for t in
              trozos_pcm(ruta, ficha.canales, ficha.sample_rate, segundos)]
    if not trozos:
        raise AudioIlegible("El audio no contiene ninguna muestra.")
    return np.concatenate(trozos).astype(np.float32), ficha.sample_rate


# ── ventanas con solape ───────────────────────────────────────────────


@dataclass(frozen=True)
class Ventana:
    """Un tramo de audio y qué parte de él sirve de verdad."""

    audio: np.ndarray     # (muestras, canales), el bloque entero
    inicio: int           # muestra de la canción en la que empieza `audio`
    util_desde: int       # primera muestra aprovechable del bloque
    util_hasta: int       # última + 1
    solape_util: int      # cuánto se solapa lo aprovechable con el bloque siguiente
    indice: int
    total: int

    @property
    def primera(self) -> bool:
        return self.indice == 0

    @property
    def ultima(self) -> bool:
        return self.indice == self.total - 1

    def util(self, audio: np.ndarray | None = None) -> np.ndarray:
        """Recorta a la parte aprovechable, del bloque o de lo que salió de él."""
        x = self.audio if audio is None else audio
        return x[self.util_desde:self.util_hasta]


def bloques_solapados(
    ruta: Path, sample_rate: int, canales: int,
    segundos_bloque: float, segundos_solape: float,
    duracion_s: float | None = None,
    segundos_descarte: float | None = None,
) -> Iterator[Ventana]:
    """Ventanas consecutivas con solape, leyendo del disco sobre la marcha.

    El solape hace dos cosas que conviene no confundir. Una es dar
    contexto al modelo: una red que ve un corte seco en el borde inventa
    lo que no había, y esa basura sale justo en los extremos del bloque.
    La otra es tener material con el que hacer el crossfade.

    Si se cosen los bloques por el borde se está cosiendo precisamente por
    donde el modelo peor trabaja, y la costura se oye. Por eso el solape
    se reparte: `segundos_descarte` en cada extremo van a la basura y el
    crossfade se hace en lo que queda en medio, que son muestras en las
    que los dos bloques tenían contexto suficiente.

        bloque k    [····|=========|····]
        bloque k+1            [····|=========|····]
                               ^^^^ descartado
                                    ^^^^^ aquí se cose

    La memoria no depende de lo que dure la canción, sólo de
    `segundos_bloque`.
    """
    descarte = segundos_solape / 3 if segundos_descarte is None else segundos_descarte
    if segundos_solape >= segundos_bloque / 2:
        raise ValueError("El solape debe ser menor que la mitad del bloque.")
    if 2 * descarte >= segundos_solape:
        raise ValueError("Se descarta más de lo que hay de solape; no quedaría costura.")

    ficha_dur = duracion_s if duracion_s is not None else inspeccionar(ruta).duracion_s
    muestras_bloque = int(segundos_bloque * sample_rate)
    muestras_solape = int(segundos_solape * sample_rate)
    muestras_descarte = int(descarte * sample_rate)
    avance = muestras_bloque - muestras_solape
    solape_util = muestras_solape - 2 * muestras_descarte
    total_muestras = max(int(ficha_dur * sample_rate), 1)

    total = max(1, -(-max(total_muestras - muestras_solape, 1) // avance))

    for indice in range(total):
        inicio = indice * avance
        if inicio >= total_muestras and indice > 0:
            break

        # Se relee el solape en vez de guardarlo: cuesta una lectura de
        # disco y ahorra tener dos bloques vivos a la vez.
        trozos = list(trozos_pcm(
            ruta, canales, sample_rate,
            segundos=segundos_bloque,
            desde=inicio / sample_rate if inicio else None,
        ))
        if not trozos:
            break
        audio = np.concatenate(trozos, axis=0)
        if audio.size == 0:
            break

        ultima = indice == total - 1 or inicio + len(audio) >= total_muestras
        util_desde = 0 if indice == 0 else muestras_descarte
        util_hasta = len(audio) if ultima else len(audio) - muestras_descarte

        yield Ventana(
            audio=audio, inicio=inicio,
            util_desde=util_desde, util_hasta=max(util_hasta, util_desde + 1),
            solape_util=0 if ultima else solape_util,
            indice=indice, total=total,
        )
        if ultima:
            break


def crossfade(anterior: np.ndarray, siguiente: np.ndarray) -> np.ndarray:
    """Mezcla dos tramos del mismo largo con una rampa igual-potencia.

    Lineal sobre la amplitud haría un hueco audible en mitad de la unión
    cuando las dos señales no están correlacionadas, que es justo lo que
    pasa entre dos pasadas distintas de un modelo. La rampa en coseno
    mantiene la potencia constante.
    """
    n = min(len(anterior), len(siguiente))
    if n == 0:
        return siguiente[:0]
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    sube = np.sin(t * np.pi / 2)[:, None]
    baja = np.cos(t * np.pi / 2)[:, None]
    if anterior.ndim == 1:
        sube, baja = sube[:, 0], baja[:, 0]
    return (anterior[:n] * baja + siguiente[:n] * sube).astype(np.float32)


class Escritor:
    """Escribe un wav según llega, sin acumularlo entero en memoria.

    Guarda en el aire sólo la cola pendiente de coser con el bloque que
    viene detrás.
    """

    def __init__(self, destino: Path, sample_rate: int, canales: int,
                 subtipo: str = "PCM_16") -> None:
        import soundfile as sf

        destino.parent.mkdir(parents=True, exist_ok=True)
        self.destino = destino
        self.sample_rate = sample_rate
        self.canales = canales
        self._f = sf.SoundFile(destino, mode="w", samplerate=sample_rate,
                               channels=canales, subtype=subtipo)
        self._cola: np.ndarray | None = None
        self.escritas = 0

    def añadir(self, audio: np.ndarray, solape: int = 0) -> None:
        """Añade un tramo cosiéndolo con `solape` muestras de crossfade."""
        audio = _dos_dimensiones(audio, self.canales)
        if self._cola is not None:
            unido = crossfade(self._cola, audio[:len(self._cola)])
            self._escribir(unido)
            audio = audio[len(self._cola):]
            self._cola = None

        if solape > 0 and len(audio) > solape:
            self._cola = audio[-solape:].copy()
            audio = audio[:-solape]

        self._escribir(audio)

    def _escribir(self, audio: np.ndarray) -> None:
        if audio.size:
            self._f.write(audio)
            self.escritas += len(audio)

    def cerrar(self) -> float:
        """Cierra y devuelve la duración escrita en segundos."""
        if self._cola is not None:
            self._escribir(self._cola)
            self._cola = None
        self._f.close()
        return self.escritas / self.sample_rate

    def __enter__(self) -> Escritor:
        return self

    def __exit__(self, *_) -> None:
        try:
            self.cerrar()
        except Exception:
            log.exception("Fallo cerrando %s", self.destino)


def _dos_dimensiones(audio: np.ndarray, canales: int) -> np.ndarray:
    if audio.ndim == 1:
        audio = audio[:, None]
    if audio.shape[1] == 1 and canales > 1:
        audio = np.repeat(audio, canales, axis=1)
    elif audio.shape[1] > canales:
        audio = audio[:, :canales]
    return audio.astype(np.float32)


# ── utilidades de trama, compartidas ──────────────────────────────────


def enmarcar(x: np.ndarray, ventana: int, salto: int) -> np.ndarray:
    """Vista enmarcada sin copiar: filas solapadas sobre el mismo buffer."""
    if len(x) < ventana:
        return x[None, :] if len(x) else np.zeros((0, ventana), np.float32)
    n = 1 + (len(x) - ventana) // salto
    pasos = x.strides[0]
    return np.lib.stride_tricks.as_strided(x, (n, ventana), (salto * pasos, pasos))


def tramos(mascara: np.ndarray, minimo: int) -> list[tuple[int, int]]:
    """Tramos contiguos de True con al menos `minimo` elementos."""
    if mascara.size == 0:
        return []
    cambios = np.diff(mascara.astype(np.int8))
    inicios = list(np.flatnonzero(cambios == 1) + 1)
    finales = list(np.flatnonzero(cambios == -1) + 1)
    if mascara[0]:
        inicios.insert(0, 0)
    if mascara[-1]:
        finales.append(len(mascara))
    return [(i, f) for i, f in zip(inicios, finales) if f - i >= max(1, minimo)]


def limitar(audio: np.ndarray, techo: float = 0.97) -> np.ndarray:
    """Baja el conjunto si algún pico se pasa. Sin esto el wav satura."""
    if audio.size == 0:
        return audio
    pico = float(np.abs(audio).max())
    if pico > techo:
        audio = audio * (techo / pico)
    return audio.astype(np.float32)


__all__ = [
    "AudioIlegible", "Escritor", "Ficha", "Ventana",
    "bloques_solapados", "crossfade", "decodificar", "enmarcar",
    "inspeccionar", "limitar", "tramos", "trozos_pcm",
]
