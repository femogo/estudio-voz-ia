"""El camino de una canción: separar, convertir la voz, volver a mezclar.

Las dos piezas pesadas viven fuera: la separación en `server/separacion.py`
y la conversión en `rvc.py`. Aquí está lo que las une, que es donde están
los detalles que hacen que el resultado encaje con el original en vez de
ir desplazándose.

## Por qué todo vuelve siempre a 44.100 Hz

La separación trabaja a 44.100 Hz porque es lo que pide htdemucs. El
modelo de RVC devuelve a 40.000 Hz, que es su frecuencia de
entrenamiento. Si se dejara así, la voz convertida duraría lo mismo en
segundos pero tendría otro número de muestras, y al mezclarla con el
instrumental habría que ir arrastrando dos rejillas de tiempo distintas.

Así que cada bloque, en cuanto vuelve del convertidor, se remuestrea a
44.100 y se ajusta al número exacto de muestras que tenía a la entrada.
El ajuste importa: medido, el convertidor devuelve unos 20 ms de menos
por bloque, y veinte bloques de una canción larga son casi medio segundo
de desfase acumulado contra el instrumental.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from server import config, separacion
from server.audio import Escritor, bloques_solapados, inspeccionar, limitar, trozos_pcm

from . import rvc

log = logging.getLogger("musica.canto.motor")

SR = separacion.SAMPLE_RATE   # 44.100, la rejilla de tiempo de todo esto

# La conversión se hace por bloques por lo mismo que la separación: para
# que el pico de memoria no dependa de lo que dure la canción. El solape
# es más generoso que en la separación porque RVC necesita contexto para
# decidir el tono, y en el primer y el último medio segundo de lo que ve
# la curva de tono va perdida.
SEGUNDOS_BLOQUE = float(config.SEGUNDOS_BLOQUE_CONVERSION)
SEGUNDOS_SOLAPE = 6.0
SEGUNDOS_DESCARTE = 2.0


@dataclass
class Resultado:
    """Todo lo que deja un trabajo de canto."""

    cancion: Path | None = None
    voz: Path | None = None
    stems: dict[str, Path] = field(default_factory=dict)
    duracion_s: float = 0.0
    detalles: dict[str, Any] = field(default_factory=dict)


def convertir_voz(
    origen: Path,
    destino: Path,
    modelo: Path,
    indice: Path | None,
    parametros: rvc.Parametros,
    temporal: Path,
    avance: Callable[[float, str], None] | None = None,
    comprobar: Callable[[], None] | None = None,
    duracion_s: float | None = None,
) -> Path:
    """Pasa una voz seca por el modelo, bloque a bloque.

    `origen` puede ser un stem vocal recién separado o una grabación
    directa. Sale a 44.100 Hz mono, con la misma duración que entró.
    """
    import librosa
    import soundfile as sf

    ficha = inspeccionar(origen)
    duracion = duracion_s if duracion_s is not None else ficha.duracion_s
    if duracion <= 0:
        raise ValueError("La voz que se quiere convertir está vacía.")

    temporal.mkdir(parents=True, exist_ok=True)
    entrada_bloque = temporal / "bloque_entrada.wav"
    salida_bloque = temporal / "bloque_salida.wav"

    escritor = Escritor(destino, SR, 1)
    try:
        with rvc.convertidor() as convertidor:
            ventanas = bloques_solapados(
                origen, SR, 1, SEGUNDOS_BLOQUE, SEGUNDOS_SOLAPE,
                duracion_s=duracion, segundos_descarte=SEGUNDOS_DESCARTE,
            )
            for ventana in ventanas:
                if comprobar:
                    comprobar()
                if avance:
                    avance(ventana.indice / max(ventana.total, 1),
                           f"Convirtiendo la voz · bloque {ventana.indice + 1} "
                           f"de {ventana.total}")

                muestras = len(ventana.audio)
                sf.write(entrada_bloque, ventana.audio[:, 0], SR, subtype="PCM_16")
                salida_bloque.unlink(missing_ok=True)
                convertidor.convertir(entrada_bloque, salida_bloque,
                                      modelo, indice, parametros)

                convertido, sr_salida = sf.read(salida_bloque, dtype="float32")
                if convertido.ndim > 1:
                    convertido = convertido.mean(axis=1)
                if sr_salida != SR:
                    convertido = librosa.resample(
                        convertido, orig_sr=sr_salida, target_sr=SR, res_type="soxr_hq")

                # Que el bloque salga con exactamente las muestras que
                # entró: si no, cada bloque aporta su pequeño desfase y al
                # final la voz va por detrás del instrumental.
                convertido = _ajustar(convertido, muestras)
                escritor.añadir(ventana.util(convertido[:, None]),
                                solape=ventana.solape_util)

        duracion_real = escritor.cerrar()
        if avance:
            avance(1.0, "Voz convertida")
        log.info("Voz convertida: %.2f s (entrada %.2f s)", duracion_real, duracion)
        return destino
    except Exception:
        try:
            escritor.cerrar()
        except Exception:
            pass
        destino.unlink(missing_ok=True)
        raise
    finally:
        entrada_bloque.unlink(missing_ok=True)
        salida_bloque.unlink(missing_ok=True)


def _ajustar(x: np.ndarray, muestras: int) -> np.ndarray:
    """Recorta o rellena con silencio hasta el número exacto de muestras."""
    if len(x) == muestras:
        return x
    if len(x) > muestras:
        return x[:muestras]
    return np.pad(x, (0, muestras - len(x)))


def mezclar(
    voz: Path,
    instrumental: Path,
    destino: Path,
    balance: float = 0.5,
    avance: Callable[[float, str], None] | None = None,
) -> float:
    """Vuelve a juntar la voz convertida con el instrumental.

    `balance` va de 0 (sólo instrumental) a 1 (sólo voz); 0,5 deja las dos
    a su nivel original, que es como estaban en la canción. A los lados se
    sube una y se baja la otra, en decibelios y no en proporción lineal,
    porque el oído funciona así: un balance de 0,75 sube la voz 6 dB y baja
    el instrumental otros 6.

    Se mezcla por trozos, sin cargar ninguna de las dos pistas entera.
    """
    import soundfile as sf

    ganancia_voz, ganancia_inst = _ganancias(balance)

    dur_voz = inspeccionar(voz).duracion_s
    dur_inst = inspeccionar(instrumental).duracion_s
    total = max(int(max(dur_voz, dur_inst) * SR), 1)

    lector_voz = trozos_pcm(voz, 1, SR)
    lector_inst = trozos_pcm(instrumental, separacion.CANALES, SR)

    escritor = Escritor(destino, SR, separacion.CANALES)
    resto_voz = np.zeros((0, 1), np.float32)
    resto_inst = np.zeros((0, separacion.CANALES), np.float32)
    escritas = 0

    try:
        while escritas < total:
            resto_voz, hay_voz = _rellenar(lector_voz, resto_voz)
            resto_inst, hay_inst = _rellenar(lector_inst, resto_inst)
            if not hay_voz and not hay_inst and not len(resto_voz) and not len(resto_inst):
                break

            n = min(len(resto_voz) or len(resto_inst),
                    len(resto_inst) or len(resto_voz))
            if n == 0:
                break

            trozo_voz = np.repeat(resto_voz[:n], separacion.CANALES, axis=1)
            mezcla = trozo_voz * ganancia_voz + resto_inst[:n] * ganancia_inst
            escritor.añadir(mezcla)
            escritas += n
            resto_voz, resto_inst = resto_voz[n:], resto_inst[n:]

            if avance and total:
                avance(min(escritas / total, 1.0), "Mezclando")

        duracion = escritor.cerrar()
    except Exception:
        try:
            escritor.cerrar()
        except Exception:
            pass
        destino.unlink(missing_ok=True)
        raise

    # El limitador va al final y sobre el fichero ya escrito: sumar dos
    # pistas que por separado no saturaban puede pasarse del techo.
    _limitar_fichero(destino)
    log.info("Mezcla lista: %.2f s (voz %.2f s, instrumental %.2f s, balance %.2f)",
             duracion, dur_voz, dur_inst, balance)
    return duracion


def _ganancias(balance: float) -> tuple[float, float]:
    balance = float(max(0.0, min(1.0, balance)))
    # ±12 dB de recorrido total, repartidos simétricamente.
    db = (balance - 0.5) * 24.0
    return float(10 ** (db / 20)), float(10 ** (-db / 20))


def _rellenar(lector, resto: np.ndarray) -> tuple[np.ndarray, bool]:
    """Pide un trozo más al lector si queda poco en el buffer."""
    if len(resto) >= SR:
        return resto, True
    try:
        trozo = next(lector)
    except StopIteration:
        return resto, False
    return (np.concatenate([resto, trozo]) if len(resto) else trozo), True


def _limitar_fichero(ruta: Path) -> None:
    """Baja el conjunto si la suma se ha pasado del techo.

    Se mira primero el pico leyendo por trozos y sólo se reescribe si hace
    falta, para no copiar un fichero de cientos de MB por nada.
    """
    import soundfile as sf

    ficha = inspeccionar(ruta)
    pico = 0.0
    for trozo in trozos_pcm(ruta, ficha.canales, ficha.sample_rate):
        pico = max(pico, float(np.abs(trozo).max()))
    if pico <= 0.99 or pico == 0:
        return

    factor = 0.97 / pico
    temporal = ruta.with_suffix(".limitado.wav")
    with sf.SoundFile(temporal, mode="w", samplerate=ficha.sample_rate,
                      channels=ficha.canales, subtype="PCM_16") as destino:
        for trozo in trozos_pcm(ruta, ficha.canales, ficha.sample_rate):
            destino.write(trozo * factor)
    shutil.move(str(temporal), ruta)
    log.info("La mezcla llegaba a %.3f; se ha bajado %.1f dB", pico, 20 * np.log10(factor))


# ── los dos flujos ────────────────────────────────────────────────────


def cancion_completa(
    origen: Path,
    carpeta: Path,
    modelo: Path,
    indice: Path | None,
    parametros: rvc.Parametros,
    balance: float = 0.5,
    avance: Callable[[float, str], None] | None = None,
    comprobar: Callable[[], None] | None = None,
) -> Resultado:
    """Canción entera: se separa, se convierte la voz y se vuelve a mezclar.

    Los tres modelos que intervienen no coinciden nunca en la GPU: la
    separación entra y sale por el gestor de modelos, y el convertidor es
    un proceso aparte que se levanta después y se cierra al acabar.
    """
    carpeta.mkdir(parents=True, exist_ok=True)
    temporal = carpeta / "_temp"

    def tramo(desde: float, hasta: float):
        return lambda f, m: avance(desde + (hasta - desde) * f, m) if avance else None

    # 1. Separar. 0-45 %.
    pistas = separacion.separar(
        origen, carpeta / "pistas",
        avance=tramo(0.0, 0.45), comprobar=comprobar,
    )

    # 2. Convertir la voz. 45-90 %.
    voz = convertir_voz(
        pistas.voz, carpeta / "voz_convertida.wav", modelo, indice, parametros,
        temporal=temporal, avance=tramo(0.45, 0.90), comprobar=comprobar,
        duracion_s=pistas.duracion_s,
    )

    # 3. Volver a mezclar. 90-100 %.
    cancion = carpeta / "cancion.wav"
    duracion = mezclar(voz, pistas.instrumental, cancion, balance,
                       avance=tramo(0.90, 1.0))

    shutil.rmtree(temporal, ignore_errors=True)
    return Resultado(
        cancion=cancion, voz=voz, stems=dict(pistas.ficheros),
        duracion_s=duracion,
        detalles={"separador": separacion.NOMBRE_MODELO, "balance": balance},
    )


def voz_sola(
    origen: Path,
    carpeta: Path,
    modelo: Path,
    indice: Path | None,
    parametros: rvc.Parametros,
    avance: Callable[[float, str], None] | None = None,
    comprobar: Callable[[], None] | None = None,
) -> Resultado:
    """Flujo secundario: una voz ya seca, sin separación previa.

    Vale para una grabación propia cantando o para cualquier voz sin
    acompañamiento. Si trae música de fondo, entra tal cual en el modelo
    y sale mal; para eso está el otro flujo.
    """
    carpeta.mkdir(parents=True, exist_ok=True)
    temporal = carpeta / "_temp"

    voz = convertir_voz(
        origen, carpeta / "voz_convertida.wav", modelo, indice, parametros,
        temporal=temporal, avance=avance, comprobar=comprobar,
    )
    shutil.rmtree(temporal, ignore_errors=True)
    return Resultado(cancion=voz, voz=voz, duracion_s=inspeccionar(voz).duracion_s)
