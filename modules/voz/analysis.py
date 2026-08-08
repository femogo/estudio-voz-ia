"""Análisis de un audio de referencia y veredicto en cristiano.

La idea no es dar una nota: es decirle a quien sube el audio qué le pasa y
si merece la pena repetir la grabación.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# La lectura por trozos nació aquí y ahora la comparte todo el estudio:
# la separación de pistas y la conversión de canto tienen el mismo
# problema de memoria, sólo que con ficheros más grandes.
from server.audio import (
    AudioIlegible,
    Ficha,
    decodificar,
    enmarcar as _enmarcar,
    inspeccionar,
    tramos as _tramos,
    trozos_pcm,
)

log = logging.getLogger("musica.voz.analisis")

UTILIZABLE = "utilizable"
MEJORABLE = "mejorable"
INSERVIBLE = "inservible"

# El modelo sólo mira los primeros 10 s, pero con menos de 4 s no hay timbre
# suficiente que copiar.
MINIMO_SEGUNDOS = 4.0
SEGUNDOS_REFERENCIA_GUARDADOS = 60
IDEAL_SEGUNDOS = 8.0
MAXIMO_UTIL_SEGUNDOS = 40.0


@dataclass
class Analisis:
    duracion_s: float
    analizado_s: float
    sample_rate: int
    canales: int
    pico: float
    saturacion_pct: float
    ruido_db: float
    voz_db: float
    snr_db: float
    reverberacion_s: float | None
    reverberacion: str
    silencio_pct: float
    silencios: int
    veredicto: str = MEJORABLE
    motivos: list[str] = field(default_factory=list)
    consejos: list[str] = field(default_factory=list)

    def como_dict(self) -> dict[str, Any]:
        return asdict(self)


def _db(valor: float | np.ndarray) -> Any:
    return 20.0 * np.log10(np.maximum(valor, 1e-10))


TECHO = 0.985


def _saturacion_por_trozos(mascara: np.ndarray, pendiente: int) -> tuple[int, int]:
    """Cuenta muestras en racha llevándose la racha que quedó abierta.

    Una racha de recorte puede empezar en un bloque y acabar en el
    siguiente; si cada bloque se contase por su cuenta se partirían.
    """
    if mascara.size == 0:
        return 0, pendiente

    contadas = 0

    # Si este bloque no empieza tocando el techo, la racha que venía abierta
    # se cierra aquí y se cobra ahora.
    if pendiente and not mascara[0]:
        if pendiente >= 3:
            contadas += pendiente
        pendiente = 0

    for ini, fin in _tramos(mascara, minimo=1):
        largo = fin - ini
        if ini == 0 and pendiente:
            largo += pendiente
            pendiente = 0
        if fin == len(mascara):
            pendiente = largo  # sigue abierta: se decide en el próximo bloque
            break
        if largo >= 3:
            contadas += largo

    return contadas, pendiente


# ── medidas ───────────────────────────────────────────────────────────


def analizar(ruta: Path) -> Analisis:
    from server import config

    ficha = inspeccionar(ruta)
    sr, canales = ficha.sample_rate, ficha.canales

    tope = float(config.SEGUNDOS_ANALISIS)
    recortado = bool(ficha.duracion_s and ficha.duracion_s > tope + 1)

    # Energía por ventanas de ~23 ms.
    ventana = max(256, int(sr * 0.023))
    salto = ventana // 2

    pico = 0.0
    saturadas = 0
    pendiente = 0
    muestras = 0
    sobrante = np.zeros(0, np.float32)
    energias: list[np.ndarray] = []

    for bloque in trozos_pcm(ruta, canales, sr, tope if recortado else None):
        muestras += len(bloque)
        pico = max(pico, float(np.abs(bloque).max()))

        # Saturación: muestras pegadas al techo en cualquier canal. Sólo
        # cuentan las que van en racha; un pico suelto no es recorte audible.
        tocando = (np.abs(bloque) >= TECHO).any(axis=1)
        nuevas, pendiente = _saturacion_por_trozos(tocando, pendiente)
        saturadas += nuevas

        # El enmarcado también cruza bloques: se guarda la cola suelta.
        mono = bloque.mean(axis=1).astype(np.float32)
        buffer = np.concatenate([sobrante, mono]) if sobrante.size else mono
        if len(buffer) >= ventana:
            n = 1 + (len(buffer) - ventana) // salto
            marcos = _enmarcar(buffer, ventana, salto)
            energias.append(np.sqrt((marcos**2).mean(axis=1) + 1e-12))
            sobrante = buffer[n * salto:].copy()
        else:
            sobrante = buffer.copy()

    if pendiente >= 3:
        saturadas += pendiente
    if muestras == 0:
        raise AudioIlegible("El audio no contiene ninguna muestra.")

    analizado = muestras / sr
    duracion = ficha.duracion_s or analizado
    saturacion_pct = 100.0 * saturadas / max(muestras, 1)

    rms = np.concatenate(energias) if energias else np.array([1e-6])
    rms_db = _db(rms)

    # Suelo de ruido: el percentil bajo de la energía. Voz: el alto.
    ruido_db = float(np.percentile(rms_db, 10))
    voz_db = float(np.percentile(rms_db, 90))
    snr_db = voz_db - ruido_db

    # Silencios: por debajo del suelo de ruido más un margen.
    umbral_db = ruido_db + min(8.0, max(3.0, snr_db * 0.25))
    silencioso = rms_db < umbral_db
    tramos = _tramos(silencioso, minimo=int(0.35 * sr / salto))
    marcos_en_silencio = sum(fin - ini for ini, fin in tramos)
    silencio_pct = 100.0 * marcos_en_silencio / max(len(rms_db), 1)

    reverberacion = _estimar_reverberacion(rms_db, salto / sr, ruido_db, voz_db)

    analisis = Analisis(
        duracion_s=round(duracion, 2),
        analizado_s=round(analizado, 2),
        sample_rate=sr,
        canales=canales,
        pico=round(pico, 4),
        saturacion_pct=round(saturacion_pct, 3),
        ruido_db=round(ruido_db, 1),
        voz_db=round(voz_db, 1),
        snr_db=round(snr_db, 1),
        reverberacion_s=None if reverberacion is None else round(reverberacion, 2),
        reverberacion=_etiqueta_sala(reverberacion, voz_db - ruido_db),
        silencio_pct=round(silencio_pct, 1),
        silencios=len(tramos),
    )
    _dictaminar(analisis)
    return analisis


def _muestras_en_racha(mascara: np.ndarray, minimo: int) -> int:
    total = 0
    for ini, fin in _tramos(mascara, minimo):
        total += fin - ini
    return total


def _estimar_reverberacion(
    rms_db: np.ndarray, segundos_por_marco: float, ruido_db: float, voz_db: float
) -> float | None:
    """Cola de reverberación aproximada, o None si no hay flanco medible.

    No es una medida de sala: no hay respuesta al impulso, y el número que
    sale no vale como RT60 real. Lo que sí distingue con fiabilidad es un
    cuarto seco (~0,2) de uno vivo (~1). Por eso fuera se usa la etiqueta,
    no la cifra.
    """
    n = len(rms_db)
    ancho = max(2, int(0.15 / segundos_por_marco))
    if n < 3 * ancho:
        return None

    # Un poco de mediana para que el jitter de trama no invente valles.
    suave = np.copy(rms_db)
    if n >= 3:
        suave[1:-1] = np.median(
            np.stack([rms_db[:-2], rms_db[1:-1], rms_db[2:]]), axis=0
        )

    tasas: list[float] = []
    i = ancho
    while i < n - ancho:
        # Valle: mínimo local claramente por debajo de lo que venía antes.
        ventana = suave[i - ancho : i + ancho + 1]
        if suave[i] > ventana.min():
            i += 1
            continue

        anterior = suave[max(0, i - 2 * ancho) : i]
        if anterior.size == 0:
            i += 1
            continue

        p = int(np.argmax(anterior)) + max(0, i - 2 * ancho)
        pico = float(suave[p])
        if pico < voz_db - 12:
            i += 1
            continue

        # Se cronometra sólo el flanco: de 5 dB por debajo del pico a 25.
        # Medir hasta el fondo del valle diluiría la pendiente con el rato
        # que el audio pasa ya callado.
        alto = pico - 5.0
        bajo = max(pico - 25.0, ruido_db + 3.0)

        a = p
        while a < i and suave[a] > alto:
            a += 1
        b = a
        while b < i and suave[b] > bajo:
            b += 1

        flanco = suave[a : b + 1]
        caida = float(suave[a]) - float(suave[b])

        if caida >= 8.0:
            if len(flanco) >= 3:
                # Recta de mínimos cuadrados: menos sensible a dónde caen
                # exactamente los extremos que medir sólo dos puntos.
                t = np.arange(len(flanco)) * segundos_por_marco
                pendiente = float(np.polyfit(t, flanco, 1)[0])
            else:
                pendiente = -caida / (max(b - a, 1) * segundos_por_marco)

            if pendiente < -1:
                rt = -60.0 / pendiente
                if 0.01 <= rt <= 3.0:
                    tasas.append(rt)
            i += ancho
            continue
        i += 1

    return float(np.median(tasas)) if tasas else None


# ── veredicto ─────────────────────────────────────────────────────────


def _dictaminar(a: Analisis) -> None:
    motivos: list[str] = []
    consejos: list[str] = []
    veredicto = UTILIZABLE

    def peor(nivel: str) -> None:
        nonlocal veredicto
        orden = {UTILIZABLE: 0, MEJORABLE: 1, INSERVIBLE: 2}
        if orden[nivel] > orden[veredicto]:
            veredicto = nivel

    if a.analizado_s + 1 < a.duracion_s:
        motivos.append(
            f"Dura {a.duracion_s / 60:.0f} min: se han analizado los primeros "
            f"{a.analizado_s / 60:.0f} min y se guardan los primeros "
            f"{SEGUNDOS_REFERENCIA_GUARDADOS} s como referencia."
        )

    if a.duracion_s < MINIMO_SEGUNDOS:
        peor(INSERVIBLE)
        motivos.append(
            f"Dura {a.duracion_s:.1f} s. Con menos de {MINIMO_SEGUNDOS:.0f} s no hay "
            "timbre suficiente que copiar y la voz saldrá genérica."
        )
        consejos.append(f"Graba entre {IDEAL_SEGUNDOS:.0f} y 20 segundos de habla continua.")
    elif a.duracion_s < IDEAL_SEGUNDOS:
        peor(MEJORABLE)
        motivos.append(
            f"Dura {a.duracion_s:.1f} s. Funciona, pero el parecido mejora bastante "
            f"a partir de {IDEAL_SEGUNDOS:.0f} s."
        )
    elif a.duracion_s > MAXIMO_UTIL_SEGUNDOS:
        motivos.append(
            f"Dura {a.duracion_s:.0f} s y el modelo sólo escucha los primeros "
            f"{10} s. El resto no estorba, pero tampoco sirve."
        )

    if a.saturacion_pct >= 1.0:
        peor(INSERVIBLE)
        motivos.append(
            f"Satura en el {a.saturacion_pct:.1f} % de las muestras. La distorsión "
            "forma parte del timbre que el modelo va a imitar."
        )
        consejos.append("Baja la ganancia del micrófono y vuelve a grabar.")
    elif a.saturacion_pct >= 0.05:
        peor(MEJORABLE)
        motivos.append(f"Roza el recorte en el {a.saturacion_pct:.2f} % de las muestras.")

    if a.snr_db < 10:
        peor(INSERVIBLE)
        motivos.append(
            f"La voz sólo sobresale {a.snr_db:.0f} dB sobre el ruido de fondo "
            f"({a.ruido_db:.0f} dBFS). El modelo clonará el ruido junto con la voz."
        )
        consejos.append("Apaga ventiladores y aire acondicionado, y acércate al micrófono.")
    elif a.snr_db < 20:
        peor(MEJORABLE)
        motivos.append(
            f"Ruido de fondo audible: la voz destaca {a.snr_db:.0f} dB sobre él. "
            "Por encima de 20 dB el resultado es notablemente más limpio."
        )

    if a.reverberacion in ("viva", "muy viva"):
        peor(MEJORABLE)
        motivos.append(
            "La sala suena viva: la voz tarda en apagarse y ese eco se queda pegado "
            "a la voz clonada."
            if a.reverberacion == "viva" else
            "La cola de la voz no llega a apagarse entre frases. Suele significar una "
            "sala muy reverberante, o una compresión que rellena los huecos."
        )
        consejos.append(
            "Graba en una habitación con cortinas, alfombra o ropa; evita baños y pasillos."
        )

    if a.silencio_pct >= 60:
        peor(INSERVIBLE)
        motivos.append(
            f"El {a.silencio_pct:.0f} % del audio es silencio. Queda muy poca voz real."
        )
    elif a.silencio_pct >= 35:
        peor(MEJORABLE)
        motivos.append(
            f"El {a.silencio_pct:.0f} % es silencio, repartido en {a.silencios} pausas. "
            "Se recortan los extremos, pero las pausas de en medio se quedan."
        )

    if a.pico < 0.05:
        peor(INSERVIBLE)
        motivos.append(f"El audio está prácticamente mudo (pico {a.pico:.3f}).")

    if a.canales > 1:
        motivos.append(f"Llega en {a.canales} canales; se mezcla a mono antes de usarlo.")
    if a.sample_rate != 24000:
        motivos.append(f"Viene a {a.sample_rate} Hz; se remuestrea a 24.000 Hz, que es lo que pide el modelo.")

    if veredicto == UTILIZABLE and not motivos:
        motivos.append("Duración, nivel, ruido y sala están en orden.")

    a.veredicto = veredicto
    a.motivos = motivos
    a.consejos = consejos


# ── normalización ─────────────────────────────────────────────────────


def normalizar(origen: Path, destino: Path, sample_rate: int = 24000) -> float:
    """Deja el audio como lo quiere el modelo: mono, al sr correcto, sin
    silencio en los extremos y con el nivel ajustado. Devuelve la duración.

    Sólo se guarda el principio: el modelo escucha los primeros 10 s y
    almacenar media hora de referencia no aporta nada.
    """
    import librosa
    import soundfile as sf

    from server import config

    x, sr = decodificar(origen, segundos=float(config.SEGUNDOS_REFERENCIA))

    if sr != sample_rate:
        x = librosa.resample(x, orig_sr=sr, target_sr=sample_rate)

    recortado, _ = librosa.effects.trim(x, top_db=35)
    if recortado.size > sample_rate * 0.5:
        x = recortado

    pico = float(np.abs(x).max())
    if pico > 0:
        x = x * (0.95 / pico)

    destino.parent.mkdir(parents=True, exist_ok=True)
    sf.write(destino, x.astype(np.float32), sample_rate, subtype="PCM_16")
    return len(x) / sample_rate


def _etiqueta_sala(reverberacion: float | None, snr_db: float) -> str:
    """La cifra no es fiable como RT60; la separación seco/vivo sí lo es."""
    if reverberacion is None:
        # Sin flanco medible: o no hay voz, o la cola nunca se apaga.
        return "muy viva" if snr_db > 15 else "sin datos"
    if reverberacion < 0.45:
        return "seca"
    return "viva"
