"""¿Este material sirve para entrenar una voz que cante?

Un modelo de conversión de timbre aprende a sonar como quien grabó el
material, pero sólo dentro del terreno que ese material pisó. Si alguien
sube nueve minutos hablando, el modelo no habrá visto una nota aguda
sostenida en su vida y al pedírsela improvisará: sale metálico, con la
afinación bailando y la vocal deformada.

Eso no se puede adivinar por el nombre del fichero, pero sí se mide.
Cantar y hablar dejan huellas distintas en la curva de tono:

- **Rango.** Al hablar, el tono se mueve en una franja estrecha —una
  sexta larga, tirando por alto—. Al cantar se recorre la tesitura
  entera, y ahí hay dos octavas con facilidad.
- **Notas sostenidas.** Hablando, el tono no se está quieto ni un
  momento: sube y baja continuamente. Cantando se planta en una nota y
  la mantiene. La proporción de tiempo con el tono estable es lo que
  mejor separa las dos cosas.

Ninguna de las dos por separado decide: una lectura muy teatral tiene
rango, y una frase acabada en vocal larga tiene algo de sostenido. Se
usan juntas.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from server.audio import decodificar

log = logging.getLogger("musica.canto.tono")

CANTA = "canta"
HABLA = "habla"
INSUFICIENTE = "insuficiente"

# Franja de análisis: desde un do grave de barítono hasta bien arriba de
# una soprano. Salirse por abajo invita a los errores de octava.
MINIMO_HZ = 65.0     # ~do1
MAXIMO_HZ = 1100.0   # ~do6

SR = 16000
SALTO = 256          # 16 ms por trama

# Cuánto material se mira. Hay que mirarlo entero: quien graba material
# para clonar su voz suele leer primero y cantar al final, así que
# quedarse con los primeros minutos es justo la manera de no ver nunca el
# canto. Medido: con los tres primeros minutos de una grabación de nueve
# que sí acaba cantando, el veredicto salía «habla».
SEGUNDOS_MAXIMO = 1800.0

# Una nota se considera sostenida si el tono se queda dentro de esta
# franja durante al menos este tiempo. Semitono y medio parece mucho para
# «quieto», pero un vibrato normal se mueve ±0,5 st y con una tolerancia
# más estrecha ninguna nota cantada de verdad cuenta como sostenida.
TOLERANCIA_ST = 1.5
SOSTENIDO_MS = 250

# La curva de pyin trae saltos de octava sueltos que ensucian tanto el
# rango como el sostenido. Una mediana corta se los lleva sin tocar la
# forma de la melodía.
SUAVIZADO = 5

# Umbrales de decisión. Salen de mirar dónde caen los dos tipos de
# material; están puestos con holgura para no marcar como «habla» una
# grabación que sí trae canto.
RANGO_CANTO_ST = 11.0
SOSTENIDO_CANTO_PCT = 12.0


@dataclass
class Tesitura:
    """El rango de alturas del material y qué se deduce de él."""

    veredicto: str = INSUFICIENTE
    # Extremos en Hz y en nombre de nota, recortando el 5 % de cada punta
    # para que un gallo aislado no invente una octava de tesitura.
    grave_hz: float = 0.0
    agudo_hz: float = 0.0
    grave_nota: str = ""
    agudo_nota: str = ""
    mediana_hz: float = 0.0
    rango_st: float = 0.0
    sostenido_pct: float = 0.0
    sonoro_pct: float = 0.0
    analizado_s: float = 0.0
    motivos: list[str] = field(default_factory=list)

    @property
    def canta(self) -> bool:
        return self.veredicto == CANTA

    def como_dict(self) -> dict[str, Any]:
        return asdict(self)


_NOTAS = ("do", "do#", "re", "re#", "mi", "fa", "fa#", "sol", "sol#", "la", "la#", "si")


def nombre_nota(hz: float) -> str:
    """Nota más cercana, en notación latina con la octava científica."""
    if hz <= 0:
        return ""
    semitonos = 12 * np.log2(hz / 440.0) + 69  # 69 = la4 en MIDI
    n = int(round(semitonos))
    return f"{_NOTAS[n % 12]}{n // 12 - 1}"


def analizar(ruta: Path, segundos: float = SEGUNDOS_MAXIMO) -> Tesitura:
    """Mide la curva de tono del material y dictamina si trae canto."""
    import librosa

    x, sr = decodificar(ruta, segundos=segundos)
    if sr != SR:
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)

    t = Tesitura(analizado_s=round(len(x) / SR, 1))
    if len(x) < SR:
        t.motivos.append("El audio dura menos de un segundo.")
        return t

    # pyin da además la probabilidad de que la trama sea sonora, que es
    # lo que hace falta para no medir el tono del silencio.
    f0, sonoro, _prob = librosa.pyin(
        x, fmin=MINIMO_HZ, fmax=MAXIMO_HZ, sr=SR,
        frame_length=1024, hop_length=SALTO,
    )
    f0 = _suavizar(f0, sonoro)
    validas = f0[sonoro & np.isfinite(f0)]
    t.sonoro_pct = round(100.0 * len(validas) / max(len(f0), 1), 1)

    if len(validas) < 50:
        t.motivos.append(
            "Casi no hay tramos con tono reconocible: o hay muy poca voz o está "
            "tapada por otra cosa."
        )
        return t

    grave = float(np.percentile(validas, 5))
    agudo = float(np.percentile(validas, 95))
    t.grave_hz = round(grave, 1)
    t.agudo_hz = round(agudo, 1)
    t.grave_nota = nombre_nota(grave)
    t.agudo_nota = nombre_nota(agudo)
    t.mediana_hz = round(float(np.median(validas)), 1)
    t.rango_st = round(float(12 * np.log2(agudo / max(grave, 1e-6))), 1)
    t.sostenido_pct = round(_sostenido(f0, sonoro), 1)

    _dictaminar(t)
    return t


def _suavizar(f0: np.ndarray, sonoro: np.ndarray) -> np.ndarray:
    """Mediana corta sobre las tramas sonoras, para quitar saltos sueltos."""
    salida = np.array(f0, dtype=np.float64, copy=True)
    valido = sonoro & np.isfinite(f0)
    if valido.sum() < SUAVIZADO:
        return salida

    relleno = SUAVIZADO // 2
    apoyado = np.pad(np.where(valido, f0, np.nan), relleno, constant_values=np.nan)
    marcos = enmarcar_nan(apoyado, SUAVIZADO)
    # Las ventanas que caen en un tramo mudo son todo NaN, y eso a numpy
    # le parece digno de aviso. Aquí es lo normal: se filtran después.
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mediana = np.nanmedian(marcos, axis=1)
    salida[valido] = mediana[: len(salida)][valido]
    return salida


def enmarcar_nan(x: np.ndarray, ventana: int) -> np.ndarray:
    """Ventanas deslizantes de una en una muestra, sin copiar."""
    n = len(x) - ventana + 1
    paso = x.strides[0]
    return np.lib.stride_tricks.as_strided(x, (n, ventana), (paso, paso))


def _sostenido(f0: np.ndarray, sonoro: np.ndarray) -> float:
    """Porcentaje de tramas sonoras que caen dentro de una nota mantenida.

    Una trama cuenta si existe una ventana del largo mínimo que la
    contiene y en la que el tono no se sale de la tolerancia. Se mira con
    ventana deslizante y no buscando rachas: así una nota con vibrato,
    que sube y baja todo el rato pero no se va a ninguna parte, sigue
    contando como sostenida.
    """
    valido = sonoro & np.isfinite(f0)
    n_validas = int(valido.sum())
    if n_validas < 2:
        return 0.0

    semitonos = np.where(valido, 12 * np.log2(np.maximum(f0, 1e-6) / MINIMO_HZ), np.nan)
    ancho = max(2, int(SOSTENIDO_MS / 1000 * SR / SALTO))
    if len(semitonos) < ancho:
        return 0.0

    marcos = enmarcar_nan(semitonos, ancho)
    # Las ventanas que caen en un tramo mudo son todo NaN, y eso a numpy
    # le parece digno de aviso. Aquí es lo normal: se filtran después.
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        recorrido = np.nanmax(marcos, axis=1) - np.nanmin(marcos, axis=1)
        completas = np.isfinite(marcos).all(axis=1)
    quieta = completas & (recorrido <= TOLERANCIA_ST)

    # Cada ventana quieta marca como sostenidas todas las tramas que
    # cubre, no sólo la primera.
    sostenida = np.zeros(len(semitonos), dtype=bool)
    for inicio in np.flatnonzero(quieta):
        sostenida[inicio:inicio + ancho] = True

    return 100.0 * int((sostenida & valido).sum()) / n_validas


def _dictaminar(t: Tesitura) -> None:
    ancho = t.rango_st >= RANGO_CANTO_ST
    sostiene = t.sostenido_pct >= SOSTENIDO_CANTO_PCT

    if ancho and sostiene:
        t.veredicto = CANTA
        t.motivos.append(
            f"Recorre {t.rango_st:.0f} semitonos ({t.grave_nota}–{t.agudo_nota}) y el "
            f"{t.sostenido_pct:.0f} % del tiempo mantiene la nota: hay canto."
        )
        return

    t.veredicto = HABLA
    if not ancho and not sostiene:
        t.motivos.append(
            f"El tono se mueve sólo {t.rango_st:.0f} semitonos y casi nunca se queda "
            f"quieto ({t.sostenido_pct:.0f} % sostenido). Es voz hablada."
        )
    elif ancho:
        t.motivos.append(
            f"Tiene rango ({t.rango_st:.0f} semitonos) pero el tono no llega a "
            f"asentarse en ninguna nota ({t.sostenido_pct:.0f} % sostenido). "
            "Parece habla expresiva, no canto."
        )
    else:
        t.motivos.append(
            f"Mantiene el tono el {t.sostenido_pct:.0f} % del tiempo, pero dentro de "
            f"una franja de sólo {t.rango_st:.0f} semitonos. Falta tesitura."
        )
    t.motivos.append(
        "La voz saldrá bien en la zona que sí cubre el material, pero en las notas "
        "agudas el resultado será pobre: el modelo no ha visto ninguna y se las "
        "inventará."
    )


def aviso_para_interfaz(t: Tesitura) -> str | None:
    """La frase que se le enseña a quien va a entrenar, o nada si canta."""
    if t.veredicto == CANTA:
        return None
    if t.veredicto == INSUFICIENTE:
        return ("No se ha podido medir la tesitura de este material; "
                "comprueba que se oye la voz.")
    return ("Este material es de voz hablada. Se puede entrenar igual, pero en "
            "las notas agudas el resultado será pobre.")
