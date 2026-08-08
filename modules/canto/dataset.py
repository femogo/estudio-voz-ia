"""Preparar el material antes de entrenar.

Applio se encarga del troceado y del filtrado de silencios, que son parte
de su preprocesado. Lo que hace falta antes es dejarle el material en
condiciones de que lo lea:

1. **Formato.** Applio sólo mira ficheros `.wav`, `.mp3`, `.flac` y
   `.ogg`; un `.m4a` lo ignora sin decir nada y el entrenamiento sale
   vacío. Se convierte a wav conservando la frecuencia de origen, porque
   remuestrear aquí sería tirar banda alta que el modelo sí aprovecha.
2. **Separación, si hace falta.** Si la grabación trae música de fondo,
   el modelo aprendería la música junto con la voz. Se le pasa el
   separador y se queda con la pista vocal. Es opcional: una grabación
   hecha a micro seco no lo necesita y pasarla igualmente sólo puede
   quitarle cuerpo.
3. **Limpieza, si se pide.** Ver más abajo.

## Sobre la cadena de limpieza

El encargo daba por hecho que ya existía una cadena de limpieza de audio
(de-reverb y resemble-enhance) construida en el módulo de voz, lista para
enchufar aquí como paso opcional. No existe: lo que hay en
`modules/voz/analysis.py` es un análisis que mide la reverberación y
emite un veredicto, pero no toca el audio. No hay ningún de-reverb ni
resemble-enhance en el proyecto.

Y montarlo hoy tal cual no sale gratis: `resemble-enhance` está en la
versión 0.0.1 de diciembre de 2023 y fija `torch==2.1.1`, `torchaudio==
2.1.1` y `numpy==1.26.2`. Instalarlo en el entorno principal bajaría
torch de 2.6 a 2.1 y rompería el módulo de voz. Es exactamente el caso
del que avisaba el encargo, sólo que aplicado a esta dependencia y no al
fork de RVC.

Como además el interruptor tenía que venir apagado por defecto —la
grabación de partida dio veredicto «sala seca»—, aquí queda el paso
declarado y enganchado, con lo que se puede hacer sin romper nada: una
reducción de ruido espectral. El de-reverb y el realzado neuronal
necesitan su propio entorno aislado, como el de Applio, y están
pendientes.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from server import separacion
from server.audio import AudioIlegible, inspeccionar

log = logging.getLogger("musica.canto.dataset")

# Formatos que Applio mira en la carpeta del dataset. Cualquier otra cosa
# la salta en silencio.
ACEPTADOS = {".wav", ".mp3", ".flac", ".ogg"}


@dataclass
class Material:
    """Lo que se le va a dar de comer al entrenamiento."""

    carpeta: Path
    ficheros: list[Path]
    segundos: float
    separado: bool = False
    limpiado: bool = False

    @property
    def minutos(self) -> float:
        return self.segundos / 60.0


def preparar(
    fuentes: list[Path],
    destino: Path,
    separar_musica: bool = False,
    limpiar: bool = False,
    avance: Callable[[float, str], None] | None = None,
    comprobar: Callable[[], None] | None = None,
) -> Material:
    """Deja en `destino` el material listo para que Applio lo trocee."""
    if not fuentes:
        raise ValueError("No hay material con el que entrenar.")

    if destino.exists():
        shutil.rmtree(destino, ignore_errors=True)
    destino.mkdir(parents=True, exist_ok=True)

    salidas: list[Path] = []
    segundos = 0.0
    total = len(fuentes)

    for i, fuente in enumerate(fuentes):
        if comprobar:
            comprobar()
        base = i / max(total, 1)
        paso = 1.0 / max(total, 1)

        if not fuente.is_file():
            log.warning("El material %s ya no está en disco; se salta", fuente)
            continue

        try:
            ficha = inspeccionar(fuente)
        except AudioIlegible as exc:
            log.warning("Se salta %s: %s", fuente.name, exc)
            continue

        actual = fuente
        temporales: list[Path] = []

        if separar_musica:
            if avance:
                avance(base, f"Quitando la música del material ({i + 1} de {total})")
            pistas = separacion.separar(
                actual, destino / f"_sep{i}", instrumental=False,
                avance=lambda f, m: avance(base + paso * 0.7 * f, m) if avance else None,
                comprobar=comprobar,
            )
            actual = pistas.voz
            temporales.append(pistas.carpeta)

        if avance:
            avance(base + paso * 0.8, f"Convirtiendo el material ({i + 1} de {total})")
        final = destino / f"{i:02d}_{_nombre_limpio(fuente.stem)}.wav"
        _a_wav(actual, final, ficha.sample_rate)

        if limpiar:
            if avance:
                avance(base + paso * 0.9, f"Limpiando el material ({i + 1} de {total})")
            _reducir_ruido(final)

        salidas.append(final)
        segundos += ficha.duracion_s
        for resto in temporales:
            shutil.rmtree(resto, ignore_errors=True)

    if not salidas:
        raise ValueError(
            "Ninguno de los audios del perfil se ha podido usar como material "
            "de entrenamiento."
        )

    if avance:
        avance(1.0, "Material listo")
    log.info("Dataset preparado en %s: %d fichero(s), %.1f min",
             destino, len(salidas), segundos / 60)
    return Material(carpeta=destino, ficheros=salidas, segundos=segundos,
                    separado=separar_musica, limpiado=limpiar)


def _nombre_limpio(nombre: str) -> str:
    limpio = "".join(c if c.isalnum() or c in "-_" else "_" for c in nombre)
    return limpio[:40] or "audio"


def _a_wav(origen: Path, destino: Path, sample_rate: int) -> None:
    """Convierte a wav de 16 bits conservando la frecuencia de origen.

    Nada de remuestrear: el material se guarda tal y como se grabó y es
    el preprocesado de Applio quien lo baja a la frecuencia del modelo.
    Hacerlo dos veces sólo añade filtrado.
    """
    orden = [
        "ffmpeg", "-v", "error", "-y", "-i", str(origen),
        "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(destino),
    ]
    resultado = subprocess.run(orden, capture_output=True, text=True, timeout=1800)
    if resultado.returncode != 0 or not destino.is_file():
        ultima = (resultado.stderr or "").strip().splitlines()
        raise AudioIlegible(
            f"No se ha podido convertir «{origen.name}»: "
            f"{ultima[-1] if ultima else 'error desconocido'}"
        )


def _reducir_ruido(ruta: Path) -> None:
    """Reducción de ruido espectral, en el sitio.

    Es lo que se puede hacer sin traer dependencias que rompan el
    entorno. No es de-reverb: si la sala suena viva, esto no la seca.
    """
    import numpy as np
    import soundfile as sf

    x, sr = sf.read(ruta, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if len(x) < sr:
        return

    n = 1024
    salto = n // 4
    ventana = np.hanning(n).astype(np.float32)
    espectro = np.fft.rfft(_marcos(x, n, salto) * ventana, axis=1)
    magnitud = np.abs(espectro)

    # El suelo de ruido es el percentil bajo de cada banda: lo que suena
    # incluso cuando no hay voz.
    suelo = np.percentile(magnitud, 15, axis=0)
    ganancia = np.clip(1.0 - 1.5 * suelo / np.maximum(magnitud, 1e-9), 0.1, 1.0)

    marcos = np.fft.irfft(espectro * ganancia, n=n, axis=1) * ventana
    salida = np.zeros(len(x) + n, dtype=np.float32)
    pesos = np.zeros(len(x) + n, dtype=np.float32)
    for i, marco in enumerate(marcos):
        j = i * salto
        salida[j:j + n] += marco
        pesos[j:j + n] += ventana**2
    salida = salida[:len(x)] / np.maximum(pesos[:len(x)], 1e-6)

    pico = float(np.abs(salida).max())
    if pico > 0.99:
        salida *= 0.99 / pico
    sf.write(ruta, salida.astype(np.float32), sr, subtype="PCM_16")


def _marcos(x, n: int, salto: int):
    import numpy as np

    total = 1 + max(len(x) - n, 0) // salto
    paso = x.strides[0]
    return np.lib.stride_tricks.as_strided(x, (total, n), (salto * paso, paso))
