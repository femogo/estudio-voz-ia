"""Separación de fuentes: de una canción a sus pistas.

Vive en server/ y no dentro de un módulo a propósito. El módulo de canto
es el primero que la necesita, pero no será el último: generar covers,
extraer una base para practicar o analizar sólo la voz de una mezcla son
todo el mismo primer paso. Quien la quiera pide `separar(...)` y no se
entera de qué modelo hay debajo.

Modelo: **htdemucs_ft** (Demucs v4 híbrido transformer, versión afinada).
Es la variante de más calidad de la familia; a cambio pasa cuatro modelos
por el audio en vez de uno, así que tarda unas cuatro veces más. Para un
estudio en el que la separación se hace una vez por canción y el
resultado se guarda, el intercambio compensa.

Sobre la memoria: una canción de cinco minutos en float32 estéreo a
44,1 kHz son 105 MB sólo de PCM, y encima hay que sostener el modelo en
la GPU. Aquí no se decodifica el fichero entero en ningún momento: se lee
en ventanas con solape, cada ventana se separa por su cuenta y las
salidas se cosen con crossfade según se escriben. El pico de memoria
depende del tamaño de ventana, no de lo que dure la canción.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config
from .audio import Escritor, bloques_solapados, inspeccionar
from .models import gestor, vigilar_memoria

log = logging.getLogger("musica.separacion")

MODELO = "separacion"
NOMBRE_MODELO = "htdemucs_ft"

# Lo que htdemucs espera a la entrada. No es negociable: el modelo se
# entrenó así y remuestrear a otra cosa degrada la separación.
SAMPLE_RATE = 44100
CANALES = 2

# Ventana de trabajo. Treinta segundos entran de sobra en la VRAM que
# deja libre el modelo y dan contexto de sobra al transformer.
#
# El solape es de seis segundos y de cada extremo se tiran dos, así que
# el crossfade cae en muestras que los dos bloques han visto con contexto
# por ambos lados y no en el borde, que es donde el modelo alucina.
#
# Medido sobre estos valores: en la zona de cosido los dos bloques
# coinciden con correlación 0,997 y RMS casi idéntico (0,1710 / 0,1685),
# y el mayor salto entre muestras consecutivas dentro de la costura
# (0,354) no se sale del rango normal de la señal (percentil 99,99:
# 0,322). Es decir, la unión no se oye.
#
# Comparar el resultado con una pasada de una sola vez da ~22 dB, y eso
# NO mide la costura: demucs ya trocea por dentro con su propia rejilla,
# que cae en otro sitio según lo que dure la entrada, de modo que dos
# pasadas cualesquiera se separan por igual en todo el fichero, costura
# o no. La diferencia es de la rejilla, no del cosido.
SEGUNDOS_BLOQUE = float(config.SEGUNDOS_BLOQUE_SEPARACION)
SEGUNDOS_SOLAPE = 6.0
SEGUNDOS_DESCARTE = 2.0

# Lo que htdemucs sabe distinguir.
FUENTES = ("drums", "bass", "other", "vocals")

# Nombres para la interfaz.
EN_CASTELLANO = {
    "drums": "batería",
    "bass": "bajo",
    "other": "resto",
    "vocals": "voz",
    "instrumental": "instrumental",
}


@dataclass(frozen=True)
class Pistas:
    """Dónde ha quedado cada pista y cuánto dura."""

    carpeta: Path
    ficheros: dict[str, Path]
    duracion_s: float
    sample_rate: int = SAMPLE_RATE

    @property
    def voz(self) -> Path:
        return self.ficheros["vocals"]

    @property
    def instrumental(self) -> Path:
        return self.ficheros["instrumental"]


class Separador:
    """htdemucs_ft cargado y listo. Lo gestiona el gestor de modelos."""

    nombre = NOMBRE_MODELO

    def __init__(self, modelo) -> None:
        self._m = modelo
        self.sample_rate = int(getattr(modelo, "samplerate", SAMPLE_RATE))
        self.canales = int(getattr(modelo, "audio_channels", CANALES))
        self.fuentes = tuple(modelo.sources)

    @staticmethod
    def cargar() -> Separador:
        import torch
        from demucs.pretrained import get_model

        modelo = get_model(NOMBRE_MODELO)
        modelo.to("cuda")
        modelo.eval()
        torch.cuda.empty_cache()
        n = len(getattr(modelo, "models", [1]))
        log.info("%s listo: %d modelo(s) en el saco, fuentes %s, sr=%d",
                 NOMBRE_MODELO, n, modelo.sources, modelo.samplerate)
        return Separador(modelo)

    def separar_bloque(self, audio: np.ndarray, media: float, desviacion: float) -> np.ndarray:
        """Separa un tramo ya normalizado. Devuelve (fuentes, muestras, canales)."""
        import torch
        from demucs.apply import apply_model

        # (muestras, canales) → (canales, muestras), que es como lo quiere.
        mezcla = torch.from_numpy(audio.T.copy())
        mezcla = (mezcla - media) / desviacion

        with vigilar_memoria("separar un bloque de la canción"):
            with torch.no_grad():
                salida = apply_model(
                    self._m, mezcla[None], device="cuda",
                    shifts=0, split=True, overlap=0.25, progress=False,
                )[0]

        salida = salida * desviacion + media
        # (fuentes, canales, muestras) → (fuentes, muestras, canales)
        return salida.permute(0, 2, 1).cpu().numpy().astype(np.float32)


def _estadisticas(ruta: Path, duracion_s: float) -> tuple[float, float]:
    """Media y desviación de toda la canción, leyéndola por trozos.

    Demucs normaliza la mezcla antes de separarla y deshace la
    normalización después. Si cada bloque usara la suya, un bloque
    silencioso se amplificaría y otro fuerte se atenuaría, y en las
    costuras se oiría el escalón. La estadística tiene que ser de la
    canción entera, así que se mide en una pasada aparte —barata, porque
    sólo suma— antes de tocar la GPU.
    """
    from .audio import trozos_pcm

    suma = 0.0
    suma_cuadrados = 0.0
    n = 0
    for bloque in trozos_pcm(ruta, CANALES, SAMPLE_RATE):
        mono = bloque.mean(axis=1, dtype=np.float64)
        suma += float(mono.sum())
        suma_cuadrados += float((mono**2).sum())
        n += len(mono)

    if n == 0:
        raise ValueError("La canción no contiene ninguna muestra.")

    media = suma / n
    varianza = max(suma_cuadrados / n - media**2, 1e-12)
    return media, float(np.sqrt(varianza))


def separar(
    origen: Path,
    destino: Path,
    avance: Callable[[float, str], None] | None = None,
    comprobar: Callable[[], None] | None = None,
    instrumental: bool = True,
) -> Pistas:
    """Parte una canción en sus pistas y las deja en `destino`.

    `avance(fraccion, mensaje)` se llama con el progreso 0-1.
    `comprobar()` se llama entre bloques: si lanza, se sale limpiamente y
    no queda ningún wav a medias.

    Devuelve las rutas de cada fuente y, si se pide, la del instrumental
    (todo lo que no es la voz, sumado).
    """
    ficha = inspeccionar(origen)
    duracion = ficha.duracion_s
    if duracion <= 0:
        raise ValueError("No se ha podido saber cuánto dura la canción.")

    destino.mkdir(parents=True, exist_ok=True)

    if avance:
        avance(0.0, "Midiendo la canción")
    media, desviacion = _estadisticas(origen, duracion)

    escritores: dict[str, Escritor] = {}
    completado = False
    try:
        with gestor.usar(MODELO) as separador:
            fuentes = list(separador.fuentes)
            nombres = list(fuentes) + (["instrumental"] if instrumental else [])
            for nombre in nombres:
                # PCM_24: son material intermedio del que luego se hace una
                # mezcla, y 16 bits de cuantización acumulada dos veces se
                # notan. Demucs se pasa de 1,0 en algún pico aislado (medido:
                # 0,009 % de las muestras, hasta 1,03) y ahí se recorta en vez
                # de reescalar, porque reescalar cada pista por su cuenta
                # cambiaría el equilibrio entre ellas, que es lo que de verdad
                # importa para volver a mezclarlas.
                escritores[nombre] = Escritor(
                    destino / f"{nombre}.wav", SAMPLE_RATE, CANALES, subtipo="PCM_24"
                )

            ventanas = bloques_solapados(
                origen, SAMPLE_RATE, CANALES,
                SEGUNDOS_BLOQUE, SEGUNDOS_SOLAPE, duracion_s=duracion,
                segundos_descarte=SEGUNDOS_DESCARTE,
            )
            for ventana in ventanas:
                if comprobar:
                    comprobar()
                if avance:
                    avance(ventana.indice / max(ventana.total, 1),
                           f"Separando pistas · bloque {ventana.indice + 1} de {ventana.total}")

                stems = separador.separar_bloque(ventana.audio, media, desviacion)

                # Del bloque entero sólo se queda la parte con contexto por
                # los dos lados; los bordes, donde el modelo alucina, se tiran.
                for i, fuente in enumerate(fuentes):
                    escritores[fuente].añadir(ventana.util(stems[i]),
                                              solape=ventana.solape_util)
                if instrumental:
                    sin_voz = sum(
                        stems[i] for i, f in enumerate(fuentes) if f != "vocals"
                    )
                    escritores["instrumental"].añadir(ventana.util(sin_voz),
                                                     solape=ventana.solape_util)

        duraciones = {n: e.cerrar() for n, e in escritores.items()}
        escritores.clear()
        completado = True
        if avance:
            avance(1.0, "Pistas separadas")

        ficheros = {n: destino / f"{n}.wav" for n in duraciones}
        real = max(duraciones.values()) if duraciones else 0.0
        log.info("Separadas %d pista(s) de %s: %.1f s (original %.1f s)",
                 len(ficheros), origen.name, real, duracion)
        return Pistas(carpeta=destino, ficheros=ficheros, duracion_s=real)
    finally:
        # Ni un wav a medio escribir: o están todas las pistas o no hay ninguna.
        for e in escritores.values():
            try:
                e.cerrar()
            except Exception:
                pass
        if not completado:
            shutil.rmtree(destino, ignore_errors=True)


def registrar() -> None:
    """Engancha el separador al gestor de modelos.

    Lo llama el servidor al arrancar, no un módulo: el separador es
    infraestructura y varios módulos lo van a compartir.
    """
    gestor.registrar(MODELO, Separador.cargar)
