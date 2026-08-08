"""El motor de voz, detrás de una interfaz propia.

El resto del módulo sólo conoce `MotorVoz.sintetizar(...)`. Cambiar de
motor es escribir otra subclase y registrarla; nada más se entera.

Motor actual: Chatterbox Multilingual v3 de Resemble AI (MIT, código y
pesos). Se descartaron F5-TTS (checkpoints CC-BY-NC por el dataset Emilia)
y Fish Speech (Fish Audio Research License, sólo investigación).

Sobre la precisión: T3, el transformador que se come la memoria, corre en
fp16. El vocoder de S3Gen no puede: fabrica internamente sus ondas seno en
fp32 y revienta con 'expected mat1 and mat2 to have the same dtype'. Se
queda en fp32, que ocupa ~1 GB. Total en VRAM: unos 2,4 GB.
"""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

log = logging.getLogger("musica.voz.motor")

# Cuánto del audio de referencia mira realmente el modelo.
SEGUNDOS_REFERENCIA_UTILES = 10


@dataclass
class Parametros:
    """Lo que el usuario puede tocar."""

    velocidad: float = 1.0        # 0.7 lento — 1.4 rápido
    semilla: int | None = None    # None = distinta cada vez
    expresividad: float = 0.5     # 'exaggeration' de Chatterbox
    guia: float = 0.5             # 'cfg_weight': ritmo y fidelidad al texto
    temperatura: float = 0.8
    idioma: str = "es"

    def normalizar(self) -> Parametros:
        return Parametros(
            velocidad=_acotar(self.velocidad, 0.6, 1.6),
            semilla=None if self.semilla is None else int(self.semilla) % (2**31),
            expresividad=_acotar(self.expresividad, 0.25, 1.0),
            guia=_acotar(self.guia, 0.0, 1.0),
            temperatura=_acotar(self.temperatura, 0.05, 1.5),
            idioma=self.idioma,
        )


@dataclass
class Fragmento:
    """Un trozo de texto que se sintetiza de una vez."""

    texto: str
    pausa_ms: int = 0  # silencio que va detrás


class MotorVoz(ABC):
    """Interfaz que cualquier motor debe cumplir."""

    nombre: str = "abstracto"
    sample_rate: int = 24000

    @abstractmethod
    def sintetizar(
        self,
        texto: str,
        ruta_referencia: str | Path,
        parametros: Parametros | None = None,
        destino: str | Path | None = None,
        avance: Callable[[int, int, str], None] | None = None,
    ) -> Path:
        """Sintetiza `texto` con la voz de `ruta_referencia` y devuelve el wav."""


class MotorChatterbox(MotorVoz):
    nombre = "chatterbox-mtl-v3"

    def __init__(self, modelo: Any) -> None:
        self._m = modelo
        self.sample_rate = modelo.sr

    # ── carga ─────────────────────────────────────────────────────────

    @staticmethod
    def cargar() -> MotorChatterbox:
        import torch
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        modelo = ChatterboxMultilingualTTS.from_pretrained(device="cuda", t3_model="v3")
        modelo.t3.half()  # el vocoder se queda en fp32 a propósito, ver cabecera
        torch.cuda.empty_cache()
        log.info("Chatterbox v3 listo: T3 en fp16, S3Gen en fp32, sr=%d", modelo.sr)
        return MotorChatterbox(modelo)

    # ── síntesis ──────────────────────────────────────────────────────

    def sintetizar(
        self,
        texto: str,
        ruta_referencia: str | Path,
        parametros: Parametros | None = None,
        destino: str | Path | None = None,
        avance: Callable[[int, int, str], None] | None = None,
    ) -> Path:
        import soundfile as sf
        import torch

        from server.models import vigilar_memoria

        p = (parametros or Parametros()).normalizar()
        fragmentos = trocear(texto)
        if not fragmentos:
            raise ValueError("No hay texto que sintetizar.")

        # La voz de referencia se prepara una sola vez para todo el texto.
        with vigilar_memoria("preparar la voz de referencia"):
            self._m.prepare_conditionals(str(ruta_referencia), exaggeration=p.expresividad)
            expresividad = self._condicionales_a_fp16()

        trozos: list[np.ndarray] = []
        total = len(fragmentos)
        for i, frag in enumerate(fragmentos):
            if avance:
                avance(i, total, frag.texto)

            if p.semilla is not None:
                # Semilla por fragmento: reproducible sin que todos suenen igual.
                torch.manual_seed(p.semilla + i)

            with vigilar_memoria(f"sintetizar el fragmento {i + 1} de {total}"):
                onda = self._m.generate(
                    frag.texto,
                    language_id=p.idioma,
                    audio_prompt_path=None,   # ya están preparadas las condicionales
                    exaggeration=expresividad,
                    cfg_weight=p.guia,
                    temperature=p.temperatura,
                )

            audio = onda.squeeze(0).float().cpu().numpy()
            audio = _recortar_bordes(audio, self.sample_rate)
            trozos.append(audio)
            if frag.pausa_ms:
                trozos.append(np.zeros(int(self.sample_rate * frag.pausa_ms / 1000), np.float32))

        if avance:
            avance(total, total, "")

        audio = np.concatenate(trozos) if trozos else np.zeros(0, np.float32)
        if p.velocidad != 1.0:
            audio = _cambiar_velocidad(audio, p.velocidad)
        audio = _limitar(audio)

        destino = Path(destino) if destino else Path("salida.wav")
        destino.parent.mkdir(parents=True, exist_ok=True)
        sf.write(destino, audio, self.sample_rate, subtype="PCM_16")
        return destino

    def _condicionales_a_fp16(self) -> float:
        """T3 corre en fp16, así que sus condicionales también deben estarlo.

        Las de S3Gen se quedan en fp32, igual que su vocoder.

        Devuelve la expresividad tal y como ha quedado guardada. Importa:
        fp16 no representa exactamente 0,35 ni 0,65 ni 0,70 —justo los pasos
        del deslizador—, y `generate()` compara el valor que se le pasa con
        el guardado. Si no coinciden reconstruye `emotion_adv` en fp32 y T3
        muere con 'expected mat1 and mat2 to have the same dtype'. Pasándole
        el valor ya redondeado, la comparación cuadra y no reconstruye nada.
        """
        import torch

        t3 = self._m.conds.t3
        for atributo in ("speaker_emb", "clap_emb", "cond_prompt_speech_emb", "emotion_adv"):
            valor = getattr(t3, atributo, None)
            if torch.is_tensor(valor) and valor.is_floating_point():
                setattr(t3, atributo, valor.to(torch.float16))

        return float(t3.emotion_adv[0, 0, 0].item())


# ── troceado de textos largos ─────────────────────────────────────────

# Un fragmento de más de ~280 caracteres empieza a chocar con el techo de
# 1000 tokens de voz del modelo, y la prosodia se degrada al final.
MAX_FRAGMENTO = 280

PAUSA_PARRAFO = 550
PAUSA_FRASE = 320
PAUSA_COMA = 150

_FRASES = re.compile(r"[^.!?…\n]+[.!?…]*\s*", re.UNICODE)
_COMAS = re.compile(r"[^,;:]+[,;:]?\s*", re.UNICODE)


def trocear(texto: str, maximo: int = MAX_FRAGMENTO) -> list[Fragmento]:
    """Parte el texto por frases y asigna a cada trozo la pausa que le toca."""
    fragmentos: list[Fragmento] = []

    parrafos = [p.strip() for p in re.split(r"\n\s*\n+", texto.strip()) if p.strip()]
    for n_parrafo, parrafo in enumerate(parrafos):
        frases = [f.strip() for f in _FRASES.findall(parrafo) if f.strip()]
        if not frases:
            continue

        for n_frase, frase in enumerate(frases):
            piezas = _partir_larga(frase, maximo)
            for n_pieza, pieza in enumerate(piezas):
                ultima_pieza = n_pieza == len(piezas) - 1
                ultima_frase = n_frase == len(frases) - 1

                if not ultima_pieza:
                    pausa = PAUSA_COMA
                elif not ultima_frase:
                    pausa = PAUSA_FRASE
                elif n_parrafo < len(parrafos) - 1:
                    pausa = PAUSA_PARRAFO
                else:
                    pausa = 0
                fragmentos.append(Fragmento(pieza, pausa))

    return fragmentos


def _partir_larga(frase: str, maximo: int) -> list[str]:
    """Una frase que no cabe se parte por comas; si aun así no cabe, por palabras."""
    if len(frase) <= maximo:
        return [frase]

    piezas: list[str] = []
    actual = ""
    for trozo in _COMAS.findall(frase):
        if len(actual) + len(trozo) <= maximo:
            actual += trozo
        else:
            if actual.strip():
                piezas.append(actual.strip())
            actual = trozo if len(trozo) <= maximo else ""
            if len(trozo) > maximo:
                piezas.extend(_partir_por_palabras(trozo, maximo))
    if actual.strip():
        piezas.append(actual.strip())
    return piezas or [frase[:maximo]]


def _partir_por_palabras(trozo: str, maximo: int) -> list[str]:
    piezas, actual = [], ""
    for palabra in trozo.split():
        if len(actual) + len(palabra) + 1 > maximo and actual:
            piezas.append(actual.strip())
            actual = ""
        actual += palabra + " "
    if actual.strip():
        piezas.append(actual.strip())
    return piezas


# ── retoques de audio ─────────────────────────────────────────────────


def _recortar_bordes(audio: np.ndarray, sr: int, umbral_db: float = 40.0) -> np.ndarray:
    """Quita el silencio de los extremos para que mande la pausa que decidimos."""
    import librosa

    if audio.size == 0:
        return audio
    recortado, _ = librosa.effects.trim(audio, top_db=umbral_db)
    return recortado if recortado.size else audio


def _cambiar_velocidad(audio: np.ndarray, factor: float) -> np.ndarray:
    """Chatterbox no tiene control de velocidad: se estira el tiempo después."""
    import librosa

    if audio.size == 0 or abs(factor - 1.0) < 0.01:
        return audio
    return librosa.effects.time_stretch(audio, rate=factor).astype(np.float32)


def _limitar(audio: np.ndarray, techo: float = 0.97) -> np.ndarray:
    """El modelo devuelve picos por encima de 1.0; sin esto, el wav satura."""
    if audio.size == 0:
        return audio
    pico = float(np.abs(audio).max())
    if pico > techo:
        audio = audio * (techo / pico)
    return audio.astype(np.float32)


def _acotar(valor: float, minimo: float, maximo: float) -> float:
    return float(max(minimo, min(maximo, float(valor))))
