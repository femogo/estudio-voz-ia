"""Verificación del audio que produce el módulo de canto.

Que la página se pinte no dice nada de si lo que sale suena. Esto pasa
una canción de verdad por el flujo entero y mide el resultado:

- que no esté en silencio,
- que dure exactamente lo que el original,
- que la voz convertida siga alineada con el instrumental,
- y que ningún valor de los parámetros rompa la síntesis.

Se barren varios valores de transposición y de fuerza de conversión, no
sólo los de por defecto: un parámetro puede estar bien en el centro del
recorrido y reventar en los extremos.

    .venv/bin/python pruebas/ver_audio.py --voz <id> --cancion <ruta>
"""

from __future__ import annotations

import argparse
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from server import config, separacion  # noqa: E402
from server.audio import inspeccionar  # noqa: E402
from modules.canto import engine, rvc  # noqa: E402


class Vigilante:
    """Pico de VRAM de toda la tarjeta mientras dura la medición."""

    def __init__(self) -> None:
        self.pico = 0
        self._parar = threading.Event()
        self._hilo: threading.Thread | None = None

    def __enter__(self) -> Vigilante:
        import torch

        def bucle() -> None:
            while not self._parar.wait(0.15):
                libre, total = torch.cuda.mem_get_info()
                self.pico = max(self.pico, (total - libre) // 2**20)

        self._hilo = threading.Thread(target=bucle, daemon=True)
        self._hilo.start()
        return self

    def __exit__(self, *_) -> None:
        self._parar.set()
        if self._hilo:
            self._hilo.join(timeout=2)


def medir(ruta: Path) -> dict:
    """Lo que hace falta saber de un wav sin cargarlo entero."""
    import soundfile as sf

    with sf.SoundFile(ruta) as f:
        sr, canales, marcos = f.samplerate, f.channels, len(f)
        pico = 0.0
        suma = 0.0
        n = 0
        while True:
            trozo = f.read(1 << 20, dtype="float32", always_2d=True)
            if not len(trozo):
                break
            pico = max(pico, float(np.abs(trozo).max()))
            suma += float((trozo**2).sum())
            n += trozo.size
    rms = float(np.sqrt(suma / max(n, 1)))
    return {
        "duracion": marcos / sr, "sr": sr, "canales": canales,
        "pico": pico, "rms": rms,
        "dbfs": 20 * np.log10(max(rms, 1e-12)),
    }


def alineacion(a: Path, b: Path, segundos: float = 30.0) -> float:
    """Desfase en milisegundos entre dos pistas, por correlación cruzada.

    Se mira la envolvente de energía y no la onda: la voz convertida y el
    stem del que salió no se parecen muestra a muestra —el timbre es
    otro—, pero sus ataques y sus silencios caen en el mismo sitio.

    Ojo con qué se compara: esto sólo mide algo si las dos pistas llevan
    **el mismo contenido**. Correlacionar la voz contra el instrumental no
    dice nada, porque son fuentes distintas y sus envolventes no tienen
    por qué coincidir. Comprobado: el stem vocal y el instrumental salen
    de la misma pasada de separación y están alineados muestra a muestra
    por construcción, y aun así esta medida da -250 ms entre ellos.
    """
    import soundfile as sf

    def envolvente(ruta: Path) -> tuple[np.ndarray, int]:
        with sf.SoundFile(ruta) as f:
            sr = f.samplerate
            x = f.read(int(segundos * sr), dtype="float32", always_2d=True).mean(axis=1)
        salto = sr // 100  # 10 ms
        n = len(x) // salto
        env = np.abs(x[: n * salto]).reshape(n, salto).max(axis=1)
        env -= env.mean()
        return env, 100  # tramas por segundo

    ea, _ = envolvente(a)
    eb, _ = envolvente(b)
    n = min(len(ea), len(eb))
    if n < 50:
        return 0.0
    correlacion = np.correlate(ea[:n], eb[:n], mode="full")
    desplazamiento = int(np.argmax(correlacion)) - (n - 1)
    return desplazamiento * 10.0  # ms


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voz", required=True, help="id de la voz entrenada")
    ap.add_argument("--cancion", required=True, type=Path)
    ap.add_argument("--seca", type=Path, help="voz seca para el flujo secundario")
    ap.add_argument("--salida", type=Path,
                    default=Path("/tmp/claude-0/-opt-musica/cb07992d-dbf4-4769-8f6c-89c4aa333f59/scratchpad/verif"))
    args = ap.parse_args()

    separacion.registrar()
    rvc.registrar_plaza()

    carpeta_voz = config.VOCES / args.voz
    modelos = list(carpeta_voz.glob("*.pth"))
    if not modelos:
        print(f"No hay modelo en {carpeta_voz}")
        return 1
    modelo = modelos[0]
    indices = list(carpeta_voz.glob("*.index"))
    indice = indices[0] if indices else None

    args.salida.mkdir(parents=True, exist_ok=True)
    fallos: list[str] = []
    original = medir_entrada(args.cancion)
    print(f"\ncanción de entrada: {original['duracion']:.2f} s · {original['sr']} Hz "
          f"· {original['canales']} canal(es)")

    # ── flujo principal, con los valores por defecto ──────────────────
    print("\n── flujo principal (valores por defecto)")
    destino = args.salida / "principal"
    shutil.rmtree(destino, ignore_errors=True)
    t0 = time.time()
    with Vigilante() as v:
        resultado = engine.cancion_completa(
            args.cancion, destino, modelo, indice, rvc.Parametros().normalizar(),
            balance=0.5,
            avance=lambda f, m: print(f"   {f*100:5.1f}% {m}", end="\r"),
        )
    print(" " * 70, end="\r")
    tardado = time.time() - t0
    print(f"   completado en {tardado:.0f} s · pico VRAM {v.pico} MB")

    cancion = medir(resultado.cancion)
    voz = medir(resultado.voz)
    print(f"   canción  {cancion['duracion']:8.3f} s  {cancion['dbfs']:7.1f} dBFS  pico {cancion['pico']:.3f}")
    print(f"   voz      {voz['duracion']:8.3f} s  {voz['dbfs']:7.1f} dBFS  pico {voz['pico']:.3f}")

    comprobar(fallos, cancion["dbfs"] > -60, f"la canción no está en silencio ({cancion['dbfs']:.1f} dBFS)")
    comprobar(fallos, voz["dbfs"] > -60, f"la voz convertida no está en silencio ({voz['dbfs']:.1f} dBFS)")
    comprobar(fallos, cancion["pico"] <= 1.0, f"la mezcla no satura (pico {cancion['pico']:.3f})")

    desvio = abs(cancion["duracion"] - original["duracion"])
    comprobar(fallos, desvio < 0.10,
              f"la canción dura lo mismo que el original (desvío {desvio*1000:.0f} ms)")

    desvio_voz = abs(voz["duracion"] - original["duracion"])
    comprobar(fallos, desvio_voz < 0.10,
              f"la voz dura lo mismo que el original (desvío {desvio_voz*1000:.0f} ms)")

    instrumental = destino / "pistas" / "instrumental.wav"
    stem_vocal = destino / "pistas" / "vocals.wav"

    # Control: el instrumental sale de la canción, así que tiene que dar
    # cero. Si no lo diera, la medida no valdría para nada más.
    if instrumental.is_file():
        control = alineacion(instrumental, args.cancion)
        comprobar(fallos, abs(control) <= 10,
                  f"control: el instrumental cuadra con el original ({control:+.0f} ms)")

    # Lo que de verdad hay que comprobar: que convertir no ha movido la
    # voz de sitio respecto al stem del que salió, que es el que está
    # pegado al instrumental.
    if stem_vocal.is_file():
        desfase = alineacion(resultado.voz, stem_vocal)
        comprobar(fallos, abs(desfase) <= 30,
                  f"la voz convertida no se ha movido de sitio ({desfase:+.0f} ms)")

    # Y que la mezcla que se entrega sigue cuadrando con la canción.
    mezcla_vs_original = alineacion(resultado.cancion, args.cancion)
    comprobar(fallos, abs(mezcla_vs_original) <= 10,
              f"la mezcla final va alineada con el original ({mezcla_vs_original:+.0f} ms)")

    comprobar(fallos, {"vocals", "instrumental", "drums", "bass", "other"} <= set(resultado.stems),
              f"devuelve todas las pistas ({sorted(resultado.stems)})")

    comprobar(fallos, v.pico < 7800,
              f"cabe en la tarjeta de 8 GB (pico {v.pico} MB de 7797 MB)")

    # ── barrido de parámetros ─────────────────────────────────────────
    # Un trozo corto: lo que se comprueba es que ningún valor rompe la
    # síntesis, y para eso no hace falta la canción entera.
    trozo = args.salida / "trozo.wav"
    recortar(destino / "pistas" / "vocals.wav", trozo, 20.0)

    print("\n── barrido de transposición (semitonos)")
    for semitonos in (-12, -7, -3, 0, 3, 7, 12, 24, -24):
        probar_parametro(fallos, args, modelo, indice, trozo,
                         rvc.Parametros(transposicion=semitonos).normalizar(),
                         f"transposición {semitonos:+d}")

    print("\n── barrido de fuerza de conversión")
    for fuerza in (0.0, 0.25, 0.5, 0.7, 0.9, 1.0):
        probar_parametro(fallos, args, modelo, indice, trozo,
                         rvc.Parametros(fuerza=fuerza).normalizar(),
                         f"fuerza {fuerza:.2f}")

    print("\n── barrido de protección de consonantes")
    for proteccion in (0.0, 0.15, 0.33, 0.5):
        probar_parametro(fallos, args, modelo, indice, trozo,
                         rvc.Parametros(proteccion=proteccion).normalizar(),
                         f"protección {proteccion:.2f}")

    print("\n── algoritmos de extracción de tono")
    for algoritmo in rvc.ALGORITMOS_TONO:
        probar_parametro(fallos, args, modelo, indice, trozo,
                         rvc.Parametros(algoritmo=algoritmo).normalizar(),
                         f"algoritmo {algoritmo}")

    # ── balance de la mezcla ──────────────────────────────────────────
    print("\n── balance voz / instrumental")
    if instrumental.is_file():
        for balance in (0.0, 0.25, 0.5, 0.75, 1.0):
            salida = args.salida / f"balance_{balance:.2f}.wav"
            engine.mezclar(resultado.voz, instrumental, salida, balance)
            m = medir(salida)
            ok = m["dbfs"] > -60 and m["pico"] <= 1.0
            comprobar(fallos, ok,
                      f"balance {balance:.2f}: {m['dbfs']:6.1f} dBFS, pico {m['pico']:.3f}")

    # ── flujo secundario ──────────────────────────────────────────────
    if args.seca and args.seca.is_file():
        print("\n── flujo secundario (voz seca, sin separación)")
        destino2 = args.salida / "secundario"
        shutil.rmtree(destino2, ignore_errors=True)
        entrada = medir_entrada(args.seca)
        with Vigilante() as v2:
            r2 = engine.voz_sola(args.seca, destino2, modelo, indice,
                                 rvc.Parametros().normalizar())
        m2 = medir(r2.cancion)
        print(f"   {m2['duracion']:.3f} s · {m2['dbfs']:.1f} dBFS · pico VRAM {v2.pico} MB")
        comprobar(fallos, m2["dbfs"] > -60,
                  f"la voz seca convertida no está en silencio ({m2['dbfs']:.1f} dBFS)")
        comprobar(fallos, abs(m2["duracion"] - entrada["duracion"]) < 0.10,
                  f"la voz seca mantiene la duración "
                  f"({abs(m2['duracion']-entrada['duracion'])*1000:.0f} ms de desvío)")

    print(f"\n{'todo en orden' if not fallos else str(len(fallos)) + ' fallo(s)'}")
    for f in fallos:
        print(f"  ✗ {f}")
    return 1 if fallos else 0


def medir_entrada(ruta: Path) -> dict:
    ficha = inspeccionar(ruta)
    return {"duracion": ficha.duracion_s, "sr": ficha.sample_rate,
            "canales": ficha.canales}


def recortar(origen: Path, destino: Path, segundos: float) -> None:
    import subprocess

    subprocess.run(["ffmpeg", "-v", "error", "-y", "-t", str(segundos),
                    "-i", str(origen), "-ac", "1", str(destino)], check=True)


def probar_parametro(fallos: list, args, modelo, indice, entrada: Path,
                     parametros: rvc.Parametros, etiqueta: str) -> None:
    salida = args.salida / f"barrido_{etiqueta.replace(' ', '_').replace('+','mas')}.wav"
    temporal = args.salida / "_tmp"
    try:
        engine.convertir_voz(entrada, salida, modelo, indice, parametros,
                             temporal=temporal)
        m = medir(salida)
        entrada_m = medir(entrada)
        ok = (m["dbfs"] > -60 and m["pico"] <= 1.0
              and abs(m["duracion"] - entrada_m["duracion"]) < 0.10)
        detalle = f"{m['dbfs']:6.1f} dBFS · pico {m['pico']:.3f} · {m['duracion']:.2f} s"
        comprobar(fallos, ok, f"{etiqueta}: {detalle}")
    except Exception as exc:
        comprobar(fallos, False, f"{etiqueta}: ha fallado con {type(exc).__name__}: {exc}")
    finally:
        shutil.rmtree(temporal, ignore_errors=True)


def comprobar(fallos: list, condicion: bool, texto: str) -> None:
    print(f"  {'✓' if condicion else '✗'} {texto}")
    if not condicion:
        fallos.append(texto)


if __name__ == "__main__":
    sys.exit(main())
