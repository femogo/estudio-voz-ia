"""Que nunca haya dos modelos en la tarjeta a la vez.

La promesa del gestor de modelos es que cargar uno descarga el anterior
**en el acto**, no cuando salte el temporizador de inactividad. Con 8 GB
la diferencia no es cosmética: Chatterbox ocupa ~2,4 GB, htdemucs_ft
~1,4 GB y RVC otro tanto, y los tres a la vez no caben.

Esto lo comprueba midiendo la VRAM de verdad en cada cambio, con el
vigilante de inactividad desactivado para que no pueda ser él quien
libere la memoria y dé un falso aprobado.

    .venv/bin/python pruebas/ver_memoria.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from server import separacion  # noqa: E402
from server.models import gestor, vram  # noqa: E402
from modules.canto import rvc  # noqa: E402


def usada() -> int:
    v = vram()
    return v["usada_mb"] if v else 0


def main() -> int:
    fallos: list[str] = []

    def comprobar(condicion: bool, texto: str) -> None:
        print(f"  {'✓' if condicion else '✗'} {texto}")
        if not condicion:
            fallos.append(texto)

    # El vigilante, fuera: lo que se quiere comprobar es que descarga el
    # cambio de modelo, no que a los diez minutos alguien pasa a recoger.
    gestor.minutos = 0
    separacion.registrar()
    rvc.registrar_plaza()

    from modules.voz.api import MODELO as MODELO_VOZ, _cargar_motor
    gestor.registrar(MODELO_VOZ, _cargar_motor)

    base = usada()
    print(f"\nVRAM de partida: {base} MB")

    # ── 1. Chatterbox ─────────────────────────────────────────────────
    print("\n── cargar el modelo de voz")
    with gestor.usar(MODELO_VOZ):
        con_voz = usada()
    print(f"   VRAM con Chatterbox: {con_voz} MB (+{con_voz - base})")
    comprobar(con_voz > base + 500, "Chatterbox ocupa VRAM de verdad")
    comprobar(gestor.estado()["cargado"] == MODELO_VOZ, "el gestor dice que es el cargado")

    # ── 2. Separador: tiene que echar a Chatterbox ────────────────────
    print("\n── cargar el separador (debería descargar Chatterbox)")
    with gestor.usar(separacion.MODELO):
        con_separador = usada()
    print(f"   VRAM con htdemucs_ft: {con_separador} MB")
    comprobar(gestor.estado()["cargado"] == separacion.MODELO,
              "el separador es ahora el cargado")
    # Si Chatterbox siguiera dentro, la suma de los dos se notaría.
    comprobar(con_separador < con_voz + 400,
              f"Chatterbox ya no está: {con_separador} MB, no {con_voz} + lo del separador")

    # ── 3. RVC: corre fuera, pero también pide plaza ──────────────────
    print("\n── reservar la GPU para RVC (debería descargar el separador)")
    antes = usada()
    with rvc.en_la_gpu("prueba"):
        durante = usada()
        print(f"   VRAM antes {antes} MB → dentro {durante} MB")
        comprobar(durante < antes - 500 or durante < base + 400,
                  f"el separador se ha ido de la VRAM al entrar RVC ({durante} MB)")
    comprobar(gestor.estado()["cargado"] is None,
              "al salir, RVC suelta la plaza en el acto")

    # ── 4. Y al revés, que el ciclo se cierre ─────────────────────────
    print("\n── volver al modelo de voz")
    with gestor.usar(MODELO_VOZ):
        vuelta = usada()
    print(f"   VRAM: {vuelta} MB")
    comprobar(abs(vuelta - con_voz) < 600,
              f"cargar de nuevo Chatterbox da lo mismo que la primera vez "
              f"({vuelta} vs {con_voz} MB)")

    gestor.descargar()
    time.sleep(1)
    final = usada()
    print(f"\nVRAM al final: {final} MB (partida: {base} MB)")
    comprobar(final < base + 400, "al descargar, la VRAM vuelve a donde estaba")

    print(f"\n{'todo en orden' if not fallos else str(len(fallos)) + ' fallo(s)'}")
    for f in fallos:
        print(f"  ✗ {f}")
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())
