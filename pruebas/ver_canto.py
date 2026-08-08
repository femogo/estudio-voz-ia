"""Verificación del módulo de canto con un navegador de verdad.

No usa `networkidle`: la página mantiene abierta la conexión SSE de
progreso y esa espera no termina nunca. Se espera a lo que de verdad
importa —que el elemento esté— y ya está.

    .venv/bin/python pruebas/ver_canto.py [--capturas] [--url ...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

RAIZ = Path(__file__).resolve().parent.parent
CAPTURAS = RAIZ / "pruebas" / "capturas"

ESCRITORIO = {"width": 1440, "height": 960}
MOVIL = {"width": 390, "height": 844}


class Resultado:
    def __init__(self) -> None:
        self.bien: list[str] = []
        self.mal: list[str] = []

    def comprobar(self, condicion: bool, texto: str) -> bool:
        (self.bien if condicion else self.mal).append(texto)
        print(f"  {'✓' if condicion else '✗'} {texto}")
        return condicion

    def resumen(self) -> int:
        print(f"\n{len(self.bien)} bien · {len(self.mal)} mal")
        for m in self.mal:
            print(f"  ✗ {m}")
        return 1 if self.mal else 0


def abrir(navegador, url: str, tamano: dict, movil: bool = False):
    contexto = navegador.new_context(
        viewport=tamano,
        device_scale_factor=2,
        is_mobile=movil,
        has_touch=movil,
    )
    pagina = contexto.new_page()
    errores: list[str] = []
    pagina.on("pageerror", lambda e: errores.append(str(e)))
    pagina.on("console", lambda m: errores.append(m.text) if m.type == "error" else None)
    pagina.goto(url, wait_until="domcontentloaded")
    return contexto, pagina, errores


def revisar_pagina(r: Resultado, navegador, url: str, tamano: dict,
                   etiqueta: str, capturas: bool, movil: bool = False) -> None:
    print(f"\n── {etiqueta} ({tamano['width']}×{tamano['height']})")
    contexto, pagina, errores = abrir(navegador, f"{url}/modules/canto/", tamano, movil)
    try:
        pagina.wait_for_selector("#legal", state="attached", timeout=15000)
        pagina.wait_for_function(
            "document.getElementById('legal').textContent.length > 10", timeout=15000)

        r.comprobar(pagina.title().startswith("Canto"), f"{etiqueta}: título de la página")

        legal = pagina.locator("#legal").inner_text()
        r.comprobar("con permiso" in legal and "derechos" in legal,
                    f"{etiqueta}: aviso legal presente")
        r.comprobar(len(legal) < 200, f"{etiqueta}: el aviso legal es una línea, no un muro")

        # Cada algoritmo con su explicación, no sólo la sigla.
        opciones = pagina.locator("#algoritmo option").all_inner_texts()
        r.comprobar(len(opciones) >= 4, f"{etiqueta}: los cuatro algoritmos de tono")
        pista = pagina.locator("#pista-algoritmo").inner_text()
        r.comprobar(len(pista) > 25, f"{etiqueta}: el algoritmo lleva explicación ({pista[:40]}…)")

        for control, ident in [("transposición", "transposicion"), ("fuerza", "fuerza"),
                               ("protección", "proteccion"), ("balance", "balance")]:
            texto = pagina.locator(f"#pista-{ident}").inner_text()
            r.comprobar(len(texto) > 20, f"{etiqueta}: {control} lleva explicación")

        # Valores por defecto: sin tocar nada tiene que haber algo sensato.
        r.comprobar(pagina.locator("#transposicion").input_value() == "0",
                    f"{etiqueta}: transposición por defecto 0")
        r.comprobar(pagina.locator("#fuerza").input_value() == "0.7",
                    f"{etiqueta}: fuerza por defecto 0,7")
        r.comprobar(pagina.locator("#proteccion").input_value() == "0.33",
                    f"{etiqueta}: protección por defecto 0,33")
        r.comprobar(pagina.locator("#balance").input_value() == "0.5",
                    f"{etiqueta}: balance por defecto al 50 %")
        r.comprobar(not pagina.locator("#limpiar").is_checked(),
                    f"{etiqueta}: la limpieza viene apagada")

        # Las dos pestañas, y que el balance sólo salga en el flujo principal.
        pagina.locator("#tab-voz").click()
        pagina.wait_for_timeout(250)
        r.comprobar(pagina.locator("#campo-balance").is_hidden(),
                    f"{etiqueta}: el balance se esconde en el flujo de voz seca")
        pagina.locator("#tab-cancion").click()
        pagina.wait_for_timeout(250)
        r.comprobar(pagina.locator("#campo-balance").is_visible(),
                    f"{etiqueta}: el balance vuelve en el flujo de canción")

        # El chrome compartido tiene que llegar de verdad. Al sacarlo de
        # voz.css es fácil dejarse una clase dentro y que aquí caiga en
        # el estilo por defecto del navegador sin que nada falle: pasó
        # con .controles, que sin su rejilla apilaba los parámetros, y
        # con .sello y .medidas, que salían como un <dl> pelado.
        heredado = pagina.evaluate("""() => {
          const de = (sel, prop) => {
            const el = document.querySelector(sel);
            return el ? getComputedStyle(el)[prop] : null;
          };
          return {
            controles: de('.controles', 'display'),
            campo:     de('.campo', 'display'),
            panel:     de('.panel', 'position'),
            soltar:    de('.soltar', 'display'),
            // De estos dos no vale mirar `display`: .sello es hijo de un
            // contenedor flex, y ahí el navegador convierte su
            // inline-flex en flex; y .medida nunca declara display. Se
            // miran propiedades que sólo pone la hoja compartida.
            sello:     de('.sello', 'borderRadius'),
            medida:    de('.medida', 'backgroundColor'),
          };
        }""")
        r.comprobar(heredado["controles"] == "grid",
                    f"{etiqueta}: .controles trae su rejilla ({heredado['controles']})")
        r.comprobar(heredado["campo"] == "flex", f"{etiqueta}: .campo trae su estilo")
        r.comprobar(heredado["panel"] == "relative", f"{etiqueta}: .panel trae su estilo")
        r.comprobar(heredado["soltar"] == "flex", f"{etiqueta}: .soltar trae su estilo")
        if heredado["sello"] is not None:
            r.comprobar(heredado["sello"] == "999px",
                        f"{etiqueta}: .sello trae su estilo ({heredado['sello']})")
            r.comprobar(heredado["medida"] not in (None, "rgba(0, 0, 0, 0)"),
                        f"{etiqueta}: .medida trae su estilo ({heredado['medida']})")

        # Nada debe desbordar a lo ancho.
        desborde = pagina.evaluate(
            "() => document.documentElement.scrollWidth - document.documentElement.clientWidth")
        r.comprobar(desborde <= 1, f"{etiqueta}: no hay desbordamiento horizontal ({desborde} px)")

        if capturas:
            CAPTURAS.mkdir(parents=True, exist_ok=True)
            pagina.locator("details.ajustes").first.evaluate("d => d.open = true")
            pagina.wait_for_timeout(400)
            destino = CAPTURAS / f"canto-{etiqueta}.png"
            pagina.screenshot(path=destino, full_page=True)
            print(f"  → {destino.relative_to(RAIZ)}")

        reales = [e for e in errores if "favicon" not in e.lower()]
        r.comprobar(not reales, f"{etiqueta}: sin errores de JavaScript"
                                + (f" ({reales[:2]})" if reales else ""))
    finally:
        contexto.close()


def revisar_inicio(r: Resultado, navegador, url: str, capturas: bool) -> None:
    print("\n── pantalla inicial")
    contexto, pagina, _ = abrir(navegador, url, ESCRITORIO)
    try:
        pagina.wait_for_selector(".module", timeout=15000)
        nombres = pagina.locator(".module__name").all_inner_texts()
        r.comprobar(any("Canto" in n for n in nombres),
                    f"la tarjeta de canto está en la pantalla inicial ({nombres})")
        tarjeta = pagina.locator(".module", has_text="Canto").first
        r.comprobar("/modules/canto/" in (tarjeta.get_attribute("href") or ""),
                    "la tarjeta enlaza al módulo")
        if capturas:
            CAPTURAS.mkdir(parents=True, exist_ok=True)
            pagina.screenshot(path=CAPTURAS / "inicio-escritorio.png", full_page=True)
    finally:
        contexto.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--capturas", action="store_true")
    args = ap.parse_args()

    r = Resultado()
    with sync_playwright() as p:
        navegador = p.chromium.launch()
        try:
            revisar_inicio(r, navegador, args.url, args.capturas)
            revisar_pagina(r, navegador, args.url, ESCRITORIO, "escritorio", args.capturas)
            revisar_pagina(r, navegador, args.url, MOVIL, "movil", args.capturas, movil=True)
        finally:
            navegador.close()
    return r.resumen()


if __name__ == "__main__":
    sys.exit(main())
