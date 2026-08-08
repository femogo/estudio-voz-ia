"""Que el módulo de voz siga como estaba.

El chrome común se sacó de `voz.css` a `/assets/modulo.css` para que lo
compartan los dos módulos. Esto comprueba que al módulo de voz no se le
ha caído nada por el camino.

    .venv/bin/python pruebas/ver_voz.py [--capturas]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

RAIZ = Path(__file__).resolve().parent.parent
CAPTURAS = RAIZ / "pruebas" / "capturas"

# Propiedades que, si se hubieran perdido en la mudanza del CSS, dejarían
# la página descolocada de una forma que se ve a simple vista.
ESPERADO = [
    (".modulo", "maxWidth", "1180px"),
    (".paneles", "display", "grid"),
    (".campo", "display", "flex"),
    (".controles", "display", "grid"),
    (".boton", "cursor", "pointer"),
    (".soltar", "display", "flex"),
    (".panel", "position", "relative"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--capturas", action="store_true")
    args = ap.parse_args()

    fallos: list[str] = []

    with sync_playwright() as p:
        navegador = p.chromium.launch()
        contexto = navegador.new_context(viewport={"width": 1440, "height": 960},
                                         device_scale_factor=2)
        pagina = contexto.new_page()
        errores: list[str] = []
        pagina.on("pageerror", lambda e: errores.append(str(e)))
        pagina.goto(f"{args.url}/modules/voz/", wait_until="domcontentloaded")
        pagina.wait_for_selector("#perfiles", timeout=15000)
        pagina.wait_for_timeout(1200)

        for selector, propiedad, valor in ESPERADO:
            if not pagina.locator(selector).count():
                fallos.append(f"no existe {selector}")
                print(f"  ✗ {selector} no está en la página")
                continue
            real = pagina.evaluate(
                f"() => getComputedStyle(document.querySelector({selector!r})).{propiedad}")
            ok = str(real).startswith(valor)
            if not ok:
                fallos.append(f"{selector}.{propiedad} = {real}, se esperaba {valor}")
            print(f"  {'✓' if ok else '✗'} {selector} · {propiedad} = {real}")

        desborde = pagina.evaluate(
            "() => document.documentElement.scrollWidth - document.documentElement.clientWidth")
        if desborde > 1:
            fallos.append(f"desbordamiento horizontal de {desborde} px")
        print(f"  {'✓' if desborde <= 1 else '✗'} sin desbordamiento horizontal ({desborde} px)")

        # Los perfiles se pintan desde el backend: si el JS se hubiera roto,
        # aquí no habría nada.
        perfiles = pagina.locator(".perfil").count()
        print(f"  {'✓' if perfiles else '✗'} perfiles pintados: {perfiles}")
        if not perfiles:
            fallos.append("no se ha pintado ningún perfil")

        reales = [e for e in errores if "favicon" not in e.lower()]
        if reales:
            fallos.append(f"errores de JavaScript: {reales[:2]}")
        print(f"  {'✓' if not reales else '✗'} sin errores de JavaScript")

        if args.capturas:
            CAPTURAS.mkdir(parents=True, exist_ok=True)
            pagina.screenshot(path=CAPTURAS / "voz-escritorio.png", full_page=True)
            print(f"  → {(CAPTURAS / 'voz-escritorio.png').relative_to(RAIZ)}")

        navegador.close()

    print(f"\n{'todo en orden' if not fallos else str(len(fallos)) + ' fallo(s)'}")
    for f in fallos:
        print(f"  ✗ {f}")
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())
