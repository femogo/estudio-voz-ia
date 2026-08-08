"""Trabajador de conversión de voz. Se ejecuta en el entorno de Applio.

Este fichero es la única cosa nuestra que corre con el intérprete de
Applio: allí mandan torch 2.11 y numpy 2, y en el entorno principal del
estudio mandan torch 2.6 y numpy 1.26, que es lo que pide Chatterbox. No
se pueden importar en el mismo proceso, así que se hablan por aquí.

El protocolo es una línea de JSON por mensaje, por stdin y stdout:

    ←  {"orden": "convertir", "entrada": "...", "salida": "...", ...}
    →  {"ok": true, "salida": "..."}

Existe como proceso vivo, y no como una llamada por conversión, porque
cargar el modelo de voz, el HuBERT y el extractor de tono cuesta unos
segundos: una canción se convierte por bloques y pagar esa carga en cada
bloque multiplicaría el tiempo total. `VoiceConverter` se guarda el
modelo cargado entre llamadas, así que se paga una vez por trabajo.

Todo lo que se imprime por stdout que no sea una respuesta rompería el
protocolo, así que la cháchara de las librerías se desvía a stderr, que
el estudio recoge para el log.
"""

import contextlib
import json
import os
import sys
import traceback

# Applio resuelve rutas relativas a su propio directorio.
AQUI = os.path.dirname(os.path.realpath(__file__))
APPLIO = os.path.join(AQUI, "applio")
os.chdir(APPLIO)
sys.path.insert(0, APPLIO)


def responder(**datos):
    sys.stdout.write(json.dumps(datos) + "\n")
    sys.stdout.flush()


def main() -> int:
    convertidor = None

    for linea in sys.stdin:
        linea = linea.strip()
        if not linea:
            continue
        try:
            mensaje = json.loads(linea)
        except json.JSONDecodeError as exc:
            responder(ok=False, error=f"mensaje ilegible: {exc}")
            continue

        orden = mensaje.get("orden")

        if orden == "salir":
            return 0

        if orden == "ping":
            responder(ok=True, listo=True)
            continue

        if orden != "convertir":
            responder(ok=False, error=f"orden desconocida: {orden!r}")
            continue

        try:
            # Se importa aquí y no arriba para que un `ping` conteste al
            # instante: importar torch y Applio cuesta varios segundos.
            if convertidor is None:
                with contextlib.redirect_stdout(sys.stderr):
                    from rvc.infer.infer import VoiceConverter

                    convertidor = VoiceConverter()

            # convert_audio escribe por stdout su propio parte de guerra;
            # va a stderr para no meterse en medio del protocolo.
            with contextlib.redirect_stdout(sys.stderr):
                convertidor.convert_audio(
                    audio_input_path=mensaje["entrada"],
                    audio_output_path=mensaje["salida"],
                    model_path=mensaje["modelo"],
                    index_path=mensaje.get("indice", ""),
                    pitch=int(mensaje.get("transposicion", 0)),
                    f0_method=mensaje.get("algoritmo", "rmvpe"),
                    index_rate=float(mensaje.get("fuerza", 0.7)),
                    volume_envelope=float(mensaje.get("envolvente", 1.0)),
                    protect=float(mensaje.get("proteccion", 0.33)),
                    hop_length=int(mensaje.get("salto", 128)),
                    # El troceado lo hace el estudio, que sabe dónde están
                    # las costuras y las cose con crossfade. El de Applio
                    # corta por los silencios y aquí estorbaría.
                    split_audio=False,
                    f0_autotune=bool(mensaje.get("afinado", False)),
                    embedder_model=mensaje.get("embebedor", "contentvec"),
                    clean_audio=False,
                    export_format="WAV",
                    sid=0,
                )
            responder(ok=True, salida=mensaje["salida"])
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            responder(ok=False, error=f"{type(exc).__name__}: {exc}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
