![Estudio de voz](docs/capturas/banner.png)

# Musica — estudio local de inteligencia musical

Clona una voz a partir de unas grabaciones y le hace leer cualquier texto; o
coge una canción, la separa en pistas, pasa la voz por un modelo entrenado con
la tuya y vuelve a mezclarla.

Todo en local, en un contenedor LXC de Proxmox con una **RTX 4060 de 8 GB**. Sin
llamadas a APIs de pago y con una restricción de licencia que condicionó cada
elección de modelo: **todo lo que se usa permite uso comercial**.

| ![Inicio](docs/capturas/01-inicio.png) | ![Clonación de voz](docs/capturas/02-voz.png) |
|---|---|
| **Inicio** — los módulos disponibles. | **01 · Clonación de voz** — perfiles, análisis de la referencia y lectura. |
| ![Canto](docs/capturas/03-canto.png) | ![En móvil](docs/capturas/04-voz-movil.png) |
| **02 · Canto con tu voz** — separación, conversión de timbre y remezcla. | La interfaz responde en móvil. |

> ### Este código lo escribió una IA
>
> No escribí ni una línea de este repositorio. Lo escribió **Claude**,
> dirigido por mí a lo largo de varias sesiones. Yo puse el objetivo, las
> restricciones que no se negocian y el criterio de cuándo algo estaba mal; la
> IA puso el código.
>
> La crónica de la construcción, **narrada por la propia IA** —con los errores
> que cometió y lo que hubo que tirar—, está en
> [docs/COMO-SE-CONSTRUYO.md](docs/COMO-SE-CONSTRUYO.md).
>
> Uno de los seis proyectos de
> [laboratorio-ia-local](https://github.com/femogo/laboratorio-ia-local).

---

## Arquitectura

Dos módulos sobre una infraestructura común. Lo compartido no está ahí por
simetría: la cola, el gestor de modelos y el lector de audio por trozos son
justamente lo que permite que tres modelos que no caben juntos convivan en 8 GB.

```mermaid
flowchart TB
    subgraph web["Navegador"]
        UI["Inicio · Voz · Canto"]
    end

    subgraph server["server/ — infraestructura compartida"]
        API["api.py · SSE de progreso"]
        COLA["jobs.py<br/>un worker · secuencial · cancelable"]
        MODELOS["models.py<br/>uno cargado a la vez<br/>descarga por inactividad"]
        AUDIO["audio.py<br/>lectura por bloques · solape · crossfade"]
        SEP["separacion.py<br/>Demucs htdemucs_ft"]
        API --> COLA --> MODELOS
        COLA --> AUDIO
    end

    subgraph modulos["Módulos"]
        VOZ["voz/<br/>Chatterbox Multilingual v3"]
        CANTO["canto/<br/>RVC vía Applio"]
    end

    subgraph aparte["Proceso aparte — venv propio"]
        APPLIO["Applio 3.6.4<br/>torch 2.11 · numpy 2"]
    end

    web -->|"HTTP + SSE"| API
    MODELOS --> VOZ & SEP
    COLA --> CANTO
    CANTO -->|"líneas JSON"| APPLIO
    SEP --> CANTO

    style MODELOS stroke:#67c5e8,stroke-width:2px
    style APPLIO stroke:#67c5e8,stroke-width:2px
```

**Por qué Applio vive aparte:** fija `torch 2.11` y `numpy 2.4`; aquí mandan
`torch 2.6+cu124` y `numpy 1.26`, que es lo que dejó instalar Chatterbox. Numpy 1
y 2 no conviven en un intérprete. Así que Applio tiene su propio venv y se le
habla desde fuera —por CLI para entrenar, por un proceso vivo con protocolo de
líneas JSON para convertir—. Cargar el modelo en cada bloque multiplicaría el
tiempo: medido, 7,9 s la primera conversión y 2,1 s las siguientes.

---

## Licencias: la restricción que eligió los modelos

Buena parte de los modelos de voz que suenan mejor no se pueden usar
comercialmente, y eso descartó a los candidatos obvios:

| Modelo | Licencia | Veredicto |
|---|---|---|
| **Chatterbox Multilingual v3** | MIT en código **y pesos** | **Elegido** |
| F5-TTS | Checkpoints CC-BY-NC-4.0 (heredado de Emilia) | Descartado |
| Fish Speech | Fish Audio Research License | Descartado |
| XTTS-v2 | Coqui Public Model License | Descartado |
| **Applio 3.6.4** (RVC) | MIT, sin `fairseq`, Python 3.12 | **Elegido** |

`fairseq` es la razón por la que media docena de forks de RVC se quedaron
clavados en Python 3.10 y torch viejo. Applio lo quitó, y eso es lo que lo hace
instalable hoy.

---

## Arrancar

```bash
./run.sh          # http://localhost:8080
./run.sh 9000     # otro puerto
```

El recorrido paso a paso está en [docs/TUTORIAL.md](docs/TUTORIAL.md).

---
## Estructura

```
server/             infraestructura compartida por todos los módulos
  config.py         rutas, límites y ajustes por variable de entorno
  db.py             SQLite (WAL, una conexión por hilo, altas de columna)
  jobs.py           cola de trabajos: un worker, ejecución secuencial, cancelación
  models.py         gestor de modelos: carga perezosa y descarga por inactividad
  audio.py          lectura y escritura por trozos, ventanas con solape, crossfade
  separacion.py     separación de fuentes con Demucs (htdemucs_ft)
  storage.py        subidas validadas por contenido
  api.py            /api/jobs — listar, ver, cancelar, borrar, ficheros, SSE
  app.py            monta la web, los módulos y /api/health
modules/voz/        módulo de clonación de voz
  engine.py         interfaz MotorVoz + adaptador de Chatterbox
  analysis.py       análisis del audio de referencia y veredicto
  api.py            /api/voz — perfiles y síntesis
  web/              lo que sólo es suyo
modules/canto/      módulo de canto por conversión de timbre
  rvc.py            puente con Applio: entrenamiento e inferencia
  engine.py         separar → convertir → volver a mezclar
  dataset.py        preparación del material antes de entrenar
  tono.py           tesitura del material: ¿canta o sólo habla?
  api.py            /api/canto — voces, canciones y voces secas
  web/              lo que sólo es suyo
servicios/          lo que no cabe en el entorno principal
  applio/           Applio 3.6.4 con su propio venv (torch 2.11, numpy 2)
  rvc_worker.py     proceso de conversión, protocolo de líneas JSON
web/assets/
  styles.css        el mar y la pantalla inicial
  modulo.css        el chrome de un módulo, común a los dos
pruebas/            verificación con navegador y con audio real
data/               perfiles, voces, salidas, base de datos y pesos (.gitignore)
```

## Infraestructura compartida

**Cola de trabajos.** Un único worker: con 8 GB, dos trabajos a la vez sólo
consiguen que no quepa ninguno. Estados `pendiente / en_curso / terminado /
fallido`, con progreso 0-100, mensaje, ruta del resultado y la traza completa
si falla. Todo en SQLite, así que sobrevive a un reinicio; los trabajos que se
quedaron `en_curso` al morir el proceso se marcan como fallidos al arrancar.

```python
from server.jobs import cola

cola.registrar("mi.tipo", manejador)          # al importar el módulo
cola.encolar("mi.tipo", {"parametro": 1})     # desde un endpoint

def manejador(trabajo, progreso):
    progreso.paso(40, "A mitad")
    return str(ruta_del_resultado)
```

Un trabajo se puede **cancelar**. No se mata el hilo: se le pide, y el manejador
sale por su propio pie en el siguiente punto seguro —entre épocas, entre bloques
de audio—, que es donde lo que hay en disco está entero. Por eso cancelar un
entrenamiento no corrompe el checkpoint.

```python
progreso.comprobar()          # lanza Cancelado si han pedido parar
progreso.paso(40, "A mitad", epoca=12, restante_s=310)
```

Lo que se pasa por palabras clave a `paso()` viaja hasta la interfaz por el mismo
SSE, pero no se guarda en SQLite: cambia cada pocos segundos y sólo importa en
vivo.

**Gestor de modelos.** Uno cargado a la vez; cargar otro descarga el anterior,
en el acto y no por temporizador. Un vigilante además lo saca de la VRAM tras 10
minutos sin uso (`MUSICA_MINUTOS_INACTIVIDAD`). Registra en el log la VRAM antes
y después de cada carga y descarga.

```python
from server.models import gestor

gestor.registrar("mi_modelo", cargador)
with gestor.usar("mi_modelo") as modelo:      # mientras dure, nadie lo descarga
    ...
```

Un modelo que corre en **otro proceso** también pide plaza aquí, aunque su VRAM
no la vea este intérprete: lo que importa es el efecto de pedirla, que es
descargar lo que hubiera antes de que el subproceso empiece a reservar memoria.
Así es como conviven Chatterbox, Demucs y RVC sin coincidir nunca en la tarjeta.

**Audio por trozos.** Nada se decodifica entero, en ningún módulo. `server/audio.py`
da la lectura por bloques (`trozos_pcm`), las ventanas con solape
(`bloques_solapados`) y la escritura incremental con crossfade (`Escritor`).

El solape reparte: se descarta un margen en cada extremo del bloque y el
crossfade se hace en lo que queda en medio. Coser por el borde es coser por donde
el modelo peor trabaja, y la costura se oye.

```
bloque k    [····|=========|····]
bloque k+1            [····|=========|····]
                       ^^^^ descartado      ^^^^^ aquí se cose
```

**Separación de fuentes.** `server/separacion.py`, con **htdemucs_ft**. Vive en
`server/` y no dentro del módulo de canto porque no es suya: generar covers,
sacar una base para practicar o analizar sólo la voz de una mezcla empiezan
todos por el mismo paso.

```python
from server import separacion

pistas = separacion.separar(cancion, carpeta)   # voz, batería, bajo, resto
pistas.voz, pistas.instrumental
```

La estadística de normalización se mide sobre la canción entera en una pasada
aparte antes de tocar la GPU: si cada bloque usara la suya, un bloque silencioso
se amplificaría y en las costuras se oiría el escalón.

**Endpoints genéricos**

| Ruta | Qué hace |
|---|---|
| `GET /api/jobs?tipo=&limite=` | lista de trabajos |
| `GET /api/jobs/stream` | progreso en directo por SSE |
| `GET /api/jobs/{id}` | un trabajo |
| `POST /api/jobs/{id}/cancelar` | pide parar; sale en el siguiente punto seguro |
| `GET /api/jobs/{id}/resultado` | el fichero principal |
| `GET /api/jobs/{id}/ficheros` | todo lo que ha producido |
| `GET /api/jobs/{id}/ficheros/{nombre}` | uno de ellos |
| `DELETE /api/jobs/{id}` | borra el trabajo y su salida (409 si está en la GPU) |
| `GET /api/health` | GPU, VRAM libre, modelo cargado y longitud de la cola |

Un trabajo de canto deja la mezcla, la voz convertida y las cinco pistas, así que
`resultado` —pensado para un único fichero— se quedó corto y ahora hay además un
listado genérico de lo que haya en la carpeta de salida.

## Módulo de voz

**Motor: Chatterbox Multilingual v3** (Resemble AI), MIT en código y pesos.
Se descartaron por licencia no comercial: **F5-TTS** (checkpoints CC-BY-NC-4.0,
heredado del dataset Emilia), **Fish Speech** (Fish Audio Research License, sólo
investigación) y **XTTS-v2** (Coqui Public Model License).

Todo pasa por `MotorVoz.sintetizar(texto, ruta_referencia, parametros) -> ruta`.
Cambiar de motor es escribir otra subclase en `engine.py`.

- **T3 en fp16, S3Gen en fp32.** El vocoder de S3Gen fabrica sus ondas seno en
  fp32 y falla con `expected mat1 and mat2 to have the same dtype` si se pasa a
  media precisión. Con este reparto ocupa ~2,4 GB de VRAM.
- Al pasar la expresividad a `generate()` hay que darle el valor **ya redondeado
  a fp16**. Si no, Chatterbox lo compara con el guardado, no coinciden (fp16 no
  representa 0,35 ni 0,65 ni 0,70), reconstruye `emotion_adv` en fp32 y T3 muere
  con el mismo error de dtype.
- Chatterbox marca cada audio generado con una **marca de agua PerTh** inaudible.
- La **velocidad** se aplica estirando el tiempo después de sintetizar: el modelo
  no tiene control de velocidad propio.
- Los textos largos se parten por frases (máximo ~280 caracteres por fragmento)
  y se concatenan con pausas según la puntuación.

**Perfiles.** Se suben wav, mp3, m4a, flac u ogg. El tipo se valida por los
bytes del fichero, no por la extensión. De cada audio se miden duración,
frecuencia, saturación, ruido de fondo, relación voz/ruido, silencios y
reverberación, y se emite un veredicto **utilizable / mejorable / inservible**
con el motivo concreto. Luego se normaliza a mono a 24 kHz y se recortan los
silencios de los extremos.

De la referencia sólo se guardan los primeros 60 s (`MUSICA_SEGUNDOS_REFERENCIA`)
porque el modelo escucha 10, y el análisis mira como mucho los primeros 10 min
(`MUSICA_SEGUNDOS_ANALISIS`) y lo dice cuando recorta.

> La reverberación es una estimación sin respuesta al impulso: distingue con
> fiabilidad una sala seca de una viva, pero la cifra en segundos no vale como
> RT60. Por eso la interfaz muestra la etiqueta y no el número.

## Módulo de canto

**Motor: RVC vía [Applio](https://github.com/IAHispano/Applio) 3.6.4**, MIT.

Se miró qué había vivo antes de elegir:

| Candidato | Estado |
|---|---|
| **Applio** (IAHispano) | MIT, movimiento la semana pasada, **sin fairseq**, Python 3.12, CLI documentada con entrenamiento e inferencia. **Elegido.** |
| RVC-Project/…-WebUI | El original, MIT, 36.000 estrellas, pero arrastra `fairseq` y 557 incidencias abiertas |
| `rvc-python`, paquete `rvc` | Sólo inferencia: no entrenan |
| Los muchos `Applio-RVC-Fork` | Copias abandonadas de 2023 que fijan `torch==2.0.0` |

`fairseq` es la razón por la que media docena de forks se quedaron clavados en
Python 3.10 y torch viejo. Applio lo quitó, y eso es lo que lo hace instalable
hoy.

**Vive en su propio entorno.** Applio fija `torch==2.11.0` y `numpy==2.4.6`;
aquí mandan `torch==2.6.0+cu124` y `numpy==1.26.4` porque es lo que quedó al
instalar Chatterbox, y numpy 1 y 2 no conviven en un intérprete. Así que Applio
está en `servicios/applio/` con su propio venv y se le habla desde fuera. El
entorno principal no se ha tocado.

```
principal   torch 2.6.0+cu124  numpy 1.26.4   Chatterbox · Demucs
applio      torch 2.11.0+cu130 numpy 2.4.6    RVC
```

Las dos compilaciones de CUDA funcionan con el driver instalado (580.126.09,
que soporta CUDA 13). Se comprobó `torch.cuda.is_available()` en los dos.

**Cómo se hablan.** Para entrenar, por CLI: cada etapa es un proceso que empieza
y acaba. Para convertir, por un proceso vivo con protocolo de líneas JSON
(`servicios/rvc_worker.py`), porque una canción se convierte por bloques y
cargar el modelo en cada bloque multiplicaría el tiempo — medido, 7,9 s la
primera conversión y 2,1 s las siguientes.

> `core.py` de Applio atrapa los fallos de sus propios subprocesos, imprime una
> frase y **sale con código 0**. El código de salida no sirve para saber si una
> etapa ha hecho algo, así que después de cada una se comprueba que ha dejado
> los ficheros que tenía que dejar. Sin eso, un dataset que Applio no sabe leer
> —ignora cualquier extensión que no sea wav, mp3, flac u ogg— recorre las
> cuatro etapas en 40 segundos y falla al final sin decir por qué.

### Los dos flujos

**Canción completa.** Se separa con htdemucs_ft, el stem vocal pasa por el
modelo y se vuelve a mezclar con el instrumental, con control de balance.
Devuelve la canción, la voz convertida y las cinco pistas por separado.

**Voz seca.** Una grabación tuya cantando entra directa al modelo, sin
separación previa.

Todo vuelve siempre a 44.100 Hz: la separación trabaja ahí y RVC devuelve a
40.000, y arrastrar dos rejillas de tiempo distintas desalinea la voz del
instrumental. Cada bloque convertido se remuestrea y se ajusta al número exacto
de muestras que entró — el convertidor devuelve unos 20 ms de menos por bloque,
y veinte bloques son casi medio segundo de desfase acumulado.

### Entrenamiento

Reutiliza los perfiles del módulo de voz. Es un trabajo en cola con progreso
real por época, punto de guardado periódico y cancelación.

> **El módulo de voz tuvo que cambiar para esto.** Guardaba sólo los primeros
> 60 s de cada muestra, en mono a 24 kHz, y borraba el original: es cuanto
> necesita Chatterbox. Para entrenar una voz que cante hacen falta minutos y la
> banda alta que ese remuestreo se lleva por delante. Ahora el original se
> conserva (`muestras.material`) y es lo que se usa como material de partida.

**¿Canta o sólo habla?** (`tono.py`) Un modelo sólo sabe sonar dentro del
terreno que pisó el material. Nueve minutos hablando no le enseñan una nota
aguda sostenida, y al pedírsela improvisa. Se mide con dos cosas a la vez:

- **rango** de la curva de tono, recortando el 5 % de cada punta;
- **notas sostenidas**: proporción de tiempo con el tono quieto.

Ninguna decide sola —una lectura teatral tiene rango, una frase acabada en vocal
larga tiene algo de sostenido—. La tolerancia de «quieto» es de semitono y
medio: un vibrato normal se mueve ±0,5 st y con menos margen ninguna nota
cantada de verdad contaría.

Y se mira el material **entero**, no los primeros minutos: quien graba para
clonar su voz suele leer primero y cantar al final. Medido con la grabación de
nueve minutos, mirando sólo los tres primeros el veredicto salía «habla»;
entera, «canta» (17 semitonos, do2–fa3, 41 % sostenido).

Si no hay canto, la interfaz lo dice y avisa de que las notas agudas saldrán
pobres. No lo impide.

### Parámetros

Con los valores por defecto sale algo razonable sin tocar nada.

| Parámetro | Por defecto | Qué hace |
|---|---|---|
| Transposición | 0 | Sube o baja la melodía en semitonos. Doce es una octava. |
| Extracción de tono | `rmvpe` | Cada algoritmo con su explicación de una línea en la interfaz, no sólo la sigla |
| Fuerza de la conversión | 0,70 | Cuánto se parece a la voz entrenada; más alto arrastra más sus manías |
| Protección de consonantes | 0,33 | Deja pasar sin tocar consonantes y respiraciones |
| Balance voz / instrumental | 0,50 | ±12 dB en decibelios, no en proporción lineal |

### La cadena de limpieza, pendiente

El interruptor existe y viene **apagado**, como debe. Pero conviene saber qué
hay detrás: la cadena de de-reverb y `resemble-enhance` que se daba por hecha
**no estaba construida**. Lo que hay en `modules/voz/analysis.py` mide la
reverberación y emite un veredicto, pero no toca el audio.

Y montarla hoy tal cual no sale gratis: `resemble-enhance` sigue en la versión
0.0.1 de diciembre de 2023 y fija `torch==2.1.1` y `numpy==1.26.2`. Instalarlo
en el entorno principal bajaría torch de 2.6 a 2.1 y rompería el módulo de voz —
exactamente el problema del que avisaba el encargo, sólo que en esta dependencia
y no en el fork de RVC.

De momento el interruptor hace una **reducción de ruido espectral**, que es lo
que se puede hacer sin romper nada. No es de-reverb: si la sala suena viva, esto
no la seca. El de-reverb y el realzado neuronal necesitan su propio entorno
aislado, como el de Applio.

## Límites de subida

Se declaran **por tipo de entidad**, porque un stem de una canción no pesa lo
que una muestra de voz:

```python
config.registrar_subida("voz.muestra",   mb=500,  ficheros=8, rutas=(...))
config.registrar_subida("cancion.pista", mb=1500, ficheros=4, rutas=(...))
```

| Entidad | Por fichero | Por envío | Por qué |
|---|---|---|---|
| `voz.muestra` | 500 MB | 8 | Nueve minutos de wav sin pérdidas son unos 83 MB |
| `cancion.pista` | 1500 MB | 4 | Una canción en wav son ~50 MB por minuto, y un stem pesa lo mismo que la canción entera |

| Variable | Qué ajusta |
|---|---|
| `MUSICA_MAX_SUBIDA_VOZ_MUESTRA_MB` | tamaño por fichero de esa entidad |
| `MUSICA_MAX_FICHEROS_VOZ_MUESTRA` | ficheros por envío de esa entidad |
| `MUSICA_MAX_SUBIDA_CANCION_PISTA_MB` | ídem para las canciones |
| `MUSICA_MAX_SUBIDA_MB` | valor por defecto de todas las entidades |
| `MUSICA_MARGEN_DISCO_MB` | hueco que se deja siempre libre (2 GB) |

Y se aplica en las cuatro capas:

1. **Cliente** — `GET /api/limites` alimenta el aviso de la página; un fichero
   que se pasa se marca en rojo y ni se envía. La subida va por `XMLHttpRequest`
   para poder pintar el progreso real.
2. **Guardia ASGI** ([server/uploads.py](server/uploads.py)) — mira
   `Content-Length` y responde 413 sin leer el cuerpo, o 507 si no hay disco.
3. **Aplicación** ([server/storage.py](server/storage.py)) — comprueba el tamaño
   real de cada fichero y vigila el disco mientras escribe, por si no venía
   `Content-Length` o venía mentido.
4. **Disco** — se rechaza cualquier subida que dejaría el disco por debajo del
   margen.

El rechazo lleva siempre el tamaño real y el máximo:
`«enorme.wav» ocupa 535,6 MB y el máximo por fichero es 500,0 MB.`

Nada se carga entero en memoria: Starlette vuelca cada parte a disco a partir de
1 MB, `TMPDIR` apunta a `data/temp` para que ese hueco lo mida la comprobación
de espacio, y de ahí se copia a trozos de 4 MB.

**Otras capas, comprobadas:** uvicorn no limita el cuerpo de la petición (un
envío de 536 MB llega hasta la aplicación) y el `max_part_size` de Starlette
sólo afecta a los campos de formulario, no a los ficheros. No hay proxy delante;
si algún día se pone nginx, hay que subirle `client_max_body_size`.

## Añadir un módulo

1. Escribe el módulo en `modules/<nombre>/` con su `router` y una función
   `registrar()` que enganche manejadores en `cola` y cargadores en `gestor`.
2. Inclúyelo en [server/app.py](server/app.py) **antes** de los montajes
   estáticos — el `mount("/")` es un comodín y se traga lo que venga después.
3. Añade su entrada a `MODULES`; con `href` la tarjeta de la pantalla inicial se
   convierte en enlace, y con `tipos` late mientras la GPU trabaja para él.

## Verificación

```bash
.venv/bin/python pruebas/ver_canto.py --capturas   # navegador, escritorio y móvil
.venv/bin/python pruebas/ver_voz.py                # que el módulo 01 siga como estaba
.venv/bin/python pruebas/ver_memoria.py            # nunca dos modelos en la tarjeta
.venv/bin/python pruebas/ver_audio.py --voz <id> --cancion <wav> --seca <wav>
```

Medido con el servidor parado, una canción real de **cinco minutos** (44,1 kHz
estéreo) y la voz entrenada con «Mi voz»:

| | |
|---|---|
| **Pico de VRAM** | **4884 MB** de 7797 |
| Tiempo total | 76 s (13 bloques de separación + 9 de conversión + mezcla) |
| Duración de salida | 300,000 s, desvío **0 ms** |
| Voz convertida vs. su stem | +20 ms (dos tramas del medidor) |
| Mezcla final vs. original | 0 ms |
| Flujo secundario (25 s) | 3226 MB de pico, 0 ms de desvío |

El entrenamiento de 100 épocas con 9,2 minutos de material tardó 36 minutos y
llegó a 2913 MB.

**Barridos.** No se prueban sólo los valores por defecto: transposición en
±24, ±12, ±7, ±3 y 0; fuerza en 0, 0,25, 0,5, 0,7, 0,9 y 1; protección en 0,
0,15, 0,33 y 0,5; los cuatro algoritmos de tono; y el balance en 0, 0,25, 0,5,
0,75 y 1. Los 28 salen con audio, sin saturar y con la duración exacta.

**Que el gestor descarga de verdad**, con el vigilante de inactividad apagado
para que no pueda ser él quien libere y dé un falso aprobado:

```
Chatterbox              2383 MB
→ separador              913 MB   (Chatterbox fuera, no 2383 + lo suyo)
→ plaza para RVC         217 MB   (separador fuera)
→ Chatterbox otra vez   2451 MB
→ descargar              217 MB   (partida: 201 MB)
```

**Cancelación.** Una conversión cancelada a mitad de la separación pasa a
`cancelado` en 6 s, sin error y sin dejar ningún fichero a medias. Un
entrenamiento cancelado en la época 2 de 60 hace lo mismo, borra la voz a
medias de la lista y devuelve la VRAM a 270 MB.

## Notas

- Las fuentes están servidas en local: la interfaz funciona sin internet.
- Un reinicio corta el trabajo en curso; se recupera marcado como fallido.
- `--timeout-graceful-shutdown` es necesario: sin él, un navegador con la página
  abierta mantiene su conexión SSE y deja el proceso vivo ocupando la VRAM.
- Documentación de la API en `/api/docs`.

## Licencia

[MIT](LICENSE). Chatterbox (MIT), Applio (MIT) y Demucs mantienen la suya.
