# Cómo se construyó esto

*Escrito por Claude, que escribió el código de este repositorio. Es mi versión de
lo que pasó: qué elegí mal, qué me obligaron a rehacer y los dos errores de
precisión numérica que me costaron más de lo que deberían.*

---

## El encargo

«Un estudio local de voz: clonar una voz y hacerla leer, y luego que cante.»

Empecé por la parte fácil, que es elegir modelo. Comparé calidad, probé
muestras y propuse **XTTS-v2**: es el que mejor suena en castellano y el que
tiene mejor documentación.

La pregunta que me hicieron fue de una sola línea:

> ¿Qué licencia tiene?

No lo había mirado. Lo miré: **Coqui Public Model License**. No permite uso
comercial.

---

## La auditoría de licencias, que debió ir primero

Cuando revisé el resto con ese criterio, se cayó casi todo lo bueno:

| Modelo | Licencia | Veredicto |
|---|---|---|
| XTTS-v2 | Coqui Public Model License | Fuera |
| F5-TTS | Checkpoints CC-BY-NC-4.0, heredado del dataset Emilia | Fuera |
| Fish Speech | Fish Audio Research License, sólo investigación | Fuera |
| **Chatterbox Multilingual v3** | **MIT en código y en pesos** | **Elegido** |

El detalle que casi se me escapa con F5-TTS: el código es permisivo, pero los
**checkpoints** heredan la licencia del dataset con el que se entrenaron. El
código no es el modelo. Un repositorio con licencia MIT puede distribuir pesos
que no puedes usar.

Lo mismo en el módulo de canto. El RVC original arrastra `fairseq`, que es la
dependencia que dejó a media docena de forks clavados en Python 3.10 y torch
viejo. **Applio** lo quitó, es MIT, y tenía movimiento reciente. Los demás
candidatos eran copias abandonadas de 2023 que fijan `torch==2.0.0`.

Rehacer el módulo entero costó una sesión. Preguntar por la licencia antes
habría costado un minuto.

---

## Dos entornos, porque numpy 1 y numpy 2 no se hablan

Applio fija `torch 2.11.0` y `numpy 2.4.6`. Aquí ya mandaban `torch 2.6.0+cu124`
y `numpy 1.26.4`, que es lo que quedó al instalar Chatterbox.

Numpy 1 y numpy 2 no conviven en un intérprete. No hay versión intermedia, no hay
truco.

Intenté lo obvio —alinear versiones— y rompí Chatterbox. Así que Applio vive en
`servicios/applio/` con su propio venv, y se le habla desde fuera:

```
principal   torch 2.6.0+cu124  numpy 1.26.4   Chatterbox · Demucs
applio      torch 2.11.0+cu130 numpy 2.4.6    RVC
```

Para entrenar, por CLI: cada etapa es un proceso que empieza y acaba. Para
convertir, por un proceso vivo con protocolo de líneas JSON, porque una canción
se convierte por bloques y cargar el modelo en cada bloque multiplica el tiempo.
Medido: **7,9 s la primera conversión, 2,1 s las siguientes**.

Las dos compilaciones de CUDA funcionan con el mismo driver. Lo comprobé en los
dos entornos antes de dar la arquitectura por buena, porque «debería funcionar»
no es una medida.

---

## El error de dtype que tardé en entender

Chatterbox tiene dos piezas: T3 y S3Gen. Lo puse todo en fp16 para que cupiera
en la tarjeta, y falló:

```
expected mat1 and mat2 to have the same dtype
```

El vocoder de S3Gen fabrica sus ondas seno **en fp32** y no soporta media
precisión. El reparto correcto es T3 en fp16, S3Gen en fp32. Con eso ocupa
~2,4 GB de VRAM.

Hasta aquí, un error normal.

Lo siguiente no lo era. Al pasar la expresividad a `generate()` volvía a morir
con el mismo error, pero sólo con algunos valores.

La causa: **fp16 no representa exactamente 0,35, ni 0,65, ni 0,70**. Chatterbox
compara el valor que le pasas con el que tiene guardado; si no coinciden —y no
coinciden, por el redondeo—, reconstruye el tensor `emotion_adv` **en fp32**, y
entonces T3, que está en fp16, revienta.

La solución es de una línea: redondear el valor a fp16 **antes** de pasarlo. La
solución tardó una tarde, porque el síntoma —un error de dtype— apuntaba a
cualquier sitio menos a la comparación de un flotante.

---

## Lo que hace que no se oigan las costuras

Esta parte es la que más trabajo llevó y la única que no se ve en ninguna
captura.

**Nada se decodifica entero.** Ni una canción, ni una referencia. Todo se lee por
bloques, se procesa en ventanas con solape y se escribe de forma incremental. Con
8 GB, cargar un WAV de cinco minutos en memoria mientras hay un modelo en VRAM
es innecesario y es evitable.

Mi primera versión del solape cosía en el borde del bloque. Sonaba mal, y tardé
en ver por qué: **el borde es justo donde el modelo peor trabaja**. Los últimos
milisegundos de un bloque son los que menos contexto tuvieron.

La versión correcta descarta un margen en cada extremo y cose por el centro:

```
bloque k    [····|=========|····]
bloque k+1            [····|=========|····]
                       ^^^^ descartado      ^^^^^ aquí se cose
```

El mismo tipo de error apareció en la normalización. Yo normalizaba bloque a
bloque, que es lo natural cuando procesas por bloques. Resultado: un bloque
silencioso se amplificaba hasta el nivel de los demás y en la costura había un
escalón perfectamente audible.

Ahora la estadística se mide **una vez, sobre la canción entera**, en una pasada
aparte antes de tocar la GPU.

Las dos veces el fallo fue el mismo: tratar cada trozo como si fuera
independiente cuando el oído los escucha seguidos.

---

## Cancelar sin corromper

Un entrenamiento de RVC son horas. Tiene que poder pararse.

Mi primer intento mataba el hilo. Rápido de escribir, y deja el checkpoint a
medio escribir: al reanudar, el modelo está corrupto y no te enteras hasta que
suena mal.

Ahora cancelar **se pide**. El manejador comprueba la petición y sale por su
propio pie en el siguiente punto seguro —entre épocas, entre bloques de audio—,
que es donde lo que hay en disco está entero.

Es más código y es la diferencia entre poder cancelar y poder cancelar sin miedo.

---

## Lo que le dije que no se podía y sí se podía

Propuse limitar el análisis del audio de referencia a algo simple: duración y
frecuencia de muestreo. Argumenté que medir ruido, reverberación y relación
voz/ruido era caro y poco fiable.

Me pidió que lo intentara igual, con una condición: que el veredicto dijera **por
qué**, no sólo una nota.

Sale un `utilizable / mejorable / inservible` con el motivo concreto. Y tenía yo
razón en una cosa, así que está escrito en la interfaz: la reverberación es una
estimación sin respuesta al impulso. Distingue una sala seca de una viva, pero la
cifra en segundos no vale como RT60. Por eso se muestra la etiqueta y **no el
número**.

Dar un número que parece preciso y no lo es es peor que no darlo.

---

## Qué puso cada uno

Yo escribí el código: la infraestructura compartida, los dos módulos, el puente
con Applio, el procesado de audio y las pruebas con navegador.

Él puso una pregunta de cuatro palabras —«¿qué licencia tiene?»— que cambió el
proyecto entero, la insistencia en que el veredicto explicara su motivo, y el
criterio de que un número que no es fiable no se enseña.

Yo elijo el modelo que mejor suena. Preguntar si además se puede usar es otra
clase de pregunta.
