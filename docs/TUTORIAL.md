# Tutorial — clonar una voz y hacerla cantar

Dos recorridos completos: leer un texto con una voz clonada, y convertir la voz
de una canción a esa misma voz.

> **Consentimiento.** Clonar la voz de alguien sin su permiso está mal y en
> muchos sitios además es ilegal. Este tutorial da por hecho que las grabaciones
> son tuyas o que tienes autorización expresa.

---

## 0. Arrancar

```bash
./run.sh          # http://localhost:8080
```

Desde otra máquina de la red: `http://<ip-del-lxc>:8080`.

Hay un solo worker y un solo modelo en VRAM a la vez. Si lanzas un trabajo
mientras corre otro, se encola: es lo correcto con 8 GB, no una limitación
pendiente de arreglar.

---

# Módulo 01 · Clonación de voz

## 1. Reunir las grabaciones

Bastan unos minutos de audio limpio. Formatos: wav, mp3, m4a, flac u ogg —el
tipo se valida por los **bytes del fichero**, no por la extensión—.

Qué busca el sistema:

- voz sola, sin música ni otra persona hablando encima;
- sala seca: cuanta menos reverberación, mejor;
- nivel sano, sin saturar.

## 2. Crear el perfil

En **Perfiles de voz**: nombre, arrastrar los audios, **Analizar y crear perfil**.

De cada audio se miden duración, frecuencia de muestreo, saturación, ruido de
fondo, relación voz/ruido, silencios y reverberación. Y se emite un veredicto con
el motivo concreto:

| Veredicto | Qué significa |
|---|---|
| **utilizable** | Adelante |
| **mejorable** | Funcionará, pero se notará; dice qué falla |
| **inservible** | Mejor volver a grabar |

Luego se normaliza a mono a 24 kHz y se recortan los silencios de los extremos.

Dos detalles de implementación que se ven en la interfaz:

- De la referencia sólo se guardan los **primeros 60 s**, porque el modelo
  escucha 10. El análisis mira como mucho los primeros 10 minutos y avisa cuando
  recorta.
- La reverberación es una **estimación sin respuesta al impulso**: distingue con
  fiabilidad una sala seca de una viva, pero la cifra en segundos no vale como
  RT60. Por eso la interfaz muestra la etiqueta y no el número.

## 3. Hacerle leer algo

En **Lectura**: se pega el texto, se elige el perfil y se ajusta.

| Control | Qué hace |
|---|---|
| **Velocidad** | Se aplica **después** de sintetizar, estirando el tiempo: el modelo no tiene control de velocidad propio |
| **Semilla** | Fija el resultado. La misma semilla y el mismo texto dan el mismo audio |
| **Expresividad** | Cuánta emoción pone. Valores altos ganan viveza y pierden estabilidad |

Los textos largos se parten por frases —máximo ~280 caracteres por fragmento— y
se concatenan con pausas según la puntuación. El contador de fragmentos de la
interfaz dice en cuántos trozos va a partirse.

**Marca de agua.** Chatterbox marca cada audio generado con una marca PerTh
inaudible. No se puede desactivar, y está bien que sea así.

---

# Módulo 02 · Canto con tu voz

Convierte el **timbre** de la voz de una canción al de un modelo entrenado con la
tuya. No cambia la melodía ni la letra: la interpretación sigue siendo la del
cantante original, con tu voz.

## 4. Preparar el material de entrenamiento

Hace falta **canto**, no habla. Un modelo entrenado sólo con voz hablada suena
mal en las notas que nunca oyó.

La preparación de material (`dataset.py`) trocea y limpia las grabaciones, y el
análisis de tesitura (`tono.py`) responde a la pregunta que importa: *¿este
material canta, o sólo habla?* Si el rango es demasiado estrecho, lo dice antes
de que te pases una hora entrenando.

## 5. Entrenar

Desde **Voces**, se crea una voz y se lanza el entrenamiento.

Por dentro va a Applio, en su propio entorno, y cada etapa es un proceso que
empieza y acaba. El progreso llega por SSE con la época y el tiempo restante.

**Se puede cancelar.** No se mata el hilo: se le pide parar y el manejador sale
por su propio pie en el siguiente punto seguro —entre épocas—, que es donde lo que
hay en disco está entero. Por eso cancelar un entrenamiento **no corrompe el
checkpoint**.

## 6. Convertir una canción

Se sube la canción, se elige la voz entrenada y se lanza. Tres pasos encadenados:

```
canción → Demucs (htdemucs_ft) → voz + batería + bajo + resto
              ↓
        voz → RVC (tu modelo) → voz convertida
              ↓
   voz convertida + instrumental → mezcla final
```

El trabajo deja **todo**: la mezcla, la voz convertida sola y las cinco pistas de
la separación. En `GET /api/jobs/{id}/ficheros` está el listado completo.

También se puede partir de una **voz seca** —sin instrumental— y saltarse la
separación.

---

## Cómo evita el sistema que se oigan las costuras

Esto es lo que más trabajo llevó y no se ve en la interfaz.

**Nada se decodifica entero.** Ni en el módulo de voz ni en el de canto. El audio
se lee por bloques, se procesa en ventanas con solape y se escribe de forma
incremental con crossfade.

**El solape no cose por el borde.** Se descarta un margen en cada extremo del
bloque y el crossfade se hace en lo que queda en medio:

```
bloque k    [····|=========|····]
bloque k+1            [····|=========|····]
                       ^^^^ descartado      ^^^^^ aquí se cose
```

Coser por el borde es coser justo por donde el modelo peor trabaja, y la costura
se oye.

**La normalización se mide una vez sobre la canción entera**, en una pasada
aparte antes de tocar la GPU. Si cada bloque usara su propia estadística, un
bloque silencioso se amplificaría y en las costuras habría un escalón audible.

---

## La API, por si quieres automatizar

Todos los módulos comparten los mismos endpoints de trabajos:

| Ruta | Qué hace |
|---|---|
| `GET /api/jobs?tipo=&limite=` | Lista de trabajos |
| `GET /api/jobs/stream` | Progreso en directo por SSE |
| `POST /api/jobs/{id}/cancelar` | Pide parar; sale en el siguiente punto seguro |
| `GET /api/jobs/{id}/ficheros` | Todo lo que ha producido |
| `GET /api/health` | GPU, VRAM libre, modelo cargado y longitud de la cola |

Los trabajos viven en SQLite, así que sobreviven a un reinicio. Los que se
quedaron `en_curso` al morir el proceso se marcan como fallidos al arrancar.

---

## Problemas frecuentes

**El perfil sale «inservible».** El veredicto dice el motivo: normalmente ruido
de fondo o reverberación. Grabar en una habitación con cortinas y alfombra
cambia más el resultado que cualquier ajuste del modelo.

**La voz clonada dice cosas raras al final de la frase.** Suele faltar
puntuación final en el texto. Con el punto puesto, el modelo cierra la frase.

**El canto suena metálico en los agudos.** El material de entrenamiento no
cubría esa tesitura. El análisis de tono lo avisa antes de entrenar.

**Un trabajo no se deja borrar (409).** Está usando la GPU. Se cancela primero y
se borra después.

**Tarda mucho la primera conversión y poco las siguientes.** Es lo esperado: 7,9 s
la primera y 2,1 s las siguientes, porque el proceso de RVC se queda vivo y no
recarga el modelo en cada bloque.
