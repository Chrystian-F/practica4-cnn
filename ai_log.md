# Bitácora de uso de IA

Formato por entrada: fecha, integrante y rol, herramienta, necesidad, prompt exacto, resumen de la respuesta, qué se usó o descartó, cómo se verificó.

### 2026-11-30 — Chrystian (Rol A) — Claude (claude.ai)
- **Necesidad:** plazo de dos días para la práctica; usé IA para escribir los TODO de SimpleCNN y run_epoch.
- **Prompt:** "ayúdame con lo que debo hacer como Rol A" (con el contexto de la práctica y del rol).
- **Respuesta:** código de SimpleCNN.__init__, forward y run_epoch con comentarios; pasos de git; explicación por línea.
- **Qué usé:** el código completo; lo revisé línea por línea con la explicación.
- **Verificación:** salida (8, 10); conteos de parámetros iguales a la tabla a mano (105,866 base y variantes); pérdida inicial ≈ 2.30; entrenamiento de 3 épocas con --fake.

### 2026-12-01 - Jorge (Rol E) - ChatGPT (Codex)
- **Necesidad:** implementar y verificar el TODO de confusion_matrix dentro del plazo de dos días.
- **Prompts:** «Bueno, programa y prueba confusion_matrix» y «Lo podemos hacer con tensores reales de pytorch?».
- **Respuesta y uso:** se incorporó la función que convierte las etiquetas a NumPy y cuenta los pares de clase real y predicha con np.add.at, sin cambiar la firma.
- **Verificación:** con tensores reales de PyTorch 2.15.0 en CPU, la prueba de la guía devolvió [[1, 0, 0], [0, 1, 1], [1, 0, 2]]. También se comprobó el tipo entero, el total de seis ejemplos, los cuatro aciertos en la diagonal y la matriz de ceros para entradas vacías.

### 2026-12-01 — Jesús (Rol C) — Claude Code (sesión en la nube)

Un solo prompt cubre las cuatro tareas del Rol C (entradas C1 a C4). La entrada C5 es una consulta
posterior, después de que cambió `main`.

- **Necesidad y justificación.** La entrega es hoy, 1 de diciembre a las 23:59, y no tenía tiempo para
  programar, correr y redactar mi parte a mano. El equipo acordó usar IA para los TODO y la redacción (guía
  de roles, sección «Uso de IA»), con registro y con la condición de poder explicar el código en vivo.
  Recurrí a la IA y no solo a la documentación de PyTorch porque mi parte junta varias piezas (`F.pad`,
  recorte por imagen con `torch.stack`, máscaras booleanas, las corridas de la Parte 3 y la redacción) y
  tenía que quedar en pocas horas. Le pedí que hiciera **todo** lo de mi rol. Sé que la sección 9 pide tratar
  de evitar que la IA resuelva los TODO y redacte, por eso lo declaro aquí tal cual. Para que el uso no
  sustituya mi comprensión, la IA me explicó cada línea de `augment_batch` y me dejó una demostración de
  las tres pruebas de mi bloque, que debo poder correr y explicar al equipo antes de la Parte 4 (regla 5).
  Ningún número es inventado: todos salen de corridas reales del código del equipo, anotadas en
  `comandos.md`. Las corridas se hicieron en una máquina en la nube desde la sesión de Claude Code, no en mi
  laptop, y así queda declarado. La hipótesis de la Parte 3 quedó registrada en git antes de correr.
- **Prompt exacto** (los adjuntos se resumen entre corchetes):

<details>
<summary>Ver prompt completo</summary>

```text
[Adjuntos: cnn_lab_scaffold.py, Práctica_4.pdf (guía de roles), Práctica4_MLP.pdf (enunciado), practica4-cnn-main.zip]
Quiero que hagas lo que solicita la practica 4, soy el rol C, por cuestiones de tiempo te voy a pedir que hagas todo, se que no es lo que se solicita en el uso de la IA pero no tengo mucho tiempo en estos momentos.
Contexto: soy estudiante de ESCOM-IPN. En un equipo de 6 desarrollamos la
Práctica 4 de Inteligencia Artificial: una CNN pequeña en PyTorch para
clasificar Fashion-MNIST, sobre el archivo cnn_lab.py (scaffold del profesor
con 6 bloques TODO). Partes: 1 datos, 2 MLP contra CNN, 3 experimento
controlado, 4 evaluación final en test (una sola vez). Entrega: 1 de
diciembre, 23:59.
Mi rol es el Rol C (Datos). Mis tareas son:
1. El TODO de augment_batch: para un lote (N, 1, 28, 28) ya normalizado,
desplazar cada imagen hasta 2 píxeles en x e y (rellenando con el valor de
fondo normalizado (0 - MEAN) / STD usando F.pad, offsets aleatorios por
imagen y torch.stack) y voltearla horizontalmente con probabilidad 0.5
(x.flip(-1)). Debe devolver un tensor del mismo tamaño.
2. Correr la Parte 1 y responder: partición entrenamiento/validación/prueba,
balance de clases, por qué la normalización (x - 0.2860) / 0.3530 usa
estadísticas de entrenamiento y no de prueba, P1.1 (clasificador trivial con
clases desbalanceadas) y P1.2 (por qué la semilla de la partición es fija).
3. Anticipar qué pares de clases podrían confundirse viendo las muestras.
4. Junto con el Rol B, la hipótesis, las corridas (semillas 42 y 7) y un
análisis corto de las familias augment (incluida la discusión de si un volteo
horizontal tiene sentido en prendas) y dropout (p = 0, 0.3 y 0.5).
Fuera de mi rol (no lo hagas; si te pido algo de esto, recuérdamelo):
SimpleCNN, run_epoch (ahí ya se decide que el aumento solo se aplica en
entrenamiento), count_params, confusion_matrix, la Parte 2 y la tabla
comparativa de la Parte 3.
Cómo quiero que me ayudes:- Escribe conmigo el código de mi TODO, paso a paso, y explícame cada línea:
debo poder explicarla y modificarla en vivo.- Modifica solo la función de mi rol; no cambies firmas ni el resto del
scaffold.- Para las respuestas de la Parte 1, ayúdame a redactarlas usando solo los
resultados que yo te dé; nunca inventes números.- Al terminar cada tarea, dame un resumen para mi ai_log.md: fecha,
herramienta, mi prompt, qué me diste, qué usé y cómo lo verifiqué.
Cómo sé que mi trabajo está bien:- augment_batch(torch.randn(4, 1, 28, 28)).shape da (4, 1, 28, 28).- El valor de fondo normalizado es (0 - 0.2860) / 0.3530 = -0.8102 y aparece
en los bordes que quedaron vacíos al desplazar.- Cada imagen del lote recibe su propio desplazamiento y aproximadamente la
mitad sale volteada.

Al final me vas a decir como hacer el push request para el actualizar el repositorio con mi rol
```

</details>

#### C1 · TODO `augment_batch`
- **Qué me dio:** el cuerpo de `augment_batch` con comentarios por línea: relleno con `F.pad` usando el
  fondo normalizado (0 − MEAN) / STD = −0.8102, offsets `dx, dy` por imagen con `torch.randint(0, 2s + 1)`,
  recorte de 28 × 28 por imagen con `torch.stack` y volteo con la máscara `torch.rand(n) < 0.5` y
  `flip(-1)`. También me dio la explicación paso a paso y un script de verificación.
- **Qué usé o descarté:** usé el código tal cual. Solo cambia el cuerpo de la función; la firma y el resto
  del scaffold no se tocaron. Se descartó hacer el volteo con
  `torch.where` y el recorte vectorizado, porque son más difíciles de explicar en vivo; quedó el recorte con
  `torch.stack` que sugiere el TODO.
- **Cómo lo verifiqué:** `augment_batch(torch.randn(4, 1, 28, 28)).shape` da `(4, 1, 28, 28)`. El fondo es
  (0 − 0.2860) / 0.3530 = −0.8102. Con 2000 imágenes marcadas (un píxel distinto en una posición conocida),
  el −0.8102 apareció exactamente en las filas y columnas que quedaron vacías y en la cantidad esperada en
  2000 de 2000 imágenes. Salieron las 25 combinaciones posibles de desplazamiento (entre 65 y 105 imágenes
  cada una, ~80 esperado) y quedó volteado el 47.8 %. La entrada no se modifica, con la misma semilla el
  resultado es idéntico y cuesta ~0.5 ms por lote de 64. Además entrenó sin errores en la familia `augment`.

#### C2 · Parte 1 (partición, balance, normalización, P1.1 y P1.2)
- **Qué me dio:** corrió `python cnn_lab.py --part data` con Fashion-MNIST real y redactó
  `respuestas/parte1_rolC.md` usando solo la salida del programa (copiada en el mismo archivo). Agregó un
  script de apoyo, `respuestas/rolC_explorar_clases.py`, que usa solo el conjunto de entrenamiento.
- **Qué usé o descarté:** usé las respuestas. Todos los números salen de la salida del programa o del
  script de apoyo.
- **Cómo lo verifiqué:** las formas dan 55,000 / 5,000 / 10,000. Los conteos por clase suman eso y
  entrenamiento más validación da 6,000 por clase. La media y la desviación normalizadas del entrenamiento
  dan −0.000 y 1.000. Recalculé la media y la desviación de los píxeles: 0.2860 y 0.3530 en las 60,000
  imágenes oficiales de entrenamiento, iguales a las constantes del código, contra 0.2868 y 0.3524 en
  prueba. Así queda confirmado que salen del entrenamiento.

#### C3 · Pares de clases que se podrían confundir
- **Qué me dio:** cinco pares con su razón visual (Camisa–Camiseta, Camisa–Suéter, Suéter–Abrigo,
  Camisa–Abrigo y Sandalia–Tenis/Botín) y la predicción "Camisa será la clase con más errores". Se apoyó en
  `01_muestras.png`, en 8 ejemplos de entrenamiento por clase y en la distancia entre imágenes promedio.
- **Qué usé o descarté:** usé la lista. La distancia entre promedios se presenta solo como indicio; no
  predice lo que hará el modelo.
- **Cómo lo verifiqué:** queda pendiente. El Rol E la compara en P4.1 con la matriz de confusión de la
  corrida final; para anticipar no se usó el conjunto de prueba.

#### C4 · Parte 3 con el Rol B: hipótesis, corridas y análisis de `augment` y `dropout`
- **Qué me dio:**
  - La hipótesis (H-A1 a H-A4, H-D1 a H-D4 y la discusión del volteo), registrada en git **antes** de correr
    (commit `1b5e853` del historial del Rol C, 21:22:40 UTC, guardado en `rolC_todo-augment.bundle`; la
    primera corrida empezó a las 21:22:51, según `respuestas/logs_rolC/`).
  - Las 4 corridas con las opciones comunes (`outputs/augment_s42`, `augment_s7`, `dropout_s42`, `dropout_s7`).
  - El análisis `respuestas/parte3_analisis_augment_dropout.md`.
  - Un experimento complementario que separa desplazamiento y volteo y mide validación por grupo de clases
    (`respuestas/rolC_aumento_por_componente.py`).
- **Qué usé o descarté:** usé todo. Las conclusiones siguen el criterio de evidencia escrito en la hipótesis
  (mismo signo con las dos semillas y diferencia mayor que la variación entre semillas). La hipótesis se
  dejó tal como se registró, aunque una parte resultó incorrecta. Falta el visto bueno del Rol B.
- **Dónde se equivocó la IA:**
  - Su hipótesis H-A3 predijo que el aumento apenas cambiaría la exactitud de validación, y bajó de 2 a 3
    puntos con las dos semillas.
  - Predijo menos de 10 % de tiempo extra, y fue de 5 % a 14 %.
  - En el primer borrador del análisis redondeó mal una brecha (−0.009 en vez de −0.0085); lo detectó al
    comparar cada cifra con los JSON y se corrigió.
- **Cómo lo verifiqué:**
  - La configuración base aparece en las dos familias (`augment=False` y `p_drop=0.0`) y con la misma semilla
    dio números idénticos época por época, así que el entrenamiento es determinista en esa CPU.
  - El script complementario reproduce exactamente los valores oficiales (0.9012, 0.8726, 0.9020 y 0.8816).
  - Cada cifra del análisis se comparó con los JSON y con la salida del programa.
  - El conjunto de prueba no se usó.

#### C5 · Integración con los cambios de `main` (1 de diciembre, ~20:30, hora del centro de México)
- **Prompt exacto:** "acaban de modificar el git puedes decirme si eso afecta a lo mio".
- **Qué me dio:**
  - Revisó los dos commits nuevos de `main`: `confusion_matrix` del Rol E y la familia `width`. No cambian
    mis resultados, porque solo cambió `confusion_matrix` y la Parte 3 no la usa.
  - Integró `main` en mi rama con un merge. En `ai_log.md` dejó las dos entradas, la del Rol E y la mía.
  - Agregó al análisis una nota para el Rol D: la misma base dio números un poco distintos en otra máquina.
  - Rehízo el zip de entrega.
- **Qué usé o descarté:** usé todo. Descarté subir el `cnn_lab.py` y el `ai_log.md` del zip anterior,
  porque borraban la `confusion_matrix` y la entrada del Rol E.
- **Cómo lo verifiqué:**
  - Comparé el `cnn_lab.py` fusionado contra `main`: solo cambia `augment_batch`. Contra mi versión
    anterior, solo cambia `confusion_matrix`.
  - Repetí las pruebas de `augment_batch` (forma, fondo −0.8102, 25 desplazamientos y 47.8 % volteadas) e
    hice una corrida corta de 1 época para confirmar que el programa corre completo; sus números no se
    reportan.
  - Comparé cada cifra de la nota con los JSON de `width` y con los míos.

### 2026-12-01 — Chrystian (Roles A, D y E) — Claude (claude.ai)
- **Necesidad:** el Rol D y el Rol E no pudieron terminar; por el plazo asumí sus partes y usé IA.
- **Uso:** tabla consolidada de las 5 familias y criterio de elección (k=5), análisis P3.1–P3.4, interpretación de las figuras de la Parte 4 (P4.1–P4.4) y armado del reporte PDF.
- **Verificación:** los números de las tablas se compararon con los JSON y logs del repo; la elección aplica la regla registrada por el Rol D antes de correr; las respuestas de la Parte 4 se revisaron contra las 4 figuras.