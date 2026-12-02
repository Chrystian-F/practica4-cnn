# Parte 3 · Análisis de las familias `augment` y `dropout` (Roles B + C)

**Hipótesis registrada antes de correr:** `respuestas/parte3_hipotesis_augment_dropout.md`, commit
`1b5e853` del historial del Rol C (21:22:40 UTC; también está en `rolC_todo-augment.bundle`). La primera
corrida empezó a las 21:22:51 UTC. La salida completa de cada corrida, con su hora de inicio y las
exactitudes por época que se citan abajo, está en `respuestas/logs_rolC/`.

**Condiciones:** CNN base, `--epochs 4 --batch-size 64 --lr 1e-3`, datos completos, semillas 42 y 7. Los
comandos exactos y el hardware están en `comandos.md`. Los resultados están en
`outputs/<familia>_s<semilla>/03_ablacion_<familia>.json` y las curvas en el `.png` de la misma carpeta.
Solo se usó validación; el conjunto de prueba no se tocó.

**Cómo leer los JSON.** `val_acc` es la **mejor** exactitud de validación de las 4 épocas. `train_acc` y
`gap` son de la **última** época (`gap = train_acc[4] − val_acc[4]`). Por eso, cuando la mejor época de
validación no es la 4, `train_acc − val_acc` del JSON no coincide con `gap`. En las tablas va también la
exactitud de validación de la época 4, tomada de la salida del programa.

**Reproducibilidad.** La configuración base aparece en las dos familias (`augment=False` y
`p_drop=0.0`). Con la misma semilla dio exactamente los mismos números, época por época, así que el
entrenamiento en esta CPU es determinista. Solo cambian los segundos por época: la misma configuración base
midió 6.36, 6.38, 6.75 y 6.83 s/época en cuatro corridas, así que diferencias de tiempo menores a ~0.5 s
son ruido de medición.

**Criterio de evidencia** (el de la hipótesis): una diferencia cuenta solo si tiene el mismo signo con
las dos semillas y es mayor que la diferencia entre semillas de una misma variante.

## Familia `augment`

Las dos variantes tienen 105,866 parámetros.

| Semilla | Variante | Val acc (mejor época) | Val acc (época 4) | Train acc (época 4) | Brecha | s/época |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 42 | sin aumento | **0.9012** | 0.892 | 0.9123 | +0.0203 | 6.38 |
| 42 | con aumento | 0.8726 | 0.866 | 0.8728 | +0.0070 | 7.25 |
| 7 | sin aumento | **0.9020** | 0.902 | 0.9136 | +0.0116 | 6.83 |
| 7 | con aumento | 0.8816 | 0.882 | 0.8702 | −0.0114 | 7.17 |

**Efecto en validación (con − sin):** −0.0286 con la semilla 42 y −0.0204 con la 7. Tiene el mismo signo
en las dos y es mayor que la variación entre semillas (0.0008 sin aumento, 0.0090 con aumento).
**Es evidencia:** con 4 épocas, el aumento **baja** la exactitud de validación unos 2 a 3 puntos.

| Hipótesis | ¿Se cumplió? | Evidencia |
| --- | --- | --- |
| H-A1 · train acc menor con aumento | Sí | −0.040 (semilla 42) y −0.043 (semilla 7) |
| H-A2 · brecha menor, quizá negativa | Sí | +0.0070 contra +0.0203 y −0.0114 contra +0.0116; negativa con la semilla 7 |
| H-A3 · diferencia en val pequeña, del orden de la variación entre semillas | **No** | Acertamos la dirección, pero la caída fue de 2 a 3 puntos, más del doble de la mayor variación entre semillas |
| H-A4 · mismos parámetros, < 10 % más tiempo | Parcial | Parámetros iguales. Tiempo: +0.34 a +0.87 s/época (+5 % a +14 %), consistente con lo que cuesta `augment_batch` (~0.5 ms por lote × 860 lotes ≈ 0.4 s) más ruido de medición |
| Volteo · conserva la etiqueta en prendas, no aporta en calzado | Sí | Experimento complementario (abajo): sin efecto consistente en prendas; el calzado pierde 0.7 a 1.5 puntos con las dos semillas |

**¿Qué supuesto de H-A3 era incorrecto?** Supusimos que el aumento solo frenaría un poco el ajuste. Pero
en 4 épocas el modelo aumentado sigue lejos de converger: su validación aún sube con la semilla 7 (0.836 →
0.857 → 0.874 → 0.882). Además, parte de las imágenes aumentadas no se parecen a las de validación, como
muestra el experimento complementario de abajo. La teoría que sí se cumple: el aumento es un regularizador
(obliga a la red a ser invariante a desplazamientos y volteos), y regularizar ayuda cuando hay
sobreajuste. Aquí, con una brecha de solo +0.01 a +0.02 en la época 4, había poco sobreajuste que corregir,
así que en 4 épocas el aumento cuesta más de lo que ayuda.

### Experimento complementario: ¿qué parte del aumento baja la exactitud?

Se corrió `python respuestas/rolC_aumento_por_componente.py` con las mismas opciones, solo validación.
Los resultados están en `respuestas/rolC_aumento_por_componente.json`. Las variantes "sin aumento" y
"desplazamiento + volteo" reproducen exactamente las corridas oficiales (0.9012, 0.8726, 0.9020 y
0.8816). Las columnas por grupo son la exactitud de validación del modelo al final de la época 4:

| Semilla | Variante | Val acc (mejor época) | Calzado (1,542) | Torso (1,984) | Otros (1,474) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 42 | sin aumento | **0.9012** | 0.9637 | 0.8085 | 0.9294 |
| 42 | solo desplazamiento | 0.8790 | 0.9520 | 0.7838 | 0.9308 |
| 42 | solo volteo | 0.8916 | 0.9488 | 0.8140 | 0.9308 |
| 42 | desplazamiento + volteo | 0.8726 | 0.9326 | 0.7812 | 0.9098 |
| 7 | sin aumento | **0.9020** | 0.9598 | 0.8226 | 0.9484 |
| 7 | solo desplazamiento | 0.8884 | 0.9572 | 0.7868 | 0.9532 |
| 7 | solo volteo | 0.8984 | 0.9533 | 0.8206 | 0.9457 |
| 7 | desplazamiento + volteo | 0.8816 | 0.9507 | 0.7787 | 0.9478 |

Calzado = Sandalia, Tenis y Botín. Torso = Camiseta, Suéter, Abrigo y Camisa. Otros = Pantalón, Vestido
y Bolso. Entre paréntesis, cuántas imágenes de validación tiene cada grupo.

- **El desplazamiento es el principal responsable.** Solo desplazar baja la validación 2.2 y 1.4 puntos, y
  casi todo el daño cae en las prendas de torso: −2.5 y −3.6 puntos, en las dos semillas. En "otros" no
  hay efecto (+0.1 y +0.5). La explicación probable es que Fashion-MNIST viene centrado y escalado para
  llenar el cuadro: el ~99 % de las prendas de torso llegan a las franjas de 2 px de arriba y de abajo
  (calculado con `rolC_explorar_clases.py`). Un desplazamiento vertical les recorta el cuello o el
  dobladillo, que son justo los detalles que separan a Camisa, Camiseta, Suéter y Abrigo, cuyas imágenes
  promedio ya son casi idénticas. Además, la capa densa (1,568 → 64) tiene un peso distinto para cada
  posición, y aprender a ignorar desplazamientos toma más de 4 épocas.
- **El volteo solo** casi no cambia la exactitud total: −1.0 y −0.4 puntos, del orden de la variación entre
  semillas. Pero baja al **calzado en las dos semillas** (−1.5 y −0.7 puntos, más que la variación entre
  semillas del calzado, 0.4 a 0.5). En torso y en "otros" el signo cambia según la semilla, así que ahí no
  tiene efecto.

### ¿Tiene sentido un volteo horizontal en prendas?

**En principio sí para las prendas, pero en este conjunto no aporta nada, y en el calzado estorba.** Esto
coincide con lo que anticipó la hipótesis:

- **Prendas y bolso.** Son casi simétricos: la asimetría izquierda-derecha de la imagen promedio va de
  0.06 a 0.09 (Pantalón, 0.24). Una prenda volteada es verosímil y de la misma clase, así que el volteo
  conserva la etiqueta. No las perjudicó, pero en 4 épocas tampoco las mejoró.
- **Calzado.** Aparece **siempre con la punta a la izquierda**: su asimetría va de 0.575 a 0.987, y en la
  imagen promedio el talón o la caña quedan a la derecha. Voltearlo crea zapatos apuntando a la derecha que
  no existen en validación ni en prueba. La red reparte su capacidad entre dos orientaciones y el calzado
  pierde de 0.7 a 1.5 puntos.
- **Volteo vertical.** No tendría sentido, porque no hay prendas de cabeza.
- **Propuesta, no probada.** Para aumentar datos en Fashion-MNIST convendría voltear solo las clases que
  no son calzado, o no voltear, desplazar menos (±1 px) y entrenar más épocas, para que la
  regularización tenga sobreajuste que corregir.

## Familia `dropout`

Las tres variantes tienen 105,866 parámetros (Dropout no tiene parámetros).

| Semilla | p | Val acc (mejor época) | Val acc (época 4) | Train acc (época 4) | Brecha | s/época |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.0 | **0.9012** | 0.892 | 0.9123 | +0.0203 | 6.75 |
| 42 | 0.3 | 0.8884 | 0.888 | 0.8898 | +0.0020 | 6.69 |
| 42 | 0.5 | 0.8882 | 0.888 | 0.8693 | −0.0189 | 6.73 |
| 7 | 0.0 | **0.9020** | 0.902 | 0.9136 | +0.0116 | 6.36 |
| 7 | 0.3 | 0.8984 | 0.898 | 0.8899 | −0.0085 | 6.68 |
| 7 | 0.5 | 0.8882 | 0.888 | 0.8672 | −0.0210 | 6.70 |

**Efecto en validación contra p = 0:**

- **p = 0.3:** −0.0128 (semilla 42) y −0.0036 (semilla 7). Tiene el mismo signo, pero con la semilla 7 la
  diferencia es menor que la variación entre semillas de p = 0.3 (0.0100). **No concluyente.**
- **p = 0.5:** −0.0130 y −0.0138. Tiene el mismo signo y es mayor que la variación entre semillas (0.0008
  con p = 0 y 0.0000 con p = 0.5). **Es evidencia** de que p = 0.5 baja la validación ~1.3 puntos en 4
  épocas.

| Hipótesis | ¿Se cumplió? | Evidencia |
| --- | --- | --- |
| H-D1 · train acc baja al subir p | Sí | 0.9123 / 0.9136 → 0.8898 / 0.8899 → 0.8693 / 0.8672 (semilla 42 / 7) |
| H-D2 · brecha baja al subir p, negativa con 0.5 | Sí | +0.0203 / +0.0116 → +0.0020 / −0.0085 → −0.0189 / −0.0210 |
| H-D3 · en 4 épocas solo frena; val igual o algo menor con 0.5 | Sí | Ninguna p supera a p = 0. Con p = 0.3 no es concluyente; con p = 0.5 queda ~1.3 puntos abajo. Con p = 0.3 y 0.5 la validación sigue subiendo o estable en la época 4 (semilla 7, p = 0.3: 0.882 → 0.898) |
| H-D4 · mismos parámetros y tiempo | Sí | 105,866; de 6.68 a 6.73 s/época, dentro del rango de la base (6.36 a 6.83) |

**Por qué.** En modo `train()`, cada lote entrena una subred al azar: con p = 0.5, la mitad de las 64
neuronas ocultas se apagan. Eso agrega ruido al gradiente y reduce la capacidad efectiva mientras se
entrena. El beneficio del Dropout (evitar que las neuronas dependan unas de otras, efecto de "ensamble")
aparece cuando hay sobreajuste, y en 4 épocas casi no lo hay. Con pocas épocas, el Dropout **ralentiza el
aprendizaje más de lo que reduce el sobreajuste**, que es justo la pregunta de la familia.

## Para el Rol D

- **Mejor variante por validación en ambas familias:** la base (sin aumento, p = 0): 0.9012 (semilla 42)
  y 0.9020 (semilla 7). Con aumento y con p = 0.5 queda peor, con evidencia; con p = 0.3 no hay diferencia
  concluyente, y en caso de empate gana la base porque es la más simple.
- **Costo (P3.3):** las cinco variantes tienen los mismos parámetros. El aumento y el Dropout solo
  actúan al entrenar: en inferencia (`eval()`) no hay aumento y el Dropout se apaga, así que en un
  dispositivo de pocos recursos todas cuestan lo mismo. Al entrenar, el aumento suma ~5 % a 14 % de tiempo
  por época.
- **Por qué train puede quedar debajo de val (P3.2):** la exactitud de entrenamiento se mide (1) en modo
  `train()`, con el Dropout activo o con imágenes aumentadas, y (2) promediada durante la época, mientras
  los pesos todavía mejoran. La de validación se mide al final de la época, en modo `eval()`: sin Dropout,
  con la red completa y con imágenes sin alterar. La red que se evalúa en validación es "más fuerte" que
  la que se midió en entrenamiento. Por eso salen brechas negativas con p = 0.5 y con aumento (semilla 7).
- **Si la tabla junta corridas de otra máquina:** la misma base (`c1=16, c2=32`, sin aumento, p = 0)
  dio en validación 0.9012 (semilla 42) y 0.9020 (semilla 7) en estas corridas, y 0.9014 y 0.9026 en
  `outputs/width_s42` y `outputs/width_s7`. Ambas usan torch 2.15.0 con 4 hilos, pero en máquinas
  distintas, y los números se separan desde la época 1 (lo más probable es que sea el redondeo de punto
  flotante, que cambia según la CPU). La diferencia (≤ 0.06 puntos en validación y ≤ 0.2 en la brecha) es
  mucho menor que el error de muestreo de ~0.4 puntos y no cambia ninguna conclusión, pero cada variante
  debe compararse con la base de su misma corrida. Los segundos por época tampoco se comparan entre
  máquinas: la misma base tardó de 6.4 a 6.8 s en estas corridas y 8.3 y 9.6 s en las de `width`. Para el
  costo conviene usar la razón contra la base de la misma corrida.
- **Amenazas a la validez (P3.4):**
  - Solo 4 épocas: los regularizadores suelen necesitar más, y varias curvas seguían subiendo.
  - Solo 2 semillas, que es una estimación pobre de la variación.
  - Un solo conjunto de validación de 5,000 imágenes, con error de muestreo de ~0.4 puntos.
  - `val_acc` es el máximo de 4 épocas, un sesgo optimista leve, igual para todas las variantes.
  - La familia `augment` mezcla desplazamiento y volteo; el complementario los separa.
  - Los tiempos se midieron en una máquina compartida en la nube.
