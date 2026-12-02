# Parte 1 · Exploración de datos (Rol C)

**Comando:** `python cnn_lab.py --part data`, con Fashion-MNIST real y sin `--subset`. El comando
y el hardware están anotados en `comandos.md`. Salida del programa, copiada tal cual (sin las
barras de progreso de la descarga):

```text
Dispositivo: cpu | hilos CPU: 4 | torch 2.15.0+cu132

=== PARTE 1 · Exploración de datos ===
  train: x=(55000, 1, 28, 28)  y=(55000,)  media=-0.000 std=1.000  clases=[5497, 5505, 5512, 5518, 5525, 5510, 5482, 5471, 5503, 5477]
  val  : x=(5000, 1, 28, 28)  y=(5000,)  media=0.004 std=1.003  clases=[503, 495, 488, 482, 475, 490, 518, 529, 497, 523]
  test : x=(10000, 1, 28, 28)  y=(10000,)  media=0.002 std=0.998  clases=[1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000]
  → outputs/01_muestras.png
```

Figuras: `outputs/01_muestras.png` (la del programa) y, como apoyo, `respuestas/rolC_muestras_por_clase.png`
(8 ejemplos de entrenamiento por clase) y `respuestas/rolC_promedio_por_clase.png` (imagen promedio por
clase). Las dos últimas salen de `python respuestas/rolC_explorar_clases.py`, que solo usa el conjunto de
entrenamiento.

## Partición entrenamiento / validación / prueba

Se verificó la partición pedida: **55,000 de entrenamiento, 5,000 de validación y 10,000 de prueba**, todas
de 1 × 28 × 28. `build_data` toma las 60,000 imágenes oficiales de entrenamiento, las permuta con una
semilla fija (`torch.Generator().manual_seed(0)`), aparta las primeras 5,000 para validación y deja las
55,000 restantes para entrenar. Las 10,000 de prueba son el conjunto oficial de prueba y no se mezclan con
las otras dos.

## Balance de clases

| Clase | Entrenamiento | Validación | Prueba | Entren. + valid. |
| --- | ---: | ---: | ---: | ---: |
| Camiseta | 5,497 | 503 | 1,000 | 6,000 |
| Pantalón | 5,505 | 495 | 1,000 | 6,000 |
| Suéter | 5,512 | 488 | 1,000 | 6,000 |
| Vestido | 5,518 | 482 | 1,000 | 6,000 |
| Abrigo | 5,525 | 475 | 1,000 | 6,000 |
| Sandalia | 5,510 | 490 | 1,000 | 6,000 |
| Camisa | 5,482 | 518 | 1,000 | 6,000 |
| Tenis | 5,471 | 529 | 1,000 | 6,000 |
| Bolso | 5,503 | 497 | 1,000 | 6,000 |
| Botín | 5,477 | 523 | 1,000 | 6,000 |

Las clases **están balanceadas**. En entrenamiento cada clase tiene entre 5,471 (Tenis, 9.95 %) y 5,525
(Abrigo, 10.05 %) imágenes. En validación hay entre 475 (Abrigo, 9.50 %) y 529 (Tenis, 10.58 %). En prueba
son exactamente 1,000 por clase. Las pequeñas diferencias en entrenamiento y validación vienen de que la
partición es aleatoria y no estratificada. Entrenamiento más validación da exactamente 6,000 por clase:
el conjunto oficial está perfectamente balanceado y lo único que varía es cómo se repartió.

## Normalización (x − 0.2860) / 0.3530

**¿Con qué datos se calcularon esos números?** Con las **60,000 imágenes oficiales de entrenamiento**,
con los píxeles escalados a [0, 1]. Lo comprobé recalculándolos con `respuestas/rolC_explorar_clases.py`:

| Conjunto (píxeles en [0, 1]) | Media | Desviación |
| --- | ---: | ---: |
| Entrenamiento oficial (60,000) | **0.2860** | **0.3530** |
| Nuestro entrenamiento (55,000) | 0.2859 | 0.3529 |
| Nuestra validación (5,000) | 0.2873 | 0.3542 |
| Prueba (10,000) | 0.2868 | 0.3524 |

Por eso, después de normalizar, nuestro entrenamiento queda con media −0.000 y desviación 1.000, mientras
que validación (0.004 / 1.003) y prueba (0.002 / 0.998) quedan cerca pero no exactas: los números no se
calcularon con ellas. Restar la media y dividir entre la desviación deja las entradas centradas en 0 y con
escala 1, lo que ayuda a que el entrenamiento con Adam sea estable.

**¿Por qué no se calculan con el conjunto de prueba?**

1. **Fuga de información.** La prueba simula datos nuevos que el modelo nunca vio. Si cualquier paso del
   proceso se ajusta con ella, aunque sean solo dos números, la exactitud de prueba deja de ser una
   estimación honesta. Además se rompería la regla de usar la prueba una sola vez.
2. **En la vida real no existen todavía los datos de prueba.** La transformación se fija con el
   entrenamiento y se aplica igual a todo lo que llegue después: validación, prueba o datos reales.
3. **Misma escala que vio la red.** Los pesos se aprendieron para entradas normalizadas con 0.2860 y
   0.3530. Si la prueba se normalizara con su propia media (0.2868) y desviación (0.3524), el mismo píxel
   se convertiría en un número distinto del que vio la red al entrenar. Aquí la diferencia sería pequeña,
   pero el procedimiento sería incorrecto. El código lo hace bien: `load_tensors` aplica las mismas
   constantes a todos los conjuntos.

**Matiz.** Las constantes salen de las 60,000 imágenes oficiales, que incluyen nuestras 5,000 de
validación. Es una fuga mínima hacia validación (solo dos números globales) y su efecto es despreciable:
con solo nuestras 55,000 de entrenamiento saldrían 0.2859 y 0.3529, una diferencia de 0.0001.

## P1.1 · Clasificador trivial con clases desbalanceadas

Si el 90 % de las imágenes fueran de una sola clase, un clasificador trivial que **siempre** responde esa
clase obtendría **90 % de exactitud** sin mirar la imagen. Por eso, con clases desbalanceadas, la
exactitud sola engaña. Habría que ver la exactitud por clase o la matriz de confusión, usar una métrica
balanceada (exactitud balanceada, F1 por clase) y partir de forma estratificada.

**No es el caso aquí.** La clase mayoritaria de nuestro entrenamiento es Abrigo, con 5,525 de 55,000
(10.05 %). Un clasificador que siempre dijera "Abrigo" lograría 10.05 % en entrenamiento, 9.50 % en
validación (475 de 5,000; ahí Abrigo resulta ser la clase *menos* frecuente) y 10.00 % en prueba. El piso
de comparación es entonces ≈ 10 % (azar entre 10 clases), y la exactitud sí es una métrica informativa
en este problema.

## P1.2 · ¿Por qué la semilla de la partición es fija?

- **Comparaciones justas.** Todas las corridas, de todos los modelos y de los seis integrantes, se evalúan
  con las mismas 5,000 imágenes de validación y entrenan con las mismas 55,000. Así, la diferencia entre
  dos variantes de la Parte 3 se debe al factor que se cambió y no a que a una le tocó una validación más
  fácil. En un experimento controlado, los datos también son una condición que debe quedar fija.
- **La semilla de la partición está separada de `--seed`.** El código usa su propio generador con semilla 0,
  así que cambiar `--seed 42` por `--seed 7` cambia la inicialización y el orden de los lotes, pero no la
  partición. La variación entre semillas que reportamos mide la aleatoriedad del entrenamiento, no la de la
  partición.
- **Evita fuga de información entre corridas.** Si la partición cambiara en cada corrida, imágenes que
  sirvieron de validación en una corrida serían de entrenamiento en otra. Elegir el mejor modelo entre
  esas corridas sería decidir con datos que algunos modelos ya vieron, y la validación dejaría de ser una
  estimación independiente.
- **Reproducibilidad.** El Rol F, el profesor o cualquiera puede repetir los comandos de `comandos.md` y
  obtener la misma partición. Los conteos por clase de arriba salen idénticos cada vez que se corre la
  Parte 1.

## Pares de clases que anticipo que se confundirán (para el Rol E, P4.1)

Lo anticipo con `outputs/01_muestras.png`, que solo trae 16 imágenes y no incluye Sandalia, Bolso ni
Botín, y con las dos figuras de apoyo. Como indicio numérico uso la distancia euclidiana entre las
imágenes promedio de cada clase (menor = más parecidas). Es solo un indicio a nivel de píxel, no una
predicción del modelo.

| # | Par | Por qué lo anticipo | Distancia entre promedios |
| --- | --- | --- | ---: |
| 1 | **Camisa ↔ Camiseta** | Mismo torso. Muchas camisas son de manga corta y lo que las distingue (cuello, botones) ocupa pocos píxeles a 28 × 28. | 3.74 |
| 2 | **Camisa ↔ Suéter** | Manga larga y misma silueta. En `01_muestras.png`, dos "Camisa" lisas de manga ancha parecen suéteres. | 2.64 |
| 3 | **Suéter ↔ Abrigo** | Son el par de promedios más parecido. La diferencia (cierre o botones al frente) es una línea delgada. | 2.49 |
| 4 | **Camisa ↔ Abrigo** | Ambos con abertura y botones al frente. La "Camisa" estampada de `01_muestras.png` se parece al tercer "Abrigo". | 3.03 |
| 5 | **Sandalia ↔ Tenis** (y **Tenis ↔ Botín**) | Calzado de perfil bajo con la misma orientación. Hay sandalias cerradas con correas anchas y tenis de bota alta que se parecen a un botín. | 3.83 |

También posibles, aunque menos: **Vestido ↔ Camisa** (en `01_muestras.png` hay una "Camisa" sin mangas que
parece vestido) y **Sandalia ↔ Botín** (sandalias de tacón con correa al tobillo). Espero que **Pantalón** y
**Bolso** sean las clases más fáciles, por su silueta única. Predicción concreta para P4.1: **Camisa será la
clase con más errores**, porque se traslapa con tres clases a la vez (Camiseta, Suéter y Abrigo). En
`01_muestras.png`, las seis imágenes etiquetadas "Camisa" se ven muy distintas entre sí.
