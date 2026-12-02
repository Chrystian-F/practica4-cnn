# Parte 3 · Hipótesis de las familias `augment` y `dropout` (Roles B + C)

**Escrita antes de correr la Parte 3.** En el historial de git del Rol C quedó en el commit
`1b5e853` (1 de diciembre, 21:22:40 UTC), y la primera corrida empezó a las 21:22:51 UTC (primera línea
de `respuestas/logs_rolC/augment_s42.log`). Si estos archivos se subieron copiándolos, sin ese historial,
el historial completo está en `rolC_todo-augment.bundle`. Después de las corridas solo se cambió esta nota
de procedencia; las hipótesis quedaron tal como se registraron.
Borrador del Rol C, falta el visto bueno del Rol B; va dirigida al Rol D (paso 3e).

## Condiciones fijas (iguales para todo el equipo)

CNN base (`c1=16, c2=32, k=3`, sin BatchNorm), Adam, `--epochs 4 --batch-size 64 --lr 1e-3`,
datos completos (55,000 de entrenamiento y 5,000 de validación, sin `--subset`), semillas 42 y 7.
Se elige por exactitud de **validación**; el conjunto de prueba no se usa en la Parte 3.

**Criterio de evidencia.** Una diferencia entre variantes cuenta como real solo si
(1) tiene el mismo signo con las dos semillas y (2) es mayor que la diferencia entre semillas de una
misma variante. Como referencia, con 5,000 imágenes de validación y exactitud cercana a 0.90, el error
de muestreo es √(0.9 · 0.1 / 5000) ≈ 0.004, es decir, unos 0.4 puntos porcentuales: diferencias menores
a ~0.5 puntos probablemente son ruido.

## Familia `augment`: sin aumento contra con aumento

Solo cambia `augment`: desplazamiento aleatorio de ±2 px y volteo horizontal con probabilidad 0.5,
aplicados **solo en entrenamiento** (así lo decide `run_epoch`); la validación se mide sin aumento.

- **H-A1 (exactitud de entrenamiento).** Será menor con aumento. La exactitud de entrenamiento se
  mide sobre las imágenes aumentadas, que cambian en cada época; la red no puede ajustarse a la
  posición exacta de los píxeles de cada imagen.
- **H-A2 (brecha train − val).** Será menor con aumento y puede quedar negativa (train < val), porque
  la validación usa imágenes sin alterar.
- **H-A3 (exactitud de validación).** Diferencia pequeña, del orden de la variación entre semillas, con
  tendencia a quedar *ligeramente por debajo* con aumento. En 4 épocas la CNN base todavía sobreajusta
  poco, así que el regularizador frena el ajuste más de lo que ayuda; su beneficio aparecería con más
  épocas.
- **H-A4 (costo).** Mismos parámetros (105,866: el aumento no agrega parámetros) y segundos por época
  apenas mayores (menos de 10 %), por el recorte imagen por imagen en la CPU.

**¿Tiene sentido el volteo horizontal en prendas?** Esperamos que sí para las prendas y el bolso,
y que no aporte nada para el calzado:

- Camiseta, Pantalón, Suéter, Vestido, Abrigo, Camisa y Bolso son casi simétricos de izquierda a
  derecha (la imagen promedio de cada clase cambia poco al voltearla; ver
  `respuestas/rolC_explorar_clases.py`). Una prenda volteada sigue siendo una prenda verosímil de
  la misma clase, así que el volteo conserva la etiqueta y agrega variedad real (bolsillos, cierres o
  estampados del otro lado).
- Sandalia, Tenis y Botín aparecen **siempre con la punta hacia la izquierda**. Voltearlos no cambia
  la clase, pero produce zapatos apuntando a la derecha que no existen en validación ni en prueba: la
  red gasta capacidad en una variación que nunca verá. No esperamos que ayude en estas clases y podría
  perjudicarlas un poco.
- Un volteo **vertical** no tendría sentido: no hay prendas de cabeza en los datos.

Limitación conocida: la familia aplica desplazamiento y volteo juntos, así que no puede separar el
efecto de cada uno, y `part_ablation` no reporta exactitud por clase, así que el efecto en el calzado
no se puede comprobar con estas corridas.

## Familia `dropout`: p = 0, 0.3 y 0.5

Solo cambia `p_drop`, el Dropout que va después de la capa oculta de 64 neuronas del clasificador
(las convoluciones no cambian).

- **H-D1 (exactitud de entrenamiento).** Bajará al subir p (0 > 0.3 > 0.5). En modo `train()` el
  Dropout apaga al azar una fracción p de las 64 neuronas en cada lote, y la exactitud de
  entrenamiento se mide con el Dropout activo.
- **H-D2 (brecha train − val).** Bajará al subir p y con p = 0.5 puede quedar negativa: la validación
  corre en modo `eval()`, donde el Dropout se desactiva y se usa la red completa (en entrenamiento las
  activaciones que sobreviven se escalan por 1/(1 − p), así que en promedio ambas escalas coinciden).
- **H-D3 (exactitud de validación).** En 4 épocas el Dropout sobre todo **frena el aprendizaje** en vez
  de corregir sobreajuste: diferencias del orden de la variación entre semillas, con p = 0.5 tal vez
  un poco por debajo de p = 0. Con una brecha pequeña hay poco sobreajuste que corregir.
- **H-D4 (costo).** Los mismos 105,866 parámetros para las tres variantes (Dropout no tiene
  parámetros) y prácticamente los mismos segundos por época.

## Qué esperamos para la elección del modelo final

Si H-A3 y H-D3 se cumplen, ninguna variante superará a la base por más que la variación entre
semillas. Con la regla del equipo (gana la mejor en validación y los empates se resuelven por costo),
la base sin aumento y con p = 0 sería la candidata de estas dos familias. La decisión final es de los
Roles A y D.
