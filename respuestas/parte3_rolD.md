# Parte 3 · Experimento controlado — consolidado de las 5 familias (Rol D)

**Responsable:** Rol D. Lo completó el Rol A (Chrystian) porque el integrante original no pudo terminar; las hipótesis
son las que el Rol D registró antes de las corridas (`Recopilacion_Hipotesis_Practica4_RolD.pdf`).

**Condiciones comunes:** `--epochs 4 --batch-size 64 --lr 1e-3`, datos completos, semillas 42 y 7, un solo factor
cambia por familia. Solo se usó validación (5,000 imágenes); el conjunto de prueba no se tocó en esta parte.

| Familia | Pareja | Equipo donde se corrió |
| --- | --- | --- |
| width, bn, kernel | A + E (width); bn y kernel corridas por A | Laptop de Chrystian (CPU, 4 hilos, torch 2.15.0+cpu) |
| augment, dropout | B + C | Nube (Intel Xeon 2.10 GHz, 4 vCPU, torch 2.15.0) |

**Cómo leer la tabla.** `Val acc` es la **mejor** de las 4 épocas (así la guarda el programa). La brecha es
train − val de la **época 4**. La configuración base (16, 32, k = 3, sin BN, sin dropout, sin aumento) aparece en
cada familia: en la laptop dio 0.9014 / 0.9026 y en la nube 0.9012 / 0.9020, es decir, el cambio de máquina mueve
la exactitud en milésimas. Los segundos por época no se comparan entre máquinas, y en la laptop variaron con la
carga del equipo (la misma base midió entre 8.3 y 13.5 s/época), así que para el costo usamos parámetros y
multiplicaciones por imagen.

## Tabla consolidada

| Familia | Variante | Parámetros | Mult./imagen | Val acc s42 | Val acc s7 | Promedio | Dif. entre semillas | Brecha s42 / s7 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| width | (8, 16) | 52,138 | 0.33 M | 0.8894 | 0.8936 | 0.8915 | 0.0042 | +0.0131 / +0.0051 |
| width | (16, 32) base | 105,866 | 1.12 M | 0.9014 | 0.9026 | 0.9020 | 0.0012 | +0.0223 / +0.0096 |
| width | (32, 64) | 220,234 | 4.04 M | 0.9100 | 0.9080 | 0.9090 | 0.0020 | +0.0227 / +0.0157 |
| kernel | k = 5 | 114,314 | 2.92 M | 0.9020 | 0.9070 | 0.9045 | 0.0050 | +0.0165 / +0.0083 |
| bn | con BatchNorm | 105,914 | 1.12 M | 0.9020 | 0.9058 | 0.9039 | 0.0038 | +0.0259 / +0.0144 |
| dropout | p = 0.3 | 105,866 | 1.12 M | 0.8884 | 0.8984 | 0.8934 | 0.0100 | +0.0020 / −0.0085 |
| dropout | p = 0.5 | 105,866 | 1.12 M | 0.8882 | 0.8882 | 0.8882 | 0.0000 | −0.0189 / −0.0210 |
| augment | con aumento | 105,866 | 1.12 M | 0.8726 | 0.8816 | 0.8771 | 0.0090 | +0.0070 / −0.0114 |

Multiplicaciones por imagen = conv1 + conv2 + las dos capas lineales (por ejemplo, base: 112,896 + 903,168 +
100,352 + 640 = 1,117,056). Los resultados completos están en `outputs/<familia>_s<semilla>/`.

**Criterio de evidencia** (registrado por el Rol D antes de correr): una diferencia entre variantes cuenta solo si
es mayor que la variación entre semillas; si no, es empate y se decide por costo. No se combinan variantes de
familias distintas.

## P3.1 · ¿Se cumplieron las hipótesis?

| Hipótesis | ¿Se cumplió? | Evidencia |
| --- | --- | --- |
| H1 · más filtros mejoran la validación, con más costo y quizá más sobreajuste | **Sí** | 0.8915 → 0.9020 → 0.9090, con el mismo orden en las dos semillas. Costo: 2× parámetros y 3.6× multiplicaciones de la base a (32, 64). La brecha crece con el ancho en ambas semillas (s7: +0.005 → +0.010 → +0.016). |
| H2 · 5×5 mejora la validación, pero quizá no compensa el costo | **Parcial** | +0.0025 en promedio (s42: +0.0006; s7: +0.0044). Mismo signo, pero menor que la variación entre semillas de k = 5 (0.0050): no es evidencia concluyente. Cuesta +8 % de parámetros y 2.6× multiplicaciones. |
| H3 · BatchNorm estabiliza y acelera, quizá mejora la validación y reduce la brecha | **Parcial** | Sí acelera: en la época 1 la validación sube de 0.865 a 0.888 (s42) y de 0.861 a 0.879 (s7). La mejora final (+0.0019) es menor que la variación entre semillas. La brecha **no** baja: sube de +0.0223 a +0.0259 y de +0.0096 a +0.0144. |
| H4 · p = 0.3 reduce el sobreajuste y mejora la generalización; p = 0.5 regulariza de más | **Parcial** | La brecha sí baja (de +0.02 a casi 0 con p = 0.3 y a −0.02 con p = 0.5), pero la validación **baja** con los dos valores (−0.8 y −1.3 puntos). p = 0.5 regulariza de más, como se esperaba. |
| H5 · el aumento mejora la validación; el volteo no sirve para todas las prendas | **No** (la parte del volteo, sí) | La validación baja 2.9 y 2.0 puntos en las dos semillas, más que la variación entre semillas. El análisis del Rol C muestra que el volteo perjudica al calzado (`respuestas/parte3_analisis_augment_dropout.md`). |

**¿Qué supuesto falló?** Que en 4 épocas hubiera suficiente sobreajuste para que la regularización ayudara. La
brecha de la base es de apenas +0.01 a +0.02, así que dropout y aumento quitaron capacidad de ajuste sin tener
mucho sobreajuste que corregir. Además, con aumento el modelo aún no converge en 4 épocas (su validación seguía
subiendo). En H3 supusimos que BN funciona como regularizador; aquí actuó sobre todo como acelerador.

## P3.2 · ¿Por qué con dropout o aumento la exactitud de entrenamiento puede quedar debajo de la de validación?

Porque no se miden en las mismas condiciones. La de entrenamiento se calcula en modo `train()`: con dropout
activo (parte de las neuronas apagadas) o sobre imágenes desplazadas y volteadas, que son más difíciles, y se
promedia durante toda la época, con pesos que todavía están mejorando. La de validación se calcula en modo
`eval()`: sin dropout, con imágenes limpias y con los pesos del final de la época. Se ve en la tabla: brecha de
−0.019 y −0.021 con p = 0.5, y de −0.011 con aumento (semilla 7).

## P3.3 · ¿Qué variante recomendaríamos para un dispositivo de pocos recursos?

**width (8, 16)**: 52,138 parámetros (la mitad de la base) y 0.33 M multiplicaciones por imagen (0.30× la base),
a cambio de perder 1.05 puntos de validación (0.8915 contra 0.9020). La diferencia es mayor que la variación
entre semillas, así que la pérdida es real, pero pequeña frente al ahorro. Si ese punto importa, la base
(16, 32) es el siguiente escalón. No recomendaríamos (32, 64) ni k = 5 para ese caso: ganan menos de un punto y
cuestan 3.6× y 2.6× más operaciones.

## P3.4 · Amenazas a la validez

- **Pocas épocas (4).** Algunas variantes no habían convergido (aumento, dropout); con más épocas el orden podría cambiar.
- **Dos semillas.** Bastan para ver el signo, pero no para estimar bien la variación; varias diferencias quedaron dentro del ruido.
- **Un solo conjunto de validación (5,000 imágenes).** Su error de muestreo es de unos ±0.4 puntos con exactitud de 0.90.
- **Selección optimista.** `val_acc` es la mejor de 4 épocas, y elegimos la mejor de 8 variantes con el mismo conjunto de validación, así que la exactitud de la ganadora está sesgada hacia arriba; por eso la de prueba puede salir menor.
- **Dos máquinas.** La misma configuración dio milésimas distintas en la laptop y en la nube, y los tiempos medidos en la laptop variaron con su carga. Por eso el costo se comparó con parámetros y multiplicaciones, no con segundos.

## Configuración elegida para la Parte 4

**`SimpleCNN(k=5)`.** La mejor validación promedio fue width (32, 64) con 0.9090, pero su ventaja sobre k = 5
(0.9045) es de 0.0045, menor que la variación entre semillas de k = 5 (0.0050). Según el criterio registrado,
eso es un empate y se decide por costo: k = 5 usa 114,314 parámetros y 2.92 M multiplicaciones por imagen,
contra 220,234 y 4.04 M de (32, 64). BatchNorm (0.9039) quedó a 0.0051 de la mejor, fuera del empate. No se
combinaron variantes de familias distintas, y la decisión se tomó sin mirar el conjunto de prueba.
