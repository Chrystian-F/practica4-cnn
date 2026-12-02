# Práctica 4 · Redes Neuronales Convolucionales en CPU

Clasificación de prendas de **Fashion-MNIST** con una CNN pequeña en **PyTorch**, entrenada solo en CPU.
Inteligencia Artificial · ESCOM-IPN · Grupo 6CV2.

Comparamos una CNN contra un MLP con casi los mismos parámetros, hicimos un experimento controlado con cinco
familias de variantes (ancho, tamaño de kernel, BatchNorm, dropout y aumento de datos) y evaluamos el modelo
final una sola vez en el conjunto de prueba.

## Resultados principales

| | Resultado |
| --- | --- |
| MLP contra CNN (validación, promedio de 2 semillas) | 0.8752 contra **0.8987** |
| Modelo final | `SimpleCNN(k=5)`, 114,314 parámetros |
| Exactitud de validación (época 5) | 0.908 |
| **Exactitud en prueba** | **0.9033** |
| Clases más confundidas | Camisa → Camiseta, Suéter y Abrigo |

El análisis completo está en [`Reporte_Practica4_CNN.pdf`](Reporte_Practica4_CNN.pdf).

## Estructura del repositorio

| Ruta | Contenido |
| --- | --- |
| `cnn_lab.py` | Código de la práctica: datos, modelos, entrenamiento, evaluación y figuras |
| `Reporte_Practica4_CNN.pdf` | Reporte final |
| `outputs/01_muestras.png` | Parte 1: muestras del conjunto de entrenamiento |
| `outputs/baselines_s42/`, `outputs/baselines_s7/` | Parte 2: MLP contra CNN |
| `outputs/<familia>_s<semilla>/` | Parte 3: resultados y curvas de las 5 familias con las semillas 42 y 7 |
| `outputs/final/` | Parte 4: matriz de confusión, filtros, mapas de activación y errores |
| `respuestas/` | Análisis de apoyo de las Partes 1 y 3 |
| `comandos.md` | Todas las corridas, con el comando exacto y el equipo donde se ejecutaron |
| `ai_log.md` | Registro del uso de IA de cada integrante |
| `verificar_todos.py`, `entregables.py`, `hardware.py` | Pruebas de cordura, lista de entregables e información del equipo |

## Cómo reproducirlo

```bash
python -m venv .venv
source .venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install torch torchvision matplotlib numpy

python cnn_lab.py --part data
python cnn_lab.py --part baselines --epochs 3 --seed 42 --out outputs/baselines_s42
python cnn_lab.py --part ablation --ablation kernel --epochs 4 --seed 42 --out outputs/kernel_s42
python cnn_lab.py --part interpret --epochs 5 --out outputs/final
```

La lista completa de comandos está en `comandos.md`. Para verificar el código sin descargar datos:
`python verificar_todos.py`.

## Equipo

- Bistrain Flores Roberto Ulises
- Delgadillo Díaz Damián
- Flores Bonilla Jesús Eduardo
- Flores Islas Chrystian Fernando
- López Ávila Jorge
- Miranda Ortega Jonathan Eduardo
