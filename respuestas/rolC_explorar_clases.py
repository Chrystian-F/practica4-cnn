#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rol C · apoyo a la Parte 1 (no forma parte del scaffold; no lo modifica).

Usa la misma partición de cnn_lab.py para:
  0. comprobar con qué datos salen MEAN = 0.2860 y STD = 0.3530 (media y desviación
     global de los píxeles de cada conjunto; de validación y prueba solo se leen esos
     dos números, igual que los que ya imprime la Parte 1).
Y SOLO el conjunto de entrenamiento para:
  1. una figura con 8 ejemplos por clase (01_muestras.png solo muestra 16 imágenes
     y no incluye las 10 clases);
  2. la asimetría izquierda-derecha de la imagen promedio de cada clase (sirve para
     discutir si el volteo horizontal tiene sentido);
  3. los pares de clases cuyas imágenes promedio se parecen más (apoyo para
     anticipar confusiones; es solo un indicio, no una predicción del modelo).

Uso (desde la raíz del repo):
    python respuestas/rolC_explorar_clases.py
"""
import sys
from argparse import Namespace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cnn_lab import CLASSES, _denorm, _plt, build_data  # noqa: E402

data = build_data(Namespace(fake=False, data_dir="data", subset=0))
x, y = data["train"]
x01 = _denorm(x)                                       # de vuelta a [0, 1]

# 0) ¿Con qué datos salen MEAN y STD? Solo media y desviación global de píxeles.
xv, xt = _denorm(data["val"][0]), _denorm(data["test"][0])
print("Media y desviación de los píxeles en [0, 1]:")
for nombre, z in [("entrenamiento oficial (60,000)", torch.cat([x01, xv])),
                  ("nuestro entrenamiento (55,000)", x01),
                  ("nuestra validación (5,000)", xv), ("prueba (10,000)", xt)]:
    print(f"  {nombre:<31s} media {z.mean():.4f} | desv. {z.std():.4f}")
del xv, xt                                             # lo demás usa solo entrenamiento

# 1) Figura: 8 ejemplos de entrenamiento por clase
plt = _plt()
fig, axes = plt.subplots(10, 8, figsize=(6.4, 8.6))
for c in range(10):
    idx = (y == c).nonzero().flatten()[:8]
    for j, i in enumerate(idx):
        ax = axes[c, j]
        ax.imshow(x01[i, 0], cmap="gray")
        ax.set_xticks([]); ax.set_yticks([])
        if j == 0:
            ax.set_ylabel(CLASSES[c], fontsize=7, rotation=0, ha="right", va="center")
fig.suptitle("Fashion-MNIST · 8 ejemplos de ENTRENAMIENTO por clase", fontsize=9)
fig.tight_layout()
out = Path(__file__).resolve().parent / "rolC_muestras_por_clase.png"
fig.savefig(out, dpi=130)
plt.close(fig)
print(f"figura → {out}")

# 2) Imagen promedio por clase y su asimetría izquierda-derecha (0 = simétrica)
means = torch.stack([x01[y == c].mean(0)[0] for c in range(10)])       # (10, 28, 28)
fig, axes = plt.subplots(2, 5, figsize=(10, 4.4))
for c, ax in enumerate(axes.ravel()):
    ax.imshow(means[c], cmap="gray")
    ax.set_title(CLASSES[c], fontsize=9)
    ax.axis("off")
fig.suptitle("Imagen promedio por clase (entrenamiento)", fontsize=10)
fig.tight_layout()
out = Path(__file__).resolve().parent / "rolC_promedio_por_clase.png"
fig.savefig(out, dpi=130)
plt.close(fig)
print(f"figura → {out}")

asim = ((means - means.flip(-1)).abs().sum((1, 2)) / means.sum((1, 2))).tolist()
print("\nAsimetría izq-der de la imagen promedio |m - volteo(m)| / |m|:")
for c in sorted(range(10), key=lambda c: asim[c]):
    print(f"  {CLASSES[c]:>9s}: {asim[c]:.3f}")

# Orientación del calzado: la parte alta (talón o caña) ¿queda a la izquierda o a la derecha?
print("\nCalzado · intensidad en la mitad superior de la imagen promedio:")
for c in (5, 7, 9):
    top = means[c, :14]
    print(f"  {CLASSES[c]:>9s}: izquierda {top[:, :14].sum():5.1f} | derecha {top[:, 14:].sum():5.1f}")

# ¿Las prendas llegan al borde? Si una franja de 2 px tiene prenda, desplazar 2 px hacia ese lado la recorta.
img = x01[:, 0] > 0.1                                  # píxeles de prenda
lados = {"izq": img[:, :, :2], "der": img[:, :, -2:], "arriba": img[:, :2, :], "abajo": img[:, -2:, :]}
toca = {k: v.flatten(1).any(1) for k, v in lados.items()}
print("\nImágenes con prenda en la franja de 2 px de cada lado:")
for g, cs in {"torso (Camiseta, Suéter, Abrigo, Camisa)": [0, 2, 4, 6],
              "calzado (Sandalia, Tenis, Botín)": [5, 7, 9],
              "otros (Pantalón, Vestido, Bolso)": [1, 3, 8]}.items():
    m = torch.isin(y, torch.tensor(cs))
    print(f"  {g:<41s} " + "  ".join(f"{k} {t[m].float().mean():5.1%}" for k, t in toca.items()))

# 3) Distancia euclidiana entre imágenes promedio (menor = más parecidas)
d = torch.cdist(means.flatten(1), means.flatten(1))
pares = sorted((d[i, j].item(), i, j) for i in range(10) for j in range(i + 1, 10))
print("\nPares de clases con imágenes promedio más parecidas:")
for dist, i, j in pares[:8]:
    print(f"  {CLASSES[i]:>9s} – {CLASSES[j]:<9s}: {dist:.2f}")
