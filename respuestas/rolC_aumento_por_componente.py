#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rol C · experimento complementario de la familia `augment` (no modifica cnn_lab.py).

La familia oficial aplica desplazamiento y volteo juntos y solo reporta exactitud global.
Aquí se separan los dos componentes y se mide la exactitud de VALIDACIÓN por grupo de
clases, para responder con datos si el volteo horizontal tiene sentido en prendas.
Mismas opciones que la Parte 3: 4 épocas, lote 64, lr 1e-3, semillas 42 y 7.
Nunca usa el conjunto de prueba.

Uso (desde la raíz del repo):
    python respuestas/rolC_aumento_por_componente.py
"""
import json
import sys
from argparse import Namespace
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cnn_lab  # noqa: E402

original = cnn_lab.augment_batch                 # desplazamiento ±2 px + volteo (TODO del Rol C)


def solo_volteo(x):
    return original(x, max_shift=0)              # sin desplazamiento: solo queda el volteo


def solo_desplazamiento(x, s=2):                 # igual que augment_batch, pero sin volteo
    bg = (0.0 - cnn_lab.MEAN) / cnn_lab.STD
    p = F.pad(x, (s, s, s, s), mode="constant", value=bg)
    dx = torch.randint(0, 2 * s + 1, (x.size(0),)).tolist()
    dy = torch.randint(0, 2 * s + 1, (x.size(0),)).tolist()
    return torch.stack([p[i, :, dy[i]:dy[i] + 28, dx[i]:dx[i] + 28] for i in range(x.size(0))])


VARIANTES = {"sin aumento": None, "solo desplazamiento": solo_desplazamiento,
             "solo volteo": solo_volteo, "desplazamiento + volteo": original}
GRUPOS = {"calzado": [5, 7, 9], "torso": [0, 2, 4, 6], "otros": [1, 3, 8]}

data = cnn_lab.build_data(Namespace(fake=False, data_dir="data", subset=0))
device = cnn_lab.get_device()
resultados = []
print(f"{'semilla':>7} | {'variante':<24}| val máx | val final | train final | "
      f"val calzado | val torso | val otros")
for seed in (42, 7):
    for nombre, fn in VARIANTES.items():
        cnn_lab.set_seed(seed)                   # mismo orden que part_ablation
        loaders = cnn_lab.make_loaders(data, 64, seed)
        model = cnn_lab.SimpleCNN()
        cnn_lab.augment_batch = fn or original   # run_epoch busca esta función en cnn_lab
        h = cnn_lab.fit(model, loaders, device, 4, lr=1e-3, augment=fn is not None, verbose=False)
        cnn_lab.augment_batch = original
        pred, real = cnn_lab.predict(model, loaders["val"], device)   # VALIDACIÓN, nunca prueba
        grupos = {}
        for g, clases in GRUPOS.items():
            m = torch.isin(real, torch.tensor(clases))
            grupos[g] = (pred[m] == real[m]).float().mean().item()
        fila = {"semilla": seed, "variante": nombre,
                "val_acc_max": max(h["val_acc"]), "val_acc_final": h["val_acc"][-1],
                "train_acc_final": h["train_acc"][-1],
                "s_por_epoca": sum(h["epoch_time"]) / len(h["epoch_time"]),
                **{f"val_{g}": v for g, v in grupos.items()},
                "val_por_clase": {cnn_lab.CLASSES[c]: (pred[real == c] == c).float().mean().item()
                                  for c in range(10)}}
        resultados.append(fila)
        print(f"{seed:>7} | {nombre:<24}| {fila['val_acc_max']:.4f}  | {fila['val_acc_final']:.4f}    "
              f"| {fila['train_acc_final']:.4f}      | {grupos['calzado']:.4f}      "
              f"| {grupos['torso']:.4f}    | {grupos['otros']:.4f}")

out = Path(__file__).resolve().parent / "rolC_aumento_por_componente.json"
out.write_text(json.dumps(resultados, indent=2, ensure_ascii=False))
print(f"→ {out}")
