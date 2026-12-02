#!/usr/bin/env python3
"""Rol F · pruebas de cordura de los 6 TODO de cnn_lab.py (sobre main integrado).

Uso (desde la carpeta del repo, donde está cnn_lab.py):
    python verificar_todos.py
No usa el conjunto de prueba ni descarga datos (usa tensores aleatorios y make_fake).
"""
import inspect
import math
import re
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import cnn_lab as lab

RESULTADOS = []  # (rol, nombre, ok, detalle)


def prueba(rol, nombre):
    """Decorador: corre la prueba y registra OK / FALLA sin detener las demás."""
    def deco(fn):
        try:
            detalle = fn() or ""
            RESULTADOS.append((rol, nombre, True, detalle))
        except NotImplementedError:
            RESULTADOS.append((rol, nombre, False, "TODO sin implementar (NotImplementedError)"))
        except AssertionError as e:
            RESULTADOS.append((rol, nombre, False, str(e)))
        except Exception as e:  # cualquier otro error también es una falla que hay que avisar
            RESULTADOS.append((rol, nombre, False, f"{type(e).__name__}: {e}"))
            traceback.print_exc()
        return fn
    return deco


# ───────────────────────── Rol A: SimpleCNN y run_epoch ─────────────────────────
@prueba("A", "SimpleCNN()(randn(8,1,28,28)).shape == [8, 10]")
def _():
    out = lab.SimpleCNN()(torch.randn(8, 1, 28, 28))
    assert out.shape == torch.Size([8, 10]), f"salió {tuple(out.shape)}"


@prueba("A", "features[0] es nn.Conv2d y existen features/classifier")
def _():
    m = lab.SimpleCNN()
    assert isinstance(m.features, nn.Sequential) and isinstance(m.classifier, nn.Sequential)
    assert isinstance(m.features[0], nn.Conv2d), f"features[0] es {type(m.features[0]).__name__}"


@prueba("A", "use_bn=True: BatchNorm2d y conv sin bias")
def _():
    m = lab.SimpleCNN(use_bn=True)
    convs = [l for l in m.features if isinstance(l, nn.Conv2d)]
    bns = [l for l in m.features if isinstance(l, nn.BatchNorm2d)]
    assert len(bns) == 2, f"BatchNorm2d: {len(bns)} (esperado 2)"
    assert all(c.bias is None for c in convs), "las convoluciones con BN deben tener bias=False"


@prueba("A", "pérdida inicial ≈ ln(10) = 2.30")
def _():
    torch.manual_seed(0)
    m = lab.SimpleCNN().eval()
    x, y = torch.randn(256, 1, 28, 28), torch.randint(0, 10, (256,))
    with torch.no_grad():
        loss = F.cross_entropy(m(x), y).item()
    assert abs(loss - math.log(10)) < 0.3, f"pérdida inicial {loss:.3f}"
    return f"{loss:.3f}"


@prueba("A", "run_epoch entrena (1 época con --fake, 2000 imágenes): la pérdida baja")
def _():
    lab.set_seed(0)
    x, y = lab.make_fake(2000, seed=1)
    data = {"train": (x, y), "val": (x[:500], y[:500]), "test": (x[:10], y[:10])}
    loaders = lab.make_loaders(data, 64, 0)
    m = lab.SimpleCNN()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    l0, _a = lab.run_epoch(m, loaders["val"], torch.device("cpu"))
    for _ in range(2):
        lab.run_epoch(m, loaders["train"], torch.device("cpu"), opt)
    l1, a1 = lab.run_epoch(m, loaders["val"], torch.device("cpu"))
    assert l1 < l0, f"la pérdida de validación no bajó ({l0:.3f} → {l1:.3f})"
    return f"val loss {l0:.3f} → {l1:.3f}, acc {a1:.3f}"


@prueba("A", "run_epoch: model.train() al entrenar y eval() al evaluar (BN/Dropout)")
def _():
    m = lab.SimpleCNN(use_bn=True, p_drop=0.5)
    x, y = lab.make_fake(128, seed=1)
    loader = lab.make_loaders({"train": (x, y), "val": (x, y), "test": (x, y)}, 64, 0)
    lab.run_epoch(m, loader["val"], torch.device("cpu"))
    assert not m.training, "tras evaluar el modelo debe quedar en eval()"
    opt = torch.optim.Adam(m.parameters())
    lab.run_epoch(m, loader["train"], torch.device("cpu"), opt)
    assert m.training, "tras entrenar el modelo debe quedar en train()"


# ───────────────────────── Rol B: count_params ─────────────────────────
ESPERADOS = [
    ("MLP()", lambda: lab.MLP(), 109_386),
    ("SimpleCNN() base", lambda: lab.SimpleCNN(), 105_866),
    ("SimpleCNN(use_bn=True)", lambda: lab.SimpleCNN(use_bn=True), 105_914),
    ("SimpleCNN(c1=8, c2=16)", lambda: lab.SimpleCNN(c1=8, c2=16), 52_138),
    ("SimpleCNN(c1=32, c2=64)", lambda: lab.SimpleCNN(c1=32, c2=64), 220_234),
    ("SimpleCNN(k=5)", lambda: lab.SimpleCNN(k=5), 114_314),
]
for _nombre, _fab, _esp in ESPERADOS:
    def _t(nombre=_nombre, fab=_fab, esp=_esp):
        got = lab.count_params(fab())
        assert got == esp, f"salió {got:,}, esperado {esp:,}"
        return f"{got:,}"
    prueba("B", f"count_params({_nombre}) == {_esp:,}")(_t)


@prueba("B", "count_params no cuenta los buffers de BatchNorm")
def _():
    m = lab.SimpleCNN(use_bn=True)
    n_buffers = sum(b.numel() for b in m.buffers())
    assert n_buffers > 0
    assert lab.count_params(m) == sum(p.numel() for p in m.parameters()), "debe contar solo parameters()"


@prueba("B", "count_params respeta requires_grad=False")
def _():
    m = lab.MLP()
    for p in m.net[1].parameters():
        p.requires_grad = False
    got = lab.count_params(m)
    assert got == 109_386 - (784 * 128 + 128), f"salió {got:,}"


# ───────────────────────── Rol C: augment_batch ─────────────────────────
BG = (0 - lab.MEAN) / lab.STD  # -0.8102


@prueba("C", "augment_batch conserva la forma (4,1,28,28)")
def _():
    out = lab.augment_batch(torch.randn(4, 1, 28, 28))
    assert tuple(out.shape) == (4, 1, 28, 28), f"salió {tuple(out.shape)}"


@prueba("C", f"el fondo de relleno vale (0-MEAN)/STD = {BG:.4f}")
def _():
    x = torch.full((256, 1, 28, 28), 5.0)
    out = lab.augment_batch(x)
    es_imagen = torch.isclose(out, torch.tensor(5.0))
    es_fondo = torch.isclose(out, torch.tensor(BG), atol=1e-4)
    assert es_fondo.any(), f"no aparece el fondo {BG:.4f} en los bordes vacíos"
    assert (es_imagen | es_fondo).all(), "aparecen valores que no son ni imagen ni fondo (¿relleno con 0?)"


@prueba("C", "cada imagen recibe su propio desplazamiento (≤ 2 px)")
def _():
    n = 600
    x = torch.full((n, 1, 28, 28), BG)
    x[:, :, 14, 14] = 10.0                      # un píxel brillante en el centro
    out = lab.augment_batch(x)
    pos = set()
    for img in out[:, 0]:
        yy, xx = divmod(int(img.argmax()), 28)
        pos.add((yy, xx))
        assert abs(yy - 14) <= 2, f"desplazamiento vertical {yy - 14}"
        assert abs(xx - 14) <= 3, f"desplazamiento horizontal {xx - 14} (con volteo ≤ 3)"
    assert len(pos) > 5, f"solo {len(pos)} posiciones distintas: ¿mismo offset para todo el lote?"
    return f"{len(pos)} posiciones distintas"


@prueba("C", "volteo horizontal en ≈ 50 % de las imágenes")
def _():
    n = 2000
    x = torch.arange(28.0).view(1, 1, 1, 28).expand(n, 1, 28, 28).clone()
    out = lab.augment_batch(x, max_shift=0)      # sin desplazamiento: solo volteo (si falla con max_shift=0, avisa a C)
    volteadas = (out[:, 0, 0, 0] != 0).float().mean().item()
    assert 0.40 < volteadas < 0.60, f"volteadas: {volteadas:.2%}"
    return f"{volteadas:.1%} volteadas"


# ───────────────────────── Rol E: confusion_matrix ─────────────────────────
@prueba("E", "y_true=[0,1,1,2,2,2], y_pred=[0,1,2,2,2,0] → [[1,0,0],[0,1,1],[1,0,2]]")
def _():
    yt = torch.tensor([0, 1, 1, 2, 2, 2])
    yp = torch.tensor([0, 1, 2, 2, 2, 0])
    cm = lab.confusion_matrix(yt, yp, n_classes=3)
    assert cm.tolist() == [[1, 0, 0], [0, 1, 1], [1, 0, 2]], f"salió {cm.tolist()}"


@prueba("E", "dtype entero, forma (10,10) por defecto y suma = nº de ejemplos")
def _():
    yt = torch.randint(0, 10, (500,))
    yp = torch.randint(0, 10, (500,))
    cm = lab.confusion_matrix(yt, yp)
    assert np.issubdtype(cm.dtype, np.integer), f"dtype {cm.dtype}"
    assert cm.shape == (10, 10) and cm.sum() == 500, f"forma {cm.shape}, suma {cm.sum()}"


@prueba("E", "diagonal / total == exactitud calculada directamente")
def _():
    yt = torch.randint(0, 10, (1000,))
    yp = torch.where(torch.rand(1000) < 0.7, yt, torch.randint(0, 10, (1000,)))
    cm = lab.confusion_matrix(yt, yp)
    assert abs(np.trace(cm) / cm.sum() - (yt == yp).float().mean().item()) < 1e-6


@prueba("E", "usa np.add.at y no recorre los ejemplos con un ciclo")
def _():
    src = inspect.getsource(lab.confusion_matrix)
    assert "np.add.at" in src, "no usa np.add.at"
    assert not re.search(r"^\s*for\s", src, re.M), "contiene un ciclo for"


# ───────────────────────── Metodología (Regla 4) ─────────────────────────
@prueba("Todos", "el conjunto de prueba solo se usa en part_interpret")
def _():
    codigo = Path(lab.__file__).read_text(encoding="utf-8")
    partes = re.split(r"^def ", codigo, flags=re.M)
    donde = [p.split("(")[0] for p in partes if 'loaders["test"]' in p]
    assert donde == ["part_interpret"], f'loaders["test"] aparece en: {donde}'


@prueba("Todos", "ya no queda ningún raise NotImplementedError")
def _():
    codigo = Path(lab.__file__).read_text(encoding="utf-8")
    quedan = [i + 1 for i, l in enumerate(codigo.splitlines())
              if "raise NotImplementedError" in l and not l.lstrip().startswith("#")]
    assert not quedan, f"líneas con raise NotImplementedError: {quedan}"


if __name__ == "__main__":
    ancho = max(len(n) for _, n, _, _ in RESULTADOS)
    print(f"\ntorch {torch.__version__} | cnn_lab: {lab.__file__}\n")
    for rol, nombre, ok, detalle in RESULTADOS:
        marca = "OK   " if ok else "FALLA"
        print(f"[{marca}] Rol {rol:<5} {nombre:<{ancho}}  {detalle}")
    fallas = [r for r in RESULTADOS if not r[2]]
    print(f"\n{len(RESULTADOS) - len(fallas)}/{len(RESULTADOS)} pruebas pasaron.")
    if fallas:
        print("Avisa a cada autor de su falla (solo explícasela; no reescribas su función):")
        for rol, nombre, _, detalle in fallas:
            print(f"  - Rol {rol}: {nombre} → {detalle}")
    sys.exit(1 if fallas else 0)
