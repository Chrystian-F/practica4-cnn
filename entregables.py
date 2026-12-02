#!/usr/bin/env python3
"""Rol F · lista final de entregables (sección 10) sobre la carpeta del repo.

Uso (desde la raíz del repo):  python entregables.py
No necesita torch. Marca lo que falta; lo que no se puede comprobar solo, lo deja como "revisar a mano".
"""
import json
import re
import sys
from pathlib import Path

raiz = Path.cwd()
FAMILIAS = ["width", "kernel", "bn", "dropout", "augment"]
SEMILLAS = [42, 7]
faltas, a_mano = [], []


def ok(cond, texto, faltante=None):
    print(f"[{'OK   ' if cond else 'FALTA'}] {texto}")
    if not cond:
        faltas.append(faltante or texto)


# 1. Código
cod = (raiz / "cnn_lab.py").read_text(encoding="utf-8") if (raiz / "cnn_lab.py").exists() else ""
ok(bool(cod), "cnn_lab.py existe")
ok("raise NotImplementedError" not in re.sub(r"#.*", "", cod),
   "cnn_lab.py sin raise NotImplementedError (los 6 TODO resueltos)",
   "queda al menos un TODO sin implementar (hoy: revisa augment_batch)")

# 2. Parte 3: 5 familias × 2 semillas = 10 JSON, y todos con --epochs 4
print()
for fam in FAMILIAS:
    for s in SEMILLAS:
        carpeta = raiz / "outputs" / f"{fam}_s{s}"
        js = carpeta / f"03_ablacion_{fam}.json"
        ok(js.exists(), f"outputs/{fam}_s{s}/03_ablacion_{fam}.json", f"falta {fam} con semilla {s}")
        log = carpeta / "log.txt"
        if log.exists():
            eps = set(re.findall(r"época \d+/(\d+)", log.read_text(encoding="utf-8")))
            ok(eps == {"4"}, f"   {fam}_s{s}: log con --epochs 4 (vistos: {sorted(eps) or 'ninguno'})",
               f"{fam}_s{s} no se corrió con --epochs 4")
        elif js.exists():
            a_mano.append(f"outputs/{fam}_s{s} no tiene log.txt: confirma las opciones en comandos.md")

# 3. Partes 1, 2 y 4
print()
base = raiz / "outputs"
ok(any(base.rglob("01_muestras.png")), "Parte 1: 01_muestras.png (con datos reales, no --fake)")
ok(any(base.rglob("02_baselines.json")), "Parte 2: 02_baselines.json (semillas 42 y 7)")
figs = ["04_confusion.png", "04_filtros.png", "04_mapas_activacion.png", "04_errores.png"]
for f in figs:
    ok(any(base.rglob(f)), f"Parte 4: {f}")

# 4. Bitácoras
print()
ai = (raiz / "ai_log.md").read_text(encoding="utf-8") if (raiz / "ai_log.md").exists() else ""
entradas = re.findall(r"^### .*?Rol ([A-F])", ai, re.M)
for r in "ABCDEF":
    ok(r in entradas, f"ai_log.md tiene entrada del Rol {r}", f"ai_log.md sin entrada del Rol {r}")
filas = [l for l in (raiz / "comandos.md").read_text(encoding="utf-8").splitlines()
         if l.startswith("|") and not re.match(r"^\|\s*(Rol|-)", l)] if (raiz / "comandos.md").exists() else []
ok(len(filas) >= 10, f"comandos.md con corridas anotadas ({len(filas)} filas; se esperan ≥ 10 de la Parte 3 + Partes 1, 2 y 4)",
   "comandos.md casi vacío: cada corrida debe anotarse")

# 5. PDF y reflexiones
print()
pdfs = list(raiz.rglob("*.pdf"))
ok(bool(pdfs), "PDF del reporte presente", "falta el PDF del reporte")
for p in pdfs:
    try:
        from pypdf import PdfReader
        n = len(PdfReader(str(p)).pages)
        ok(4 <= n <= 6, f"{p.name}: {n} páginas (deben ser 4 a 6)", f"{p.name} tiene {n} páginas")
    except ImportError:
        a_mano.append(f"{p.name}: cuenta las páginas a mano (4 a 6) o instala pypdf")
a_mano += ["Seis reflexiones individuales (300–500 palabras), una por integrante",
           "Enlace/archivos: todo sube a Teams antes de las 23:59 del 1 de diciembre (lo sube E)",
           "El PDF incluye hipótesis, tabla con parámetros y tiempos, curvas, figuras de la Parte 4, "
           "respuestas, reproducibilidad (A) y hardware (F)"]

print("\nRevisar a mano:")
for x in a_mano:
    print("  -", x)
print(f"\n{len(faltas)} cosas faltan." if faltas else "\nNo falta nada de lo automático.")
sys.exit(1 if faltas else 0)
