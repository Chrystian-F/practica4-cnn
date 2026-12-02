#!/usr/bin/env python3
"""Rol F · declaración de hardware para el reporte y para comandos.md.

Uso:  python hardware.py
Imprime el texto de la sección de hardware y la celda lista para pegar en comandos.md.
Los datos salen de TU equipo; revisa que sean los que usaste en tus corridas.
"""
import os
import platform
import sys

import torch


def cpu_modelo() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:           # Linux
            for linea in f:
                if linea.startswith("model name"):
                    return linea.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def ram_gb() -> str:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:           # Linux
            kb = int(next(l for l in f if l.startswith("MemTotal")).split()[1])
        return f"{kb / 1024 / 1024:.1f} GB"
    except (OSError, StopIteration):
        pass
    try:
        import psutil                                                # Windows / macOS
        return f"{psutil.virtual_memory().total / 1024**3:.1f} GB"
    except ImportError:
        return "(instala psutil o escríbela a mano)"


def dispositivo() -> str:
    if torch.cuda.is_available():
        return f"cuda ({torch.cuda.get_device_name(0)})"
    mps = getattr(torch.backends, "mps", None)
    return "mps" if mps is not None and mps.is_available() else "cpu"


cpu, ram, hilos = cpu_modelo(), ram_gb(), torch.get_num_threads()
disp, ver = dispositivo(), torch.__version__
so = f"{platform.system()} {platform.release()}"

print("## Hardware y opciones usadas\n")
print(f"- CPU: {cpu} ({os.cpu_count()} hilos lógicos; PyTorch usa {hilos})")
print(f"- RAM: {ram}")
print(f"- Dispositivo: {disp}")
print(f"- Software: Python {sys.version.split()[0]}, torch {ver}, {so}")
print("- Opciones comunes: --batch-size 64 --lr 1e-3; Parte 3 con --epochs 4; semillas 42 y 7")
print("- Partición: 55,000 / 5,000 / 10,000 (semilla fija 0 en la partición)")
print(f"\nCelda para comandos.md (columna Hardware):\n  {cpu}, {hilos} hilos, {disp}, {ram} RAM, torch {ver}")
