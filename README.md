# Práctica 4 — CNN en Fashion-MNIST

Inteligencia Artificial · ESCOM-IPN · Entrega: 1 de diciembre, 23:59, en Teams.

La guía de roles (qué hace cada quien y en qué orden) está en el documento compartido por el Rol A.

## Instalación

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch torchvision matplotlib numpy
python cnn_lab.py --part data --fake   # prueba rápida, sin descargar datos
```

## Ramas

Cada TODO va en su propia rama; **solo edita tu función**.

| Rol | Rama | Función |
| --- | --- | --- |
| B | `todo-params` | `count_params` |
| C | `todo-augment` | `augment_batch` |
| E | `todo-confusion` | `confusion_matrix` |

```bash
git checkout -b <tu-rama>
# ... editas tu función y la pruebas ...
git add cnn_lab.py
git commit -m "TODO <función> (Rol X)"
git push -u origin <tu-rama>
```

Avisa en el chat al subir tu rama; el Rol A la integra en `main`.

## Reglas

- Cada corrida se anota en `comandos.md` (comando exacto, rol y hardware).
- Opciones comunes: `--batch-size 64 --lr 1e-3`; Parte 3 con `--epochs 4` y semillas 42 y 7.
- Cada resultado va en su propia carpeta: `--out outputs/<familia>_s<semilla>`.
- Nadie corre `--part interpret` salvo el Rol A, una sola vez.
- Cada uso de IA se anota en `ai_log.md`.
