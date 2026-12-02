# Comandos ejecutados

| Rol | Comando exacto | Hardware (CPU / GPU, hilos) | Notas |
| --- | --- | --- | --- |
| C | `python cnn_lab.py --part data` | Nube (Claude Code): Intel Xeon 2.10 GHz, 4 vCPU, 15 GB RAM, sin GPU · 4 hilos · torch 2.15.0, Python 3.13 | Parte 1 con datos reales. Corrido por Claude Code a petición del Rol C. Salida en `respuestas/parte1_rolC.md` |
| C | `python respuestas/rolC_explorar_clases.py` | Igual que arriba | Apoyo a la Parte 1 (solo entrenamiento): figuras `respuestas/rolC_*.png` |
| C (B + C) | `python cnn_lab.py --part ablation --ablation augment --epochs 4 --batch-size 64 --lr 1e-3 --seed 42 --out outputs/augment_s42` | Igual que arriba | Parte 3, familia augment, semilla 42 |
| C (B + C) | `python cnn_lab.py --part ablation --ablation augment --epochs 4 --batch-size 64 --lr 1e-3 --seed 7 --out outputs/augment_s7` | Igual que arriba | Parte 3, familia augment, semilla 7 |
| C (B + C) | `python cnn_lab.py --part ablation --ablation dropout --epochs 4 --batch-size 64 --lr 1e-3 --seed 42 --out outputs/dropout_s42` | Igual que arriba | Parte 3, familia dropout, semilla 42 |
| C (B + C) | `python cnn_lab.py --part ablation --ablation dropout --epochs 4 --batch-size 64 --lr 1e-3 --seed 7 --out outputs/dropout_s7` | Igual que arriba | Parte 3, familia dropout, semilla 7 |
| C | `python respuestas/rolC_aumento_por_componente.py` | Igual que arriba | Complementario de augment (solo validación): separa desplazamiento y volteo |
| C | — | — | La salida completa de las corridas del Rol C, con hora de inicio, está en `respuestas/logs_rolC/` |
