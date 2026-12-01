# Bitácora de uso de IA

Formato por entrada: fecha, integrante y rol, herramienta, necesidad, prompt exacto, resumen de la respuesta, qué se usó o descartó, cómo se verificó.

### 2026-11-30 — Chrystian (Rol A) — Claude (claude.ai)
- **Necesidad:** plazo de dos días para la práctica; usé IA para escribir los TODO de SimpleCNN y run_epoch.
- **Prompt:** "ayúdame con lo que debo hacer como Rol A" (con el contexto de la práctica y del rol).
- **Respuesta:** código de SimpleCNN.__init__, forward y run_epoch con comentarios; pasos de git; explicación por línea.
- **Qué usé:** el código completo; lo revisé línea por línea con la explicación.
- **Verificación:** salida (8, 10); conteos de parámetros iguales a la tabla a mano (105,866 base y variantes); pérdida inicial ≈ 2.30; entrenamiento de 3 épocas con --fake.

### 2026-12-01 - Jorge (Rol E) - ChatGPT (Codex)
- **Necesidad:** implementar y verificar el TODO de confusion_matrix dentro del plazo de dos días.
- **Prompts:** «Bueno, programa y prueba confusion_matrix» y «Lo podemos hacer con tensores reales de pytorch?».
- **Respuesta y uso:** se incorporó la función que convierte las etiquetas a NumPy y cuenta los pares de clase real y predicha con np.add.at, sin cambiar la firma.
- **Verificación:** con tensores reales de PyTorch 2.15.0 en CPU, la prueba de la guía devolvió [[1, 0, 0], [0, 1, 1], [1, 0, 2]]. También se comprobó el tipo entero, el total de seis ejemplos, los cuatro aciertos en la diagonal y la matriz de ceros para entradas vacías.
