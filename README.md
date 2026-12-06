# Predicción de resultados de fútbol con Machine Learning

Proyecto del curso **Inteligencia Artificial (2026-II)** — USAT.

Pipeline completo de ML para predecir el resultado de partidos (local / empate / visita):
1. `ML_2_2_0_Analisis_Procesamiento_y_Tratamiento_de_Datos_Futbol.ipynb` — análisis exploratorio, limpieza e ingeniería de variables.
2. `ML_3_0_Entrenamiento_y_Evaluacion_de_Modelos_Futbol.ipynb` — entrenamiento y comparación de modelos (scikit-learn); resultados en `resultados_modelos.csv`.
3. `interfaz_futbol.py` — interfaz en tkinter que usa el modelo ganador (`modelo_ganador.pkl`).

## Ejecutar
```bash
pip install -r requirements.txt
python interfaz_futbol.py
```
> El modelo se guardó con scikit-learn 1.9.1; usa esa versión para cargar `modelo_ganador.pkl`.
