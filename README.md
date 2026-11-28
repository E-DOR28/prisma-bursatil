# Prisma bursátil

Tablero de consulta del trabajo de grado *Predicción de tendencias sectoriales en la Bolsa de Valores de Colombia mediante análisis multidimensional de indicadores de contexto local* (Maestría en Ciencia de Datos y Analítica, Universidad EAFIT, 2026).

Muestra el índice diario de intensidad política por sector, las canastas de energía y finanzas, los pronósticos de cada modelo en 2025 y en el primer semestre de 2026, y las métricas de la evaluación. Solo lee resultados precalculados en `datos/`. No ejecuta modelos y no contiene texto de noticias, solo agregados diarios.

No constituye recomendación de inversión.

## Ejecución local

```bash
pip install -r requirements.txt
streamlit run app.py
```
