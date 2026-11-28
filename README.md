# Prisma bursátil

Tablero de consulta del trabajo de grado *Predicción de tendencias sectoriales en la Bolsa de Valores de Colombia mediante análisis multidimensional de indicadores de contexto local* (Maestría en Ciencia de Datos y Analítica, Universidad EAFIT, 2026).

Muestra cuánto contenido político hubo en las noticias económicas de cada sector (energía y finanzas), qué titulares lo explican, cómo se movió el precio de cada canasta y qué tan confiable resultó el modelo de pronóstico evaluado en el primer semestre de 2026. Solo lee resultados precalculados en `datos/` (datos hasta el 30 de junio de 2026). No ejecuta modelos. De las noticias publica solo el titular, el medio y la fecha, nunca el texto, que pertenece a cada medio.

No constituye recomendación de inversión.

## Ejecución local

```bash
pip install -r requirements.txt
streamlit run app.py
```
