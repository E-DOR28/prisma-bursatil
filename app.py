"""Dashboard de consulta (A4.3): índice político, canastas, pronósticos y métricas de la evaluación.

Solo visualiza archivos precalculados en datos/ (ver exportar_datos.py). No ejecuta modelos ni inferencia.
Ejecutar: streamlit run app.py
"""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

D = Path(__file__).resolve().parent / "datos"
SECTOR = {"energia": "Energía", "finanzas": "Finanzas"}
BLOQUE = {"entrena": "Entrenamiento (2022–2024)", "valida": "Validación (2025)", "prueba": "Prueba (1S-2026)"}
# Paleta categórica de referencia, en orden fijo; cada modelo conserva su color en todas las vistas.
COLORES = {"Real": "#0b0b0b", "Híbrido con índice político": "#2a78d6", "Híbrido sin índice político": "#eb6834",
           "Caminata aleatoria": "#1baf7a", "ARIMA": "#eda100", "LSTM sola con índice político": "#e87ba4", "XGBoost plano": "#008300",
           "XGBoost solo con controles": "#6250d6", "Media de 2025": "#e34948"}
CLAVE = {"hibrido_con_I": "Híbrido con índice político", "hibrido_sin_I": "Híbrido sin índice político",
         "caminata": "Caminata aleatoria", "arima": "ARIMA", "lstm_con_I": "LSTM sola con índice político", "xgboost_plano": "XGBoost plano",
         "solo_macros": "XGBoost solo con controles", "media_2025": "Media de 2025", "media_entrena": "Media de entrenamiento",
         "lstm_sin_I": "LSTM sola sin índice político"}
VARIANTES = {"": "Principal", "_sin_ee": "Sin El Espectador", "_pesos_fijos": "Pesos fijos por medio",
             "_pesos_fijos_sin_ee": "Pesos fijos sin El Espectador", "_mediana": "Umbral en la mediana"}

st.set_page_config(page_title="Contexto político y BVC", layout="wide")


@st.cache_data
def leer(nombre):
    return pd.read_parquet(D / f"{nombre}.parquet")


def escala_color(nombres):
    return alt.Scale(domain=list(nombres), range=[COLORES[n] for n in nombres])


def num(v, d=4):
    return "—" if pd.isna(v) else f"{v:.{d}f}".replace(".", ",")


st.title("Contexto político en noticias y sectores de la BVC")
st.caption("Prototipo de consulta del trabajo de grado. Muestra resultados precalculados; no ejecuta modelos. "
           "No constituye recomendación de inversión.")

pest = st.tabs(["Índice político", "Pronósticos", "Métricas de prueba", "Estrategia direccional", "Contribución de las entradas", "Acerca de"])

# ---------------- Índice político
with pest[0]:
    ind = leer("indices")
    c1, c2, c3 = st.columns(3)
    sectores = c1.multiselect("Sector", list(SECTOR), default=list(SECTOR), format_func=SECTOR.get)
    variante = c2.selectbox("Variante del índice", list(VARIANTES), format_func=VARIANTES.get)
    ventana = c3.slider("Media móvil (días hábiles)", 1, 60, 20)
    largo = pd.concat([pd.DataFrame({"fecha": ind.fecha, "Sector": SECTOR[s],
                                     "Índice": ind[f"I_{s}{variante}"].rolling(ventana, min_periods=ventana).mean()})
                       for s in sectores]).dropna()
    if largo.empty:
        st.info("Elija al menos un sector.")
    else:
        cortes = pd.DataFrame({"fecha": pd.to_datetime(["2025-01-01", "2026-01-01"])})
        lineas = alt.Chart(largo).mark_line(strokeWidth=2).encode(
            x=alt.X("fecha:T", title=None, axis=alt.Axis(format="%Y-%m")),
            y=alt.Y("Índice:Q", title=f"Índice político (media móvil de {ventana} días)"),
            color=alt.Color("Sector:N", scale=alt.Scale(domain=["Energía", "Finanzas"], range=["#2a78d6", "#eb6834"]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("fecha:T", title="Fecha"), "Sector:N", alt.Tooltip("Índice:Q", format=".3f")])
        reglas = alt.Chart(cortes).mark_rule(strokeDash=[4, 4], color="#52514e").encode(x="fecha:T")
        st.altair_chart((lineas + reglas).properties(height=380), width="stretch")
    st.caption("Valores positivos: más intensidad política que la media 2022–2024 de cada medio. Las líneas punteadas "
               "separan entrenamiento, validación y prueba. Correlación diaria entre sectores (índice principal): 0,969.")

# ---------------- Pronósticos
with pest[1]:
    pred = leer("predicciones").replace({"modelo": {"LSTM sola": "LSTM sola con índice político"}})
    c1, c2, c3 = st.columns(3)
    s = c1.selectbox("Sector", list(SECTOR), format_func=SECTOR.get, key="p_s")
    h = c2.selectbox("Horizonte (días hábiles)", [5, 20], index=1)
    bloque = c3.selectbox("Bloque", ["prueba", "valida"], format_func=BLOQUE.get)
    disponibles = [n for n in COLORES if n != "Real"]
    elegidos = st.multiselect("Modelos", disponibles, default=["Híbrido con índice político", "Caminata aleatoria", "Media de 2025"])
    if bloque == "valida":
        st.warning("En 2025 los modelos con XGBoost se entrenaron con estos mismos datos: su ajuste aquí no es evidencia de capacidad predictiva.")
    g = pred[(pred.sector == s) & (pred.h == h) & (pred.bloque == bloque)]
    real = g.drop_duplicates("fecha")[["fecha", "real"]].rename(columns={"real": "valor"}).assign(Serie="Real")
    modelos = g[g.modelo.isin(elegidos)][["fecha", "prediccion", "modelo"]].rename(columns={"prediccion": "valor", "modelo": "Serie"})
    datos = pd.concat([real, modelos])
    orden = ["Real"] + [n for n in disponibles if n in elegidos]
    graf = alt.Chart(datos).mark_line(strokeWidth=2).encode(
        x=alt.X("fecha:T", title="Fecha de origen t", axis=alt.Axis(format="%Y-%m")),
        y=alt.Y("valor:Q", title=f"Retorno logarítmico a {h} días", axis=alt.Axis(format="%")),
        color=alt.Color("Serie:N", scale=escala_color(orden), sort=orden, legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("fecha:T", title="Origen"), "Serie:N", alt.Tooltip("valor:Q", title="Retorno", format=".2%")])
    st.altair_chart(graf.properties(height=380), width="stretch")
    st.caption("Cada punto es el retorno de la canasta entre el cierre de t y el de t+h, y su pronóstico hecho con información hasta t.")

    can = leer("canastas")
    st.subheader("Canasta del sector (base 100 = 3 de enero de 2022)")
    st.altair_chart(alt.Chart(can).mark_line(strokeWidth=2, color="#2a78d6" if s == "energia" else "#eb6834").encode(
        x=alt.X("fecha:T", title=None, axis=alt.Axis(format="%Y-%m")), y=alt.Y(f"p_{s}:Q", title="Índice de precio (retorno total)"),
        tooltip=[alt.Tooltip("fecha:T", title="Fecha"), alt.Tooltip(f"p_{s}:Q", title="Nivel", format=".1f")]).properties(height=260),
        width="stretch")

# ---------------- Métricas de prueba
with pest[2]:
    met = leer("metricas")
    c1, c2, c3 = st.columns(3)
    s = c1.selectbox("Sector", list(SECTOR), format_func=SECTOR.get, key="m_s")
    h = c2.selectbox("Horizonte (días hábiles)", [5, 20], index=1, key="m_h")
    sub = c3.radio("Orígenes", ["todos", "limpios"], horizontal=True,
                   format_func=lambda x: "Todos" if x == "todos" else "Sin precio obsoleto")
    t = met[(met.sector == s) & (met.h == h) & (met.subconjunto == sub) & met.modelo.isin(CLAVE)].copy()
    t["Modelo"] = t.modelo.map(CLAVE)
    t = t.sort_values("rmse")
    tabla = pd.DataFrame({"Modelo": t.Modelo, "RMSE": t.rmse.map(num), "MAE": t.mae.map(num), "Precisión direccional": t["dir"].map(lambda v: num(v, 2)),
                          "Orígenes": t.n.astype(int)})
    if sub == "todos":
        tabla["RMSE / caminata (IC 95 %)"] = [f"{num(a, 2)} a {num(b, 2)}" for a, b in zip(t.ratio_rw_ic_lo, t.ratio_rw_ic_hi)]
    st.dataframe(tabla, hide_index=True, width="stretch")
    st.subheader("Diebold–Mariano: híbrido con índice político frente a cada referencia")
    dm = leer("diebold_mariano")
    dm = dm[(dm.sector == s) & (dm.h == h)].copy()
    st.dataframe(pd.DataFrame({"Referencia": dm.referencia.map(CLAVE), "Estadístico (HLN)": dm.dm_hln.map(lambda v: num(v, 2)),
                               "Valor p": dm.p_valor.map(lambda v: num(v, 3))}), hide_index=True, width="stretch")
    st.caption("Estadístico positivo: el híbrido tiene menor error cuadrático. Valores p nominales; con 36 contrastes y unos "
               "cinco periodos independientes a 20 días, un valor p de 0,03 no resiste una corrección por comparaciones múltiples.")

# ---------------- Estrategia direccional
with pest[3]:
    sh = leer("sharpe")
    sh = sh[sh.modelo != "caminata"].copy()
    sh["Caso"] = sh.sector.map(SECTOR) + ", h=" + sh.h.astype(str)
    sh["Modelo"] = sh.modelo.map(CLAVE)
    st.dataframe(pd.DataFrame({"Caso": sh.Caso, "Modelo": sh.Modelo, "Sharpe bruto": sh.sharpe_bruto.map(lambda v: num(v, 2)),
                               "Sharpe con 29,75 pb": sh.sharpe_neto_29_75pb.map(lambda v: num(v, 2)),
                               "Comprar y mantener": sh.sharpe_comprar_mantener.map(lambda v: num(v, 2)),
                               "Exposición media": sh.exposicion_media.map(lambda v: num(v, 2))}), hide_index=True, width="stretch")
    st.caption("Posición larga si el pronóstico es positivo y efectivo si no; cartera en tramos de 1/h, ejecutada al cierre de t+1. "
               "117 días del primer semestre de 2026, tasa libre de riesgo 0.")

# ---------------- Contribución
with pest[4]:
    shp = leer("shap")
    c1, c2 = st.columns(2)
    s = c1.selectbox("Sector", list(SECTOR), format_func=SECTOR.get, key="s_s")
    h = c2.selectbox("Horizonte (días hábiles)", [5, 20], index=1, key="s_h")
    fila = shp[(shp.sector == s) & (shp.h == h) & shp.nivel.str.startswith("bloques")].iloc[0]
    nombres = {"logret": "Ventana de retornos", "I": "Ventana del índice político", "dlog_trm_z": "TRM",
               "dlog_tasa_banrep_z": "Tasa BanRep", "dlog_brent_spot_z": "Brent", "dlog_sp500_z": "S&P 500"}
    barras = pd.DataFrame({"Entrada": list(nombres.values()), "Contribución": [fila[k] for k in nombres]})
    st.altair_chart(alt.Chart(barras).mark_bar(color="#2a78d6", cornerRadiusEnd=4).encode(
        x=alt.X("Contribución:Q", title="Valor de Shapley absoluto medio"), y=alt.Y("Entrada:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
        tooltip=["Entrada:N", alt.Tooltip("Contribución:Q", format=".5f")]).properties(height=260), width="stretch")
    st.caption("Shapley exacto por bloques sobre el modelo completo, en los orígenes de 1S-2026. Mide cuánto mueve cada entrada "
               "la predicción, no si la mejora.")

# ---------------- Acerca de
with pest[5]:
    st.markdown("""
**Qué muestra.** Un índice diario de intensidad política construido con 105.471 notas de La República, Portafolio y
El Espectador (2022–2026), clasificadas con BETO, y los pronósticos de un modelo híbrido LSTM→XGBoost para las canastas de
energía (Ecopetrol, Mineros, Terpel) y finanzas (Cibest, Aval, Sura) a 5 y 20 días hábiles.

**Cómo se evaluó.** La LSTM se entrenó con 2022–2024, XGBoost con 2025 y la prueba sobre el primer semestre de 2026 se hizo una
sola vez, con modelos congelados.

**Resultado principal.** Solo en energía a 20 días el híbrido supera a la caminata aleatoria, y cerca de dos tercios de esa
mejora se explica por el nivel medio de retorno aprendido en 2025. En finanzas el modelo predice peor que la caminata.

**Limitaciones.** Pocos periodos independientes en la prueba, segunda etapa entrenada con un solo año, clasificador sin
actualización después de 2024. Detalle en el documento del trabajo de grado.
""")
