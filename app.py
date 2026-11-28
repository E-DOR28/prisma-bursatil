"""Prisma bursátil: tablero de consulta pública del trabajo de grado (A4.3).

Muestra el contexto político de las noticias por sector (índice diario y titulares), el precio de las canastas y la
evaluación del modelo. Solo lee archivos precalculados en datos/; no ejecuta modelos ni inferencia.
Ejecutar: streamlit run app.py
"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

D = Path(__file__).resolve().parent / "datos"
SECTOR = {"energia": "Energía", "finanzas": "Finanzas"}
CANASTA = {"energia": "Ecopetrol, Mineros y Terpel (Ecopetrol pesa el 96 %)",
           "finanzas": "acciones preferenciales de Cibest, Aval y Sura"}
MEDIO = {"larepublica": "La República", "portafolio": "Portafolio", "elespectador": "El Espectador"}
HORIZONTE = {20: "Un mes (20 días hábiles)", 5: "Una semana (5 días hábiles)"}
MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
AZUL, GRIS, VERDE, NARANJA = "#2a78d6", "#52514e", "#1baf7a", "#eb6834"
CLAVE = {"hibrido_con_I": "Híbrido con índice político", "hibrido_sin_I": "Híbrido sin índice político",
         "caminata": "Caminata aleatoria", "arima": "ARIMA", "lstm_con_I": "LSTM sola con índice político",
         "xgboost_plano": "XGBoost plano", "solo_macros": "XGBoost solo con controles", "media_2025": "Media de 2025",
         "media_entrena": "Media de entrenamiento", "lstm_sin_I": "LSTM sola sin índice político"}
VARIANTES = {"": "Principal", "_sin_ee": "Sin El Espectador", "_pesos_fijos": "Pesos fijos por medio",
             "_pesos_fijos_sin_ee": "Pesos fijos sin El Espectador", "_mediana": "Umbral en la mediana"}
CONCLUSION = {  # resultado de la evaluación única (capítulo 7 de la tesis)
    ("energia", 5): ("info", "Ningún modelo se distinguió de suponer que el precio no cambia."),
    ("energia", 20): ("warning", "El modelo le ganó a «no cambia nada», pero la ventaja viene sobre todo de que la "
                                 "tendencia alcista de 2025 continuó en 2026, y no es estadísticamente robusta."),
    ("finanzas", 5): ("info", "Ningún modelo se distinguió de suponer que el precio no cambia."),
    ("finanzas", 20): ("error", "El modelo predijo peor que suponer que el precio no cambia: aprendió la subida de 2025 "
                                "y en 2026 esa tendencia se rompió."),
}

st.set_page_config(page_title="Prisma bursátil", layout="wide")
LOCALE = {"time": {"dateTime": "%A, %e de %B de %Y, %X", "date": "%d/%m/%Y", "time": "%H:%M:%S", "periods": ["a. m.", "p. m."],
                   "days": ["domingo", "lunes", "martes", "miércoles", "jueves", "viernes", "sábado"],
                   "shortDays": ["dom", "lun", "mar", "mié", "jue", "vie", "sáb"],
                   "months": ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre",
                              "octubre", "noviembre", "diciembre"],
                   "shortMonths": ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]},
          "number": {"decimal": ",", "thousands": ".", "grouping": [3], "currency": ["$", ""]}}


def grafico(chart, **kw):
    """Muestra un gráfico de Altair con fechas y números en español."""
    return st.altair_chart(chart.configure(locale=LOCALE), **kw)


@st.cache_data
def leer(nombre):
    return pd.read_parquet(D / f"{nombre}.parquet")


def num(v, d=2):
    return "—" if pd.isna(v) else f"{v:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def etiqueta_semana(lunes):
    viernes = lunes + pd.Timedelta(days=4)
    return f"{lunes.day} {MESES[lunes.month - 1]} – {viernes.day} {MESES[viernes.month - 1]} {viernes.year}"


def lunes_de(fecha):
    fecha = pd.Timestamp(fecha)
    return (fecha - pd.Timedelta(days=fecha.weekday())).normalize()


def lectura(que, como, concluye):
    c1, c2, c3 = st.columns(3)
    for col, titulo, texto in ((c1, "Qué ves", que), (c2, "Cómo se lee", como), (c3, "Qué se concluye", concluye)):
        with col.container(border=True):
            st.markdown(f"**{titulo}**  \n{texto}")


# ---------------- Encabezado y controles por pestaña
st.markdown(
    "<style>.block-container{padding-top:2.5rem;max-width:1100px}"
    ".bl-stat{border-left:2px solid rgba(128,128,128,.35);padding:2px 0 2px 16px}"
    ".bl-num{font-size:2.2rem;font-weight:600;line-height:1.1;margin:0}"
    ".bl-txt{font-size:.92rem;opacity:.75;margin:.4rem 0 0}</style>", unsafe_allow_html=True)
st.caption("Prisma bursátil · contexto político en las noticias y acciones de la Bolsa de Valores de Colombia")


def elegir(clave_comun, clave, opciones, nombres, defecto, plazo=False):
    """Control compacto que recuerda la elección al cambiar de pestaña."""
    st.session_state.setdefault(clave_comun, defecto)
    st.session_state[clave] = st.session_state[clave_comun]
    return st.segmented_control("Plazo" if plazo else "Sector", opciones, format_func=nombres.get, key=clave,
                                required=True, label_visibility="collapsed",
                                on_change=lambda: st.session_state.update({clave_comun: st.session_state[clave]}))


def controles(pestana, con_plazo):
    c1, c2, c3 = st.columns([2, 4, 3] if con_plazo else [2, 7, 0.01])
    with c1:
        s = elegir("sector", f"sector_{pestana}", list(SECTOR), SECTOR, "energia")
    c2.caption(f"{CANASTA[s][0].upper()}{CANASTA[s][1:]}")
    h = None
    if con_plazo:
        with c3:
            h = elegir("plazo", f"plazo_{pestana}", list(HORIZONTE), {20: "A un mes", 5: "A una semana"}, 20, plazo=True)
    return s, h


pest = st.tabs(["Panorama", "Explorar el historial", "¿Qué tan confiable es el modelo?", "Cómo funciona"])
MESES_L = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
           "noviembre", "diciembre"]


def stat(col, cifra, texto):
    col.markdown(f"<div class='bl-stat'><div style='font-size:2rem;font-weight:600;line-height:1.1'>{cifra}</div>"
                 f"<div style='font-size:.9rem;opacity:.7;margin-top:.35rem'>{texto}</div></div>", unsafe_allow_html=True)


def signo(v, d=1):
    return f"{'+' if v >= 0 else '−'}{num(abs(v), d)}"


def titulares(tit, s, desde, hasta, n=5):
    top = tit[(tit.sector == s) & (tit.fecha >= desde) & (tit.fecha <= hasta)]
    top = top.sort_values("aporte", ascending=False).drop_duplicates("titulo").head(n)
    if top.empty:
        st.info("Esa semana ninguna nota subió el contenido político por encima de lo habitual.")
    for r in top.itertuples():
        st.markdown(f"<div style='padding:.55rem 0;border-bottom:1px solid #ececec'>{r.titulo}<br>"
                    f"<span style='color:#8a8a8a;font-size:.8rem'>{MEDIO[r.medio]} · {r.fecha.day} "
                    f"{MESES[r.fecha.month - 1]} {r.fecha.year}</span></div>", unsafe_allow_html=True)


# ---------------- Panorama
with pest[0]:
    ind, can, tit = leer("indices"), leer("canastas"), leer("titulares")
    c1, c2 = st.columns([3, 2])
    with c1:
        s = elegir("sector", "sector_panorama", list(SECTOR), SECTOR, "energia")
    ultima = ind.fecha.max()
    c2.markdown(f"<div style='text-align:right;color:#8a8a8a;font-size:.85rem;padding-top:.45rem'>Datos al "
                f"{ultima.day} de {MESES_L[ultima.month - 1]} de {ultima.year}</div>", unsafe_allow_html=True)
    semana = lunes_de(ultima)
    nivel = ind.loc[ind.fecha >= semana, f"I_{s}"].mean()
    estado = "por encima de lo habitual" if nivel > 0.02 else "por debajo de lo habitual" if nivel < -0.02 else "cerca de lo habitual"
    st.markdown(f"## {SECTOR[s]}: semana con política {estado}")
    st.caption(f"{CANASTA[s][0].upper()}{CANASTA[s][1:]}")
    precio = can.set_index("fecha")[f"p_{s}"]
    sem = precio.iloc[-1] / precio[precio.index < semana].iloc[-1] - 1
    mes = precio.iloc[-1] / precio.iloc[-22] - 1
    st.write("")
    k1, k2, k3 = st.columns(3, gap="large")
    stat(k1, f"{signo(100 * nivel)} pts", "contenido político frente a lo habitual esta semana")
    stat(k2, f"{signo(100 * sem)} %", "variación del precio de la canasta esta semana")
    stat(k3, f"{signo(100 * mes)} %", "variación del precio en el último mes")
    st.write("")
    desde = ultima - pd.DateOffset(months=3)
    reciente = ind[ind.fecha >= desde].assign(indice=ind[f"I_{s}"].rolling(5, min_periods=1).mean())
    dom = alt.Scale(domain=[desde.isoformat(), ultima.isoformat()])
    marca = alt.Chart(pd.DataFrame({"ini": [semana], "fin": [ultima]})).mark_rect(color=NARANJA, opacity=0.2).encode(
        x=alt.X("ini:T", scale=dom), x2="fin:T")
    xr = alt.X("fecha:T", title=None, scale=dom, axis=alt.Axis(format="%d %b"))
    st.markdown("**Últimos 3 meses** · intensidad política (más arriba = más política que lo habitual)")
    grafico(alt.layer(marca, alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(strokeDash=[4, 4], color=GRIS).encode(y="y:Q"),
                              alt.Chart(reciente).mark_line(strokeWidth=2, color=AZUL).encode(
                                  x=xr, y=alt.Y("indice:Q", title=None),
                                  tooltip=[alt.Tooltip("fecha:T", title="Fecha", format="%d %b %Y"),
                                           alt.Tooltip("indice:Q", title="Índice", format=".3f")])).properties(height=170),
                    width="stretch")
    st.markdown("**Precio de la canasta**")
    grafico(alt.layer(marca, alt.Chart(can[can.fecha >= desde]).mark_line(strokeWidth=2, color=GRIS).encode(
        x=xr, y=alt.Y(f"p_{s}:Q", title=None, scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("fecha:T", title="Fecha", format="%d %b %Y"), alt.Tooltip(f"p_{s}:Q", title="Precio", format=".1f")])
    ).properties(height=130), width="stretch")
    st.markdown("#### Lo que movió la conversación política esta semana")
    titulares(tit, s, semana, ultima)
    st.write("")
    st.caption("Este tablero describe el contexto político de las noticias; no pronostica el precio ni es una "
               "recomendación de inversión. Ver «¿Qué tan confiable es el modelo?». Se muestran solo titulares; el texto "
               "pertenece a cada medio.")

# ---------------- Explorar el historial
with pest[1]:
    s, _ = controles("noticias", False)
    ind, can, tit = leer("indices"), leer("canastas"), leer("titulares")
    st.caption("Elige un periodo y una semana —con un clic en la línea, la barra o un atajo— para ver sus titulares.")

    fmin, fmax = ind.fecha.min().date(), ind.fecha.max().date()
    rango = st.slider("Periodo", min_value=fmin, max_value=fmax, value=(fmin, fmax), format="MM/YYYY")
    with st.expander("Opciones avanzadas del índice"):
        a1, a2 = st.columns(2)
        ventana = a1.select_slider("Suavizado de la línea", options=[1, 5, 20, 60], value=5,
                                   format_func=lambda v: {1: "Diario", 5: "Semanal", 20: "Mensual", 60: "Trimestral"}[v])
        variante = a2.selectbox("Variante del índice", list(VARIANTES), format_func=VARIANTES.get,
                                help="Formas alternativas de construir el índice que se usaron para comprobar la robustez.")
    ini, fin = pd.Timestamp(rango[0]), pd.Timestamp(rango[1])
    diario = ind[(ind.fecha >= ini) & (ind.fecha <= fin)][["fecha", f"I_{s}{variante}"]].rename(columns={f"I_{s}{variante}": "indice"})
    serie = diario.assign(indice=ind[f"I_{s}{variante}"].rolling(ventana, min_periods=1).mean().loc[diario.index])
    precio = can[(can.fecha >= ini) & (can.fecha <= fin)][["fecha", f"p_{s}"]].rename(columns={f"p_{s}": "precio"})

    # semanas disponibles y semana elegida (sincronizada entre clic, barra y picos)
    semanal = diario.assign(lunes=diario.fecha.map(lunes_de)).groupby("lunes").indice.mean()
    semanas = list(semanal.index)
    picos = list(semanal.sort_values(ascending=False).index[:5])
    if st.session_state.get("semana") not in semanas:
        st.session_state.semana = picos[0]

    def al_hacer_clic():
        try:
            v = st.session_state.clic_indice.selection["dia"][0]["fecha"]
        except (AttributeError, KeyError, IndexError, TypeError):
            return
        lunes = lunes_de(pd.to_datetime(v, unit="ms") if isinstance(v, (int, float)) else pd.to_datetime(v))
        if lunes in semanas:
            st.session_state.semana = lunes
            st.session_state.pico = None

    def al_elegir_pico():
        if st.session_state.get("pico") is not None:
            st.session_state.semana = st.session_state.pico

    def al_mover_barra():
        st.session_state.pico = None

    st.pills("Atajo: semanas con más noticias políticas del periodo", picos, format_func=etiqueta_semana,
             key="pico", on_change=al_elegir_pico)
    semana = st.select_slider("Semana (arrastra para recorrer)", options=semanas,
                              format_func=etiqueta_semana, key="semana", on_change=al_mover_barra)
    banda = pd.DataFrame({"ini": [semana], "fin": [semana + pd.Timedelta(days=6)]})

    x = alt.X("fecha:T", title=None, axis=alt.Axis(format="%b %Y"), scale=alt.Scale(domain=[ini.isoformat(), fin.isoformat()]))
    dominio = alt.Scale(domain=[ini.isoformat(), fin.isoformat()])
    sombra = alt.layer(alt.Chart(banda).mark_rect(color=NARANJA, opacity=0.25).encode(x=alt.X("ini:T", scale=dominio), x2="fin:T"),
                       alt.Chart(banda).mark_rule(color=NARANJA, strokeWidth=2).encode(x=alt.X("ini:T", scale=dominio)))
    sel = alt.selection_point(name="dia", fields=["fecha"], nearest=True, on="click", empty=False)
    base = alt.Chart(serie).encode(x=x)
    linea = base.mark_line(strokeWidth=2, color=AZUL).encode(y=alt.Y("indice:Q", title="Intensidad política"))
    blanco = base.mark_point(size=150, opacity=0, cursor="pointer").encode(
        y="indice:Q",
        tooltip=[alt.Tooltip("fecha:T", title="Fecha", format="%d %b %Y"), alt.Tooltip("indice:Q", title="Índice", format=".3f"),
                 alt.Tooltip("ayuda:N", title=" ")]).transform_calculate(ayuda="'Haz clic para ver las noticias de esta semana'").add_params(sel)
    cero = alt.Chart(pd.DataFrame({"y": [0], "t": ["Lo habitual (2022–2024)"]})).mark_rule(strokeDash=[4, 4], color=GRIS).encode(
        y="y:Q", tooltip=alt.Tooltip("t:N", title=" "))
    st.markdown("**Intensidad política de las noticias** · más arriba = más política que lo habitual · la marca naranja "
                "es la semana elegida · haz clic en la línea para elegir otra")
    grafico(alt.layer(sombra, cero, linea, blanco).properties(height=250), width="stretch",
                    on_select=al_hacer_clic, selection_mode="dia", key="clic_indice")
    st.markdown(f"**Precio de la canasta de {SECTOR[s].lower()}** · base 100 = enero de 2022")
    grafico(alt.layer(sombra, alt.Chart(precio).mark_line(strokeWidth=2, color=GRIS).encode(
        x=x, y=alt.Y("precio:Q", title="Precio (base 100)", scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("fecha:T", title="Fecha", format="%d %b %Y"), alt.Tooltip("precio:Q", title="Precio", format=".1f")])).properties(height=180),
        width="stretch")

    # resumen y titulares de la semana elegida
    st.subheader(f"Semana del {etiqueta_semana(semana)}")
    en_semana = (ind.fecha >= semana) & (ind.fecha < semana + pd.Timedelta(days=7))
    nivel = ind.loc[en_semana, f"I_{s}"].mean()
    antes = can.loc[can.fecha < semana, f"p_{s}"]
    durante = can.loc[(can.fecha >= semana) & (can.fecha < semana + pd.Timedelta(days=7)), f"p_{s}"]
    cambio = durante.iloc[-1] / antes.iloc[-1] - 1 if len(antes) and len(durante) else np.nan
    m1, m2 = st.columns(2)
    m1.metric("Contenido político frente a lo habitual", f"{'+' if nivel >= 0 else ''}{num(100 * nivel, 1)} puntos",
              help="Diferencia entre el contenido político de esa semana y el promedio de 2022–2024 de cada medio, "
                   "en puntos porcentuales.")
    m2.metric("Variación del precio de la canasta esa semana", f"{'+' if cambio >= 0 else ''}{num(100 * cambio, 1)} %")
    st.markdown("**Titulares que más subieron el contenido político esa semana**")
    titulares(tit, s, semana, semana + pd.Timedelta(days=6))
    st.caption("Estos titulares explican por qué subió el índice político, no por qué se movió el precio: que coincidan "
               "en la misma semana no significa que uno cause el otro. Se muestra solo el titular; el texto pertenece a "
               "cada medio.")
    lectura("Arriba, cuánta noticia política hubo en los tres medios, ponderada por su relación con el sector. Abajo, el "
            "precio del sector en el mismo periodo.",
            "La línea punteada es lo habitual en 2022–2024. Un valor de 0,05 significa que el contenido político estuvo "
            "unos 5 puntos porcentuales por encima de lo habitual.",
            "Los picos políticos no anticipan de forma clara los movimientos del precio, y energía y finanzas muestran casi "
            "el mismo índice (correlación de 0,969).")

# ---------------- ¿Qué tan confiable es el modelo?
with pest[2]:
    pred, met = leer("predicciones"), leer("metricas")
    pred = pred.replace({"modelo": {"LSTM sola": "LSTM sola con índice político"}})
    s, h = controles("modelo", True)
    st.markdown("Se probó un modelo que usa estas noticias, junto con precios y variables económicas, para anticipar el "
                "precio. Así le fue en el primer semestre de 2026, un periodo que no vio al entrenarse:")
    tipo, texto = CONCLUSION[(s, h)]
    getattr(st, tipo)(f"**Conclusión:** {texto}")
    m = met[(met.sector == s) & (met.h == h) & (met.subconjunto == "todos")].set_index("modelo")
    f_sh = leer("sharpe")
    f_sh = f_sh[(f_sh.sector == s) & (f_sh.h == h)].set_index("modelo").loc["hibrido_con_I"]
    k1, k2, k3, k4 = st.columns(4)
    k4.metric("Invertir con el modelo vs sin él",
              f"{num(f_sh.sharpe_neto_29_75pb)} vs {num(f_sh.sharpe_comprar_mantener)}",
              help="Razón de Sharpe (ganancia por unidad de riesgo, más alta es mejor) de invertir solo cuando el modelo "
                   "pronostica subida, con la comisión de Trii, frente a comprar y no vender. 117 días: no permite "
                   "conclusiones firmes.")
    k1.metric("Acertó si subía o bajaba", f"{num(100 * m.loc['hibrido_con_I', 'dir'], 0)} %",
              help="Porcentaje de días en que el modelo anticipó correctamente si la canasta iba a subir o bajar.")
    k2.metric("Error promedio del modelo", f"{num(100 * m.loc['hibrido_con_I', 'mae'], 1)} puntos",
              help="Diferencia promedio, en puntos porcentuales de retorno, entre lo que predijo y lo que pasó.")
    k3.metric("Error de suponer que no cambia", f"{num(100 * m.loc['caminata', 'mae'], 1)} puntos",
              help="El mismo error para la referencia más simple. Si el modelo no le gana, no aporta.")
    st.markdown(f"**Cada día del primer semestre de 2026: lo que pasó en los {h} días siguientes y lo que se había pronosticado**")
    st.markdown(f"<span style='color:#0b0b0b'>━━</span> Lo que pasó  ·  <span style='color:{AZUL}'>━━</span> Lo que predijo "
                f"el modelo  ·  <span style='color:{VERDE}'>╍╍</span> Suponer que no cambia", unsafe_allow_html=True)
    with st.expander("Comparar con más modelos o ver 2025"):
        extra = st.multiselect("Modelos adicionales", [n for n in pred.modelo.unique() if n not in
                               ("Híbrido con índice político", "Caminata aleatoria")])
        ver_2025 = st.checkbox("Mostrar también 2025 (periodo con el que se ajustó la segunda etapa)")
    bloques = ["prueba", "valida"] if ver_2025 else ["prueba"]
    g = pred[(pred.sector == s) & (pred.h == h) & pred.bloque.isin(bloques)]
    nombres = {"Híbrido con índice político": "Lo que predijo el modelo", "Caminata aleatoria": "Suponer que no cambia"}
    real = g.drop_duplicates("fecha")[["fecha", "real"]].rename(columns={"real": "v"}).assign(Serie="Lo que pasó")
    mods = g[g.modelo.isin(list(nombres) + extra)][["fecha", "prediccion", "modelo"]].rename(columns={"prediccion": "v"})
    mods["Serie"] = mods.modelo.map(lambda n: nombres.get(n, n))
    datos = pd.concat([real, mods.drop(columns="modelo")])
    datos["v"] = np.expm1(datos.v)
    orden = ["Lo que pasó", "Lo que predijo el modelo", "Suponer que no cambia"] + extra
    colores = ["#0b0b0b", AZUL, VERDE] + ["#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948", NARANJA, "#7f77dd"][:len(extra)]
    grafico(alt.Chart(datos).mark_line(strokeWidth=2).encode(
        x=alt.X("fecha:T", title="Día en que se hizo el pronóstico", axis=alt.Axis(format="%b %Y")),
        y=alt.Y("v:Q", title=f"Subida o caída en los {h} días siguientes", axis=alt.Axis(format="%")),
        color=alt.Color("Serie:N", scale=alt.Scale(domain=orden, range=colores), sort=orden,
                        legend=alt.Legend(orient="top", title=None) if extra else None),
        strokeDash=alt.condition(alt.datum.Serie == "Suponer que no cambia", alt.value([5, 4]), alt.value([1, 0])),
        tooltip=[alt.Tooltip("fecha:T", title="Pronóstico hecho el", format="%d %b %Y"), "Serie:N",
                 alt.Tooltip("v:Q", title="Subida o caída", format=".1%")]
    ).properties(height=340), width="stretch")
    if ver_2025:
        st.warning("En 2025 la segunda etapa del modelo se ajustó con esos mismos datos: ahí su acierto no es evidencia.")
    lectura(f"Para cada día, cuánto subió o bajó la canasta en los {h} días siguientes (negro) y lo que el modelo había "
            "pronosticado ese mismo día (azul).",
            "Cuanto más cerca va la línea azul de la negra, mejor el pronóstico. La línea verde punteada es la referencia "
            "más simple: suponer que el precio no cambia.",
            texto)

# ---------------- Detalle técnico
with pest[3]:
    for col, (t, d) in zip(st.columns(3, gap="large"), (
            ("1. Noticias", "105.471 notas de La República, Portafolio y El Espectador desde 2022, cada una asignada al "
                            "día de bolsa en que se conoció."),
            ("2. ¿Es política?", "Un modelo de lenguaje en español (BETO) le da a cada nota una probabilidad de tratar "
                                 "un hecho político con efecto en Colombia."),
            ("3. Índice diario", "Promedio de esas probabilidades por sector, frente a lo habitual de cada medio en "
                                 "2022–2024."))):
        col.markdown(f"**{t}**  \n{d}")
    st.write("")
    st.caption("Detalle para quien quiera verificar. Elige sector y plazo, y abre cada sección.")
    s, h = controles("tecnico", True)
    with st.expander("Error de cada modelo en el primer semestre de 2026"):
        st.caption("RMSE y MAE: error promedio (menor es mejor). La última columna compara cada modelo con la caminata "
                   "aleatoria: un valor menor que 1 significa menos error.")
        met = leer("metricas")
        t = met[(met.sector == s) & (met.h == h) & (met.subconjunto == "todos") & met.modelo.isin(CLAVE)].sort_values("rmse")
        st.dataframe(pd.DataFrame({"Modelo": t.modelo.map(CLAVE), "RMSE": t.rmse.map(lambda v: num(v, 4)),
                                   "MAE": t.mae.map(lambda v: num(v, 4)), "Precisión direccional": t["dir"].map(num),
                                   "RMSE / caminata (IC 95 %)": [f"{num(a)} a {num(b)}" for a, b in zip(t.ratio_rw_ic_lo, t.ratio_rw_ic_hi)]}),
                     hide_index=True, width="stretch")
    with st.expander("Prueba de Diebold–Mariano: ¿la diferencia es real o azar?"):
        st.caption("Compara el error del modelo híbrido con el de cada referencia. Estadístico positivo: el híbrido se "
                   "equivoca menos. Un valor p menor que 0,05 sugiere que la diferencia no es azar, pero con 36 "
                   "comparaciones un valor de 0,03 no resiste una corrección por comparaciones múltiples.")
        dm = leer("diebold_mariano")
        dm = dm[(dm.sector == s) & (dm.h == h)]
        st.dataframe(pd.DataFrame({"Referencia": dm.referencia.map(CLAVE), "Estadístico (HLN)": dm.dm_hln.map(num),
                                   "Valor p": dm.p_valor.map(lambda v: num(v, 3))}), hide_index=True, width="stretch")
    with st.expander("Qué entradas mueven más la predicción"):
        st.caption("Valor de Shapley: cuánto mueve cada entrada la predicción del modelo, no si la mejora.")
        fila = leer("shap")
        fila = fila[(fila.sector == s) & (fila.h == h) & fila.nivel.str.startswith("bloques")].iloc[0]
        nombres = {"logret": "Retornos recientes", "I": "Índice político", "dlog_trm_z": "TRM",
                   "dlog_tasa_banrep_z": "Tasa del Banco de la República", "dlog_brent_spot_z": "Brent", "dlog_sp500_z": "S&P 500"}
        barras = pd.DataFrame({"Entrada": list(nombres.values()), "Contribución": [fila[k] for k in nombres]})
        grafico(alt.Chart(barras).mark_bar(color=AZUL, cornerRadiusEnd=4).encode(
            x=alt.X("Contribución:Q", title="Valor de Shapley absoluto medio"),
            y=alt.Y("Entrada:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
            tooltip=["Entrada:N", alt.Tooltip("Contribución:Q", format=".5f")]).properties(height=220), width="stretch")
    with st.expander("Razón de Sharpe de todas las estrategias"):
        sh = leer("sharpe")
        sh = sh[sh.modelo != "caminata"]
        st.dataframe(pd.DataFrame({"Caso": sh.sector.map(SECTOR) + ", h=" + sh.h.astype(str), "Modelo": sh.modelo.map(CLAVE),
                                   "Sharpe bruto": sh.sharpe_bruto.map(num), "Sharpe con 29,75 pb": sh.sharpe_neto_29_75pb.map(num),
                                   "Comprar y mantener": sh.sharpe_comprar_mantener.map(num),
                                   "Exposición media": sh.exposicion_media.map(num)}), hide_index=True, width="stretch")
    with st.expander("Metodología"):
        st.markdown(
            "- **Noticias:** 105.471 notas de La República, Portafolio y El Espectador (2022–2026), cada una asignada al "
            "primer cierre de la BVC posterior a su publicación.\n"
            "- **Índice político:** BETO, entrenado solo con notas hasta 2024, da a cada nota una probabilidad de ser "
            "política; el índice es su promedio diario ponderado por la relación con el sector y centrado por medio.\n"
            "- **Modelo:** una red LSTM entrenada con 2022–2024 resume las últimas 20 sesiones de retornos e índice; "
            "XGBoost, entrenado con 2025, combina ese resumen con la TRM, la tasa del Banco de la República, el Brent y "
            "el S&P 500.\n"
            "- **Evaluación:** una sola vez sobre el primer semestre de 2026, con modelos congelados y un protocolo "
            "escrito antes.\n"
            "- **Limitaciones:** pocos periodos independientes, segunda etapa entrenada con un solo año y clasificador "
            "sin actualizar después de 2024.\n"
            "- **Fuente:** trabajo de grado, Maestría en Ciencia de Datos y Analítica, Universidad EAFIT, 2026.")
