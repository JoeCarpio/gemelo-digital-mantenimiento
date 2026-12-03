"""Demo interactivo — Gemelo digital para mantenimiento predictivo de una flota (NASA C-MAPSS FD001).

Ejecutar en local:   streamlit run streamlit_app.py
Las estimaciones de RUL (μ, σ) son predicciones FUERA DE MUESTRA de un LSTM con MC Dropout (validación
cruzada 5-fold); el simulador de flota y la optimización se ejecutan en vivo.
Costes y tiempos: SUPUESTOS FICTICIOS con fines académicos.
"""
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from gemelo import Flota, Parametros, Politica, resumir, simular

BASE = Path(__file__).parent
AZUL, ROJO, VERDE, NAR, GRIS = "#1f4e79", "#c0392b", "#1e8449", "#d68910", "#7f8c8d"
NOMBRES = {"s4": "T50 temp. salida LPT", "s14": "NRc vel. corregida núcleo", "s2": "T24 temp. salida LPC",
           "s13": "NRf vel. corregida fan", "s11": "Ps30 presión estática HPC", "s7": "P30 presión salida HPC",
           "s12": "phi flujo comb./Ps30", "s9": "Nc vel. física núcleo", "s15": "BPR relación bypass",
           "s3": "T30 temp. salida HPC", "s17": "htBleed entalpía purga", "s20": "W31 purga refrig. HPT",
           "s21": "W32 purga refrig. LPT", "s8": "Nf vel. física fan"}

st.set_page_config(page_title="Gemelo digital · Mantenimiento predictivo", page_icon="🛠️", layout="wide")
st.markdown("""<style>
div[data-testid="stMetricValue"] {font-size: 1.55rem;}
.semaforo {padding: .8rem 1rem; border-radius: .6rem; color: white; font-weight: 700; font-size: 1.1rem; text-align:center}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ datos
@st.cache_data
def cargar_datos():
    d = pd.read_parquet(BASE / "data" / "flota_FD001.parquet")
    imp = pd.read_csv(BASE / "data" / "importancia_permutacion.csv")
    off = json.loads((BASE / "data" / "resultados_offline.json").read_text(encoding="utf-8"))
    return d, imp, off


@st.cache_resource
def flotas():
    d, _, _ = cargar_datos()
    normal = Flota(d)
    severa = Flota(d[d.vida <= np.median(normal.vidas)])
    return normal, severa


@st.cache_data(show_spinner=False)
def sim_cache(pol_args, p_args, severo):
    fl = flotas()[1 if severo else 0]
    r = simular(fl, Politica(**pol_args), Parametros(**p_args))
    return resumir(r, Politica(**pol_args).nombre)


@st.cache_data(show_spinner=False)
def cronograma(pol_args, p_args, severo, horizonte=1000):
    fl = flotas()[1 if severo else 0]
    p = replace(Parametros(**p_args), replicas=1, horizonte=horizonte)
    return simular(fl, Politica(**pol_args), p, registrar=True)[1]


datos, importancia, offline = cargar_datos()

# ------------------------------------------------------------------ barra lateral
st.sidebar.title("⚙️ Configuración del gemelo")
st.sidebar.subheader("Política de mantenimiento")
tipo = st.sidebar.selectbox("Tipo de política", ["robusta", "predictiva", "preventiva", "correctiva"], index=0,
                            format_func=lambda t: {"robusta": "Predictiva robusta (μ − kσ ≤ θ)",
                                                   "predictiva": "Predictiva (μ ≤ θ)",
                                                   "preventiva": "Preventiva (cada T ciclos)",
                                                   "correctiva": "Correctiva (hasta el fallo)"}[t])
theta = st.sidebar.slider("Umbral θ (ciclos de RUL)", 0, 60, 8, 1, disabled=tipo not in ("robusta", "predictiva"))
k = st.sidebar.slider("Factor de robustez k (σ)", 0.0, 3.0, 1.5, 0.25, disabled=tipo != "robusta")
T = st.sidebar.slider("Intervalo preventivo T (ciclos)", 80, 250, 130, 10, disabled=tipo != "preventiva")
pol_args = {"tipo": tipo, "umbral": float(theta), "k": float(k) if tipo == "robusta" else 0.0,
            "T": float(T) if tipo == "preventiva" else 10 ** 9}

st.sidebar.subheader("Operación de la flota")
N = st.sidebar.slider("Equipos en operación (N)", 5, 50, 20, 5)
K = st.sidebar.slider("Capacidad del taller (K)", 1, 6, 2)
R = st.sidebar.select_slider("Réplicas Monte Carlo", [5, 10, 20, 30], 10)
H = st.sidebar.select_slider("Horizonte (ciclos)", [1000, 2000, 3000, 5000], 3000)

with st.sidebar.expander("💲 Costes y tiempos (ficticios)", expanded=False):
    c_plan = st.number_input("Intervención planificada (USD)", 1000, 500000, 25000, 1000)
    c_fallo = st.number_input("Reparación tras fallo (USD)", 1000, 2000000, 150000, 5000)
    c_par = st.number_input("Parada por ciclo (USD)", 0, 50000, 2000, 500)
    d_plan = st.slider("Taller — planificada (ciclos)", 1, 20, 5)
    d_fallo = st.slider("Taller — tras fallo (ciclos)", 5, 60, 20)

with st.sidebar.expander("🔮 Escenarios what-if", expanded=False):
    ruido = st.slider("Degradación de sensores (σ extra en RUL)", 0, 40, 0, 5)
    severo = st.checkbox("Régimen de operación severo (vidas cortas)")

p_args = dict(n_posiciones=N, capacidad_taller=K, horizonte=H, replicas=R, coste_plan=float(c_plan),
              coste_fallo=float(c_fallo), coste_parada=float(c_par), dur_plan=d_plan, dur_fallo=d_fallo,
              ruido_extra=float(ruido), semilla=42)
st.sidebar.caption("Ratio coste fallo / planificado: **{:.1f} : 1**".format(c_fallo / c_plan))

# ------------------------------------------------------------------ cabecera
st.title("🛠️ Gemelo digital para mantenimiento predictivo")
st.caption("Flota de equipos rotativos · datos NASA C-MAPSS FD001 · LSTM + MC Dropout · simulación Monte Carlo · "
           "`[Nombres del grupo]` · Máster IA en Procesos Industriales (UNIR)")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["🛰️ Monitor de equipo", "🏭 Simulador de flota", "📈 Optimizador",
                                        "🧠 Explicabilidad", "ℹ️ Acerca del gemelo"])

# ================================================================== TAB 1 — Monitor
with tab1:
    vidas = datos.groupby("unit").vida.first()
    c1, c2, c3 = st.columns([1, 2, 1])
    unidad = c1.selectbox("Equipo", vidas.index, index=int(np.argmin(np.abs(vidas.values - 200))),
                          format_func=lambda u: f"Equipo {u}")
    e = datos[datos.unit == unidad].sort_values("cycle")
    vida = int(e.vida.iloc[0])
    ciclo = c2.slider("Ciclo de operación actual", 1, vida, min(120, vida))
    docente = c3.toggle("Modo docente (mostrar la realidad)", value=False,
                        help="El gemelo no conoce el futuro; esto revela el RUL real para evaluar la decisión.")
    sensores_sel = st.multiselect("Sensores a visualizar", list(NOMBRES), default=["s4", "s14", "s2", "s11"],
                                  format_func=lambda s: f"{s} · {NOMBRES[s]}", max_selections=6)
    zona_kpi, zona_sem = st.container(), st.empty()
    zona_g1, zona_g2 = st.empty(), st.empty()

    def estado(c):
        f = e.iloc[c - 1]
        lcb = f.mu - (k if tipo == "robusta" else 0) * f.sd
        if tipo in ("robusta", "predictiva"):
            if lcb <= theta:
                return f, lcb, ROJO, "🔴 INTERVENIR AHORA — generar orden de mantenimiento"
            if lcb <= theta + 30:
                return f, lcb, NAR, "🟡 PLANIFICAR — reservar taller y repuestos"
            return f, lcb, VERDE, "🟢 OPERACIÓN NORMAL"
        if tipo == "preventiva":
            return (f, lcb, ROJO, "🔴 INTERVENCIÓN PREVENTIVA (edad ≥ T)") if c >= T else (f, lcb, VERDE, f"🟢 Faltan {T - c} ciclos para la preventiva")
        return f, lcb, GRIS, "⚪ Política correctiva: se opera hasta el fallo"

    def dibujar(c, clave):
        f, lcb, col, txt = estado(c)
        h = e.iloc[:c]
        with zona_kpi.container():
            m = st.columns(4)
            m[0].metric("RUL estimado μ", f"{f.mu:.0f} ciclos")
            m[1].metric("Intervalo 95 %", f"{max(f.mu - 1.96 * f.sd, 0):.0f} – {f.mu + 1.96 * f.sd:.0f}")
            m[2].metric("Límite inferior μ − kσ", f"{max(lcb, 0):.0f}" if tipo == "robusta" else "—")
            if docente:
                m[3].metric("RUL real (oculto al gemelo)", f"{vida - c} ciclos",
                            delta=f"error {f.mu - min(vida - c, 125):+.0f}", delta_color="off")
            else:
                m[3].metric("Ciclos operados", f"{c}")
        zona_sem.markdown(f'<div class="semaforo" style="background:{col}">{txt}</div>', unsafe_allow_html=True)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=np.r_[h.cycle, h.cycle[::-1]], y=np.r_[h.mu + 1.96 * h.sd, (h.mu - 1.96 * h.sd)[::-1]],
                                 fill="toself", fillcolor="rgba(31,78,121,.18)", line=dict(width=0), name="IC 95 %"))
        fig.add_trace(go.Scatter(x=h.cycle, y=h.mu, line=dict(color=AZUL, width=2), name="RUL estimado μ"))
        if tipo == "robusta":
            fig.add_trace(go.Scatter(x=h.cycle, y=h.mu - k * h.sd, line=dict(color=VERDE, dash="dot"), name=f"μ − {k:g}σ"))
        if tipo in ("robusta", "predictiva"):
            fig.add_hline(y=theta, line=dict(color=ROJO, dash="dash"), annotation_text=f"umbral θ = {theta}")
        if docente:
            fig.add_trace(go.Scatter(x=e.cycle, y=np.minimum(vida - e.cycle, 125), line=dict(color="black", dash="dash", width=1),
                                     name="RUL real (recortado 125)"))
            fig.add_vline(x=vida, line=dict(color=ROJO), annotation_text="fallo")
        fig.update_layout(height=330, margin=dict(l=10, r=10, t=35, b=10), title="Estado de salud estimado por el gemelo",
                          xaxis=dict(title="Ciclo", range=[0, vida + 5]), yaxis=dict(title="RUL (ciclos)", range=[0, 135]),
                          legend=dict(orientation="h", y=-0.25))
        zona_g1.plotly_chart(fig, width="stretch", key=f"g1_{clave}")

        if sensores_sel:
            fig2 = make_subplots(rows=1, cols=len(sensores_sel), subplot_titles=[f"{s} · {NOMBRES[s]}" for s in sensores_sel])
            for i, s in enumerate(sensores_sel, 1):
                fig2.add_trace(go.Scatter(x=h.cycle, y=h[s], line=dict(color=AZUL, width=1), showlegend=False), 1, i)
                fig2.add_trace(go.Scatter(x=h.cycle, y=h[s].rolling(10, min_periods=1).mean(), line=dict(color=ROJO, width=2),
                                          showlegend=False), 1, i)
                fig2.update_xaxes(range=[0, vida + 5], row=1, col=i)
            fig2.update_annotations(font_size=10)
            fig2.update_layout(height=250, margin=dict(l=10, r=10, t=40, b=10), title="Señales de sensores (en rojo: tendencia)")
            zona_g2.plotly_chart(fig2, width="stretch", key=f"g2_{clave}")

    b1, b2 = st.columns([1, 3])
    reproducir = b1.button("▶ Reproducir la vida del equipo", type="primary")
    b2.caption("Simula la llegada de datos ciclo a ciclo: el gemelo actualiza su estimación y su decisión en tiempo real.")
    if reproducir:
        for c in range(max(30, ciclo), vida + 1, 3):
            dibujar(c, f"anim{c}")
            time.sleep(0.04)
            if estado(c)[3].startswith("🔴") and tipo != "correctiva":
                st.success(f"El gemelo emitió la orden de mantenimiento en el ciclo {c}. "
                           f"Vida real restante: {vida - c} ciclos (fallo evitado ✅).")
                break
        else:
            st.error(f"Sin intervención: el equipo falló en el ciclo {vida}.")
    else:
        dibujar(ciclo, "fijo")

# ================================================================== TAB 2 — Simulador de flota
with tab2:
    st.subheader("Simulación Monte Carlo de la flota con la política seleccionada")
    st.caption(f"{N} equipos · taller K={K} · {H} ciclos · {R} réplicas · intervalos de confianza al 95 %. "
               "La política correctiva y la preventiva T=130 se simulan como referencia.")
    with st.spinner("Simulando la flota…"):
        res = sim_cache(pol_args, p_args, severo)
        ref_c = sim_cache({"tipo": "correctiva"}, p_args, severo)
        ref_p = sim_cache({"tipo": "preventiva", "T": 130.0}, p_args, severo)
    m = st.columns(5)
    pct = lambda a, b: f"{(a / b - 1) * 100:+.1f} % vs correctiva" if b else None
    m[0].metric("Coste por ciclo operado", f"{res['coste_por_ciclo']:,.0f} USD",
                pct(res["coste_por_ciclo"], ref_c["coste_por_ciclo"]), delta_color="inverse")
    m[1].metric("Fallos / 1000 ciclos", f"{res['fallos_por_1000']:.3f}",
                f"{res['fallos_por_1000'] - ref_c['fallos_por_1000']:+.2f} vs correctiva", delta_color="inverse")
    m[2].metric("Disponibilidad", f"{res['disponibilidad_%']:.2f} %",
                f"{res['disponibilidad_%'] - ref_c['disponibilidad_%']:+.2f} pp vs correctiva")
    m[3].metric("Vida desperdiciada / intervención", f"{res['vida_desp_media']:.1f} ciclos")
    m[4].metric("Coste total del horizonte", f"{res['coste_total_MUSD']:.2f} M USD")

    g1, g2 = st.columns(2)
    filas = [("Correctiva", ref_c), ("Preventiva T=130", ref_p), ("Tu política", res)]
    comp = []
    for nom, r in filas:
        fal = r["fallos_por_1000"] / 1000 * c_fallo
        pla = r["planificadas_por_1000"] / 1000 * c_plan
        comp.append({"politica": nom, "Fallos": fal, "Planificadas": pla, "Parada": r["coste_por_ciclo"] - fal - pla})
    comp = pd.DataFrame(comp)
    fig = go.Figure()
    for c_, col in [("Planificadas", VERDE), ("Fallos", ROJO), ("Parada", GRIS)]:
        fig.add_bar(x=comp.politica, y=comp[c_], name=c_, marker_color=col)
    fig.update_layout(barmode="stack", height=340, title="Desglose del coste por ciclo operado (USD)",
                      margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.15))
    g1.plotly_chart(fig, width="stretch")

    log = cronograma(pol_args, p_args, severo)
    fig = go.Figure()
    npos = min(N, 12)
    inicio = {n: 0 for n in range(npos)}
    for t, n, tp, edad in sorted(log):
        if n >= npos:
            continue
        fig.add_bar(y=[f"P{n+1}"], x=[t - inicio[n]], base=[inicio[n]], orientation="h", marker_color="#aed6f1",
                    showlegend=False, hovertemplate=f"P{n+1}: operando<extra></extra>")
        dur = d_plan if tp == "plan" else d_fallo
        fig.add_bar(y=[f"P{n+1}"], x=[dur], base=[t], orientation="h", marker_color=VERDE if tp == "plan" else ROJO,
                    showlegend=False, hovertemplate=("Planificada" if tp == "plan" else "FALLO") + f" (edad {edad})<extra></extra>")
        inicio[n] = t + dur
    for n in range(npos):
        fig.add_bar(y=[f"P{n+1}"], x=[1000 - inicio[n]], base=[inicio[n]], orientation="h", marker_color="#aed6f1", showlegend=False)
    fig.add_bar(y=[None], x=[None], marker_color=VERDE, name="Intervención planificada")
    fig.add_bar(y=[None], x=[None], marker_color=ROJO, name="Fallo + reparación")
    fig.update_layout(barmode="overlay", height=340, title="Cronograma de la flota (primeros 1000 ciclos, 1 réplica)",
                      xaxis_title="Ciclo", margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.2),
                      yaxis=dict(categoryorder="array", categoryarray=[f"P{n+1}" for n in range(npos)][::-1]))
    g2.plotly_chart(fig, width="stretch")

    tabla = pd.DataFrame([{**{"Política": nom}, "Coste/ciclo (USD)": r["coste_por_ciclo"], "± IC95": r["coste_por_ciclo_ic"],
                           "Fallos/1000": r["fallos_por_1000"], "Disponibilidad %": r["disponibilidad_%"],
                           "Vida desperdiciada": r["vida_desp_media"]} for nom, r in filas])
    st.dataframe(tabla.style.format(precision=2), hide_index=True, width="stretch")

# ================================================================== TAB 3 — Optimizador
with tab3:
    st.subheader("Optimización de la política con el gemelo")
    st.caption("Barre el umbral θ (predictiva y robusta con el k elegido) y el intervalo T (preventiva) "
               "con los costes y la operación de la barra lateral.")
    if st.button("🚀 Optimizar ahora", type="primary"):
        ths, Ts = list(range(0, 62, 2)), list(range(80, 260, 10))
        barra = st.progress(0.0, "Explorando políticas…")
        filas, tot = [], 2 * len(ths) + len(Ts)
        for i, th in enumerate(ths):
            filas.append({"familia": "Predictiva", "param": th, **sim_cache({"tipo": "predictiva", "umbral": float(th)}, p_args, severo)})
            filas.append({"familia": f"Robusta k={k:g}", "param": th,
                          **sim_cache({"tipo": "robusta", "umbral": float(th), "k": float(k)}, p_args, severo)})
            barra.progress((2 * i + 2) / tot)
        for j, t_ in enumerate(Ts):
            filas.append({"familia": "Preventiva", "param": t_, **sim_cache({"tipo": "preventiva", "T": float(t_)}, p_args, severo)})
            barra.progress((2 * len(ths) + j + 1) / tot)
        barra.empty()
        st.session_state["opt"] = pd.DataFrame(filas)
        st.session_state["opt_ref"] = sim_cache({"tipo": "correctiva"}, p_args, severo)

    if "opt" in st.session_state:
        o, rc = st.session_state["opt"], st.session_state["opt_ref"]
        best = o.loc[o.groupby("familia").coste_por_ciclo.idxmin()].sort_values("coste_por_ciclo")
        b0 = best.iloc[0]
        prev = best[best.familia == "Preventiva"].iloc[0]
        st.success(f"**Política recomendada:** {b0.politica} → **{b0.coste_por_ciclo:,.0f} USD/ciclo**, "
                   f"{b0.fallos_por_1000:.3f} fallos/1000 ciclos, disponibilidad {b0['disponibilidad_%']:.2f} %. "
                   f"Ahorro **{(1 - b0.coste_por_ciclo / rc['coste_por_ciclo']) * 100:.1f} %** vs correctiva y "
                   f"**{(1 - b0.coste_por_ciclo / prev.coste_por_ciclo) * 100:.1f} %** vs la mejor preventiva ({prev.politica}).")
        c1, c2 = st.columns(2)
        fig = go.Figure()
        for fam, col in [("Predictiva", AZUL), (f"Robusta k={k:g}", VERDE)]:
            g = o[o.familia == fam]
            fig.add_scatter(x=g.param, y=g.coste_por_ciclo, mode="lines+markers", name=fam, line=dict(color=col),
                            error_y=dict(type="data", array=g.coste_por_ciclo_ic, visible=True, thickness=1))
        fig.update_layout(height=360, title="Coste vs umbral θ", xaxis_title="θ (ciclos)", yaxis_title="USD / ciclo",
                          yaxis_range=[o.coste_por_ciclo.min() * .9, o.coste_por_ciclo.min() * 2.5],
                          margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.2))
        c1.plotly_chart(fig, width="stretch")
        fig = go.Figure()
        for fam, col, sym in [("Preventiva", NAR, "square"), ("Predictiva", AZUL, "circle"), (f"Robusta k={k:g}", VERDE, "triangle-up")]:
            g = o[o.familia == fam]
            fig.add_scatter(x=g.fallos_por_1000.clip(lower=1e-3), y=g.coste_por_ciclo, mode="markers", name=fam,
                            marker=dict(color=col, symbol=sym, size=7), text=g.politica, hovertemplate="%{text}<br>%{x:.3f} fallos/1000<br>%{y:,.0f} USD<extra></extra>")
        fig.update_layout(height=360, title="Coste vs riesgo de fallo (cada punto = una política)",
                          xaxis=dict(type="log", title="Fallos / 1000 ciclos (log)"), yaxis=dict(title="USD / ciclo",
                          range=[o.coste_por_ciclo.min() * .9, o.coste_por_ciclo.min() * 3]),
                          margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.2))
        c2.plotly_chart(fig, width="stretch")
        st.dataframe(best[["politica", "coste_por_ciclo", "fallos_por_1000", "disponibilidad_%", "vida_desp_media"]]
                     .rename(columns={"politica": "Óptimo de cada familia", "coste_por_ciclo": "USD/ciclo",
                                      "fallos_por_1000": "Fallos/1000", "disponibilidad_%": "Disponibilidad %",
                                      "vida_desp_media": "Vida desperdiciada"}).style.format(precision=2),
                     hide_index=True, width="stretch")
    else:
        st.info("Pulsa **Optimizar ahora** (≈10–30 s). Cambia costes, capacidad del taller o escenarios en la barra lateral y vuelve a optimizar.")

    with st.expander("📋 Resultados del estudio completo (evaluación independiente, 50 réplicas, parámetros base)"):
        ev = pd.DataFrame(offline["evaluacion"])[["politica", "coste_por_ciclo", "fallos_por_1000", "vida_desp_media", "disponibilidad_%"]]
        st.dataframe(ev.style.format(precision=3), hide_index=True, width="stretch")
        mj = offline["mejora"]
        st.markdown(f"- Recomendada: **{mj['politica_recomendada']}** · ahorro **{mj['ahorro_vs_correctiva_%']} %** vs correctiva "
                    f"y **{mj['ahorro_vs_preventiva_optima_%']} %** vs preventiva óptima · vida desperdiciada "
                    f"**−{mj['reduccion_vida_desperdiciada_vs_preventiva_%']} %** vs preventiva.")

# ================================================================== TAB 4 — Explicabilidad
with tab4:
    c1, c2 = st.columns([3, 2])
    g = importancia.iloc[::-1]
    fig = go.Figure(go.Bar(x=g.aumento_RMSE, y=[f"{s} · {n}" for s, n in zip(g.sensor, g.nombre)], orientation="h",
                           error_x=dict(type="data", array=g.desv), marker_color=AZUL))
    fig.update_layout(height=480, title="Importancia por permutación (aumento del RMSE al desordenar el sensor)",
                      xaxis_title="Aumento del RMSE (ciclos)", margin=dict(l=10, r=10, t=40, b=10))
    c1.plotly_chart(fig, width="stretch")
    top = importancia.head(3)
    c2.markdown("### ¿Por qué el gemelo decide intervenir?")
    c2.markdown(f"""
El LSTM aprende la **firma de degradación** combinando 14 sensores. Al desordenar un sensor y medir cuánto empeora
la predicción se obtiene su importancia:

- Los tres más relevantes son **{top.iloc[0].sensor}** ({top.iloc[0].nombre}), **{top.iloc[1].sensor}**
  ({top.iloc[1].nombre}) y **{top.iloc[2].sensor}** ({top.iloc[2].nombre}), que suman el
  **{top['importancia_%'].sum():.0f} %** de la importancia.
- La importancia está **repartida**: ningún sensor domina, lo que hace al gemelo **tolerante al fallo de un sensor**.
- Físicamente: el desgaste del compresor de alta (HPC) eleva temperaturas (T24, T30, T50) y presiones, y obliga a
  variar la velocidad del núcleo — justo las variables que más pesan.
""")
    c2.info("Prueba en **🛰️ Monitor de equipo** a visualizar estos sensores: su tendencia se acelera cuando el semáforo pasa a amarillo.")

# ================================================================== TAB 5 — Acerca de
with tab5:
    st.image(str(BASE / "assets" / "arquitectura.png"), width="stretch")
    c1, c2 = st.columns(2)
    f3, cv = offline["fase3"], offline["cv"]
    c1.markdown(f"""
### Cómo funciona
1. **Activo físico:** 100 trayectorias reales run-to-failure (NASA C-MAPSS FD001, 21 sensores por ciclo).
2. **Sincronización:** el gemelo recibe cada ciclo los datos del equipo (limpieza P1–P99 + z-score).
3. **Modelo virtual:** LSTM (2×64, ventana 30) → RUL **μ**; MC Dropout → incertidumbre **σ**.
   - Test FD001: RMSE **{f3['FD001']['RMSE']}** · FD003: RMSE **{f3['FD003']['RMSE']}** ciclos.
   - Validación cruzada 5-fold (todos los ciclos): RMSE **{cv['RMSE_medio']} ± {cv['RMSE_desv']}**.
4. **Decisión:** correctiva, preventiva, predictiva o predictiva robusta (μ − kσ ≤ θ).
5. **Simulación:** flota de N posiciones + taller de capacidad K, eventos discretos, Monte Carlo.
6. **KPIs:** coste por ciclo, fallos, vida desperdiciada, disponibilidad.
""")
    c2.markdown("""
### Supuestos y limitaciones
- ⚠️ **Costes y tiempos de taller son FICTICIOS** (CMAPSS no contiene datos económicos); ajústalos en la barra lateral.
- Las estimaciones de RUL del demo son **predicciones fuera de muestra precalculadas** del LSTM (no se reentrena en la nube).
- El RUL se recorta a 125 ciclos (convención CMAPSS): lejos del fallo el gemelo solo indica "sano".
- Datos simulados de motores turbofan; la metodología es transferible a bombas, compresores y agitadores de planta.

### Fuente
Saxena, A., Goebel, K., Simon, D. y Eklund, N. (2008). *Damage propagation modeling for aircraft engine run-to-failure
simulation*. PHM 2008, IEEE. Repositorio NASA PCoE (datos abiertos).

`[Nombres del grupo]` · `[Profesor/a]` · `[Asignatura]`
""")
