"""Frontal del MVP: informe táctico de un partido.

Solo pinta: todos los datos y cálculos vienen de padel_vision.informe (que lee de Gold).

Uso: uv run streamlit run app/app.py
"""
import streamlit as st

from padel_vision import informe

st.set_page_config(page_title="Padel Vision", page_icon="🎾", layout="wide")

# --- Barra lateral: elegir partido -------------------------------------------------------
st.sidebar.title("🎾 Padel Vision")
st.sidebar.caption("Análisis táctico de pádel a partir de vídeo")
partidos = informe.partidos()
if partidos.empty:
    st.error("Todavía no hay partidos analizados. Ejecuta el pipeline y el modelo (ver README).")
    st.stop()
etiquetas = {r.match_id: f"{r.match_id.replace('2022_BCN_', 'WPT Barcelona 2022 · ')} ({r.categoria})"
             for r in partidos.itertuples()}
match_id = st.sidebar.selectbox("Partido analizado", list(etiquetas), format_func=etiquetas.get)
st.sidebar.divider()
st.sidebar.button("➕ Analizar un vídeo nuevo", disabled=True,
                  help="Próximamente: subir un vídeo, marcar 4 puntos de la pista y procesarlo.")

pos = informe.posiciones(match_id)
res = informe.resumen(match_id, pos)
evol = informe.evolucion(pos)

# --- Cabecera y calidad del análisis -----------------------------------------------------
st.title("Informe del partido")
st.caption(f"{etiquetas[match_id]} · {res['duracion_min']:.0f} min de vídeo analizados")

if res["cobertura_pct"] < informe.COBERTURA_MINIMA:
    st.warning(f"⚠️ Solo se han localizado los 4 jugadores en el {res['cobertura_pct']:.0f} % del vídeo. "
               "Los resultados pueden ser menos fiables (cámara movida, jugadores tapados...).")
else:
    st.success(f"✅ Análisis fiable: se han localizado los 4 jugadores en el "
               f"{res['cobertura_pct']:.0f} % del vídeo.")

# --- Cifras principales ------------------------------------------------------------------
col1, col2 = st.columns(2)
ayuda = (f"Porcentaje del tiempo en que los jugadores de ese lado están a menos de "
         f"{informe.UMBRAL_RED_M} m de la red. Incluye los momentos entre puntos.")
col1.metric("Lado cercano (abajo en el vídeo) · tiempo en la red", f"{res['pct_red']['cerca']:.0f} %", help=ayuda)
col2.metric("Lado lejano (arriba en el vídeo) · tiempo en la red", f"{res['pct_red']['lejos']:.0f} %", help=ayuda)

st.info("💬 " + informe.texto_resumen(res, evol))

with st.expander("ℹ️ ¿Qué mide exactamente este porcentaje?"):
    st.markdown(
        f"- Es el porcentaje del tiempo en que los jugadores de **un lado de la pista** están a menos de "
        f"**{informe.UMBRAL_RED_M} m de la red** (algo más de un metro por delante de la línea de saque).\n"
        "- Cuenta **todo el vídeo con los cuatro jugadores en pista**, incluidos los momentos **entre puntos**.\n"
        "- Se calcula **por lado de la pista**: si las parejas cambian de lado, cada lado mezcla a las dos.\n"
        "- La posición de cada jugador tiene un error medio de **6 cm** en el lado cercano y **12 cm** en el lejano."
    )

# --- Mapa de calor y evolución -----------------------------------------------------------
col_mapa, col_evol = st.columns([1, 1.6])
with col_mapa:
    st.pyplot(informe.figura_mapa_calor(pos), width="stretch")
with col_evol:
    st.subheader("Tiempo en la red a lo largo del partido")
    st.caption("Porcentaje del tiempo en la red en tramos de 2 minutos")
    st.line_chart(evol, x_label="minuto del vídeo", y_label="% en la red",
                  color=[informe.COLORES["cerca"], informe.COLORES["lejos"]])

# --- Ver un momento concreto -------------------------------------------------------------
st.subheader("Ver un momento del partido")
frames = sorted(pos["frame"].unique())
fps = float(partidos.set_index("match_id").loc[match_id, "fps"])
segundo = st.slider("Momento (segundos desde el inicio)", 0, int(frames[-1] / fps), 0)
frame = min(frames, key=lambda f: abs(f - segundo * fps))   # frame analizado más cercano
col_video, col_mini = st.columns([2.2, 1])
with col_video:
    img = informe.frame_video(match_id, frame)
    if img is None:
        st.info("El vídeo original no está disponible en este equipo; se muestra solo el minimapa.")
    else:
        st.image(img, caption=f"Vídeo · {segundo // 60}:{segundo % 60:02d}", width="stretch")
with col_mini:
    st.pyplot(informe.figura_instante(pos, frame), width="stretch")
    st.caption("🟡 lado cercano · 🟠 lado lejano")