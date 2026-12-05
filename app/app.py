"""Frontal del MVP: informe táctico de un partido.

Solo presenta: los datos y cálculos vienen de padel_vision.informe (que lee de Gold)
y los gráficos, de graficos.py.

Uso: uv run streamlit run app/app.py
"""
import streamlit as st

import graficos as g
from padel_vision import informe

st.set_page_config(page_title="Padel Vision", page_icon="🎾", layout="wide")

# --- Estilo ----------------------------------------------------------------------------
st.markdown(f"""
<style>
  .block-container {{ padding-top: 1.6rem; max-width: 1250px; }}
  .hero {{ background: linear-gradient(120deg, #13254a 0%, #0f1b33 55%, #1a2f1a 100%);
          border: 1px solid rgba(198,244,50,.18); border-radius: 18px; padding: 22px 28px; margin-bottom: 18px; }}
  .hero .marca {{ color: {g.ACENTO}; font-weight: 700; letter-spacing: .12em; font-size: .78rem; }}
  .hero h1 {{ margin: 2px 0 6px 0; font-size: 2.1rem; color: {g.TEXTO}; }}
  .chips span {{ display: inline-block; background: rgba(255,255,255,.07); color: {g.TEXTO_SUAVE};
                border-radius: 999px; padding: 3px 12px; margin: 4px 6px 0 0; font-size: .82rem; }}
  .chips span.ok {{ background: rgba(198,244,50,.14); color: {g.ACENTO}; }}
  .chips span.aviso {{ background: rgba(255,170,60,.16); color: #ffb347; }}
  .tarjeta {{ background: {g.PANEL}; border: 1px solid rgba(255,255,255,.06); border-radius: 16px;
             padding: 18px 22px; height: 100%; }}
  .tarjeta .etiqueta {{ color: {g.TEXTO_SUAVE}; font-size: .85rem; text-transform: uppercase; letter-spacing: .06em; }}
  .tarjeta .cifra {{ font-size: 3rem; font-weight: 800; line-height: 1.1; margin: 4px 0; }}
  .tarjeta .detalle {{ color: {g.TEXTO_SUAVE}; font-size: .85rem; }}
  .barra {{ display: flex; height: 10px; border-radius: 999px; overflow: hidden; margin: 10px 0 8px 0;
           background: rgba(255,255,255,.08); }}
  .barra div {{ height: 100%; }}
  .insight {{ background: rgba(198,244,50,.07); border-left: 4px solid {g.ACENTO}; border-radius: 10px;
             padding: 14px 18px; color: {g.TEXTO}; font-size: 1.02rem; margin: 6px 0 4px 0; }}
  .titulo-seccion {{ font-size: 1.15rem; font-weight: 700; margin: 4px 0 2px 0; color: {g.TEXTO}; }}
  .sub {{ color: {g.TEXTO_SUAVE}; font-size: .85rem; margin-bottom: 6px; }}
  .leyenda span {{ margin-right: 16px; color: {g.TEXTO_SUAVE}; font-size: .85rem; }}
  .punto {{ display: inline-block; width: 11px; height: 11px; border-radius: 50%; margin-right: 6px;
           vertical-align: middle; border: 2px solid white; }}
</style>
""", unsafe_allow_html=True)


def tarjeta(lado: str, pct_red: float, dist_media: float) -> str:
    color = g.COLORES[lado]
    nombre = "Lado cercano" if lado == "cerca" else "Lado lejano"
    posicion = "abajo en el vídeo" if lado == "cerca" else "arriba en el vídeo"
    return f"""
    <div class="tarjeta" style="border-top: 4px solid {color};">
      <div class="etiqueta">{nombre} · {posicion}</div>
      <div class="cifra" style="color:{color};">{pct_red:.0f} %</div>
      <div class="detalle">del tiempo en la zona de red</div>
      <div class="barra"><div style="width:{pct_red}%; background:{color};"></div></div>
      <div class="detalle">En el fondo: {100 - pct_red:.0f} % · distancia media a la red: {dist_media:.1f} m</div>
    </div>"""


# --- Barra lateral ---------------------------------------------------------------------
st.sidebar.markdown(f"<h2 style='margin-bottom:0'>🎾 Padel <span style='color:{g.ACENTO}'>Vision</span></h2>",
                    unsafe_allow_html=True)
st.sidebar.caption("Análisis táctico de pádel a partir del vídeo de un partido")
partidos = informe.partidos()
if partidos.empty:
    st.error("Todavía no hay partidos analizados. Ejecuta el pipeline y el modelo (ver README).")
    st.stop()
etiquetas = {r.match_id: f"WPT Barcelona 2022 · final {r.categoria}" for r in partidos.itertuples()}
match_id = st.sidebar.selectbox("Partido", list(etiquetas), format_func=etiquetas.get)
st.sidebar.button("➕ Analizar un vídeo nuevo", disabled=True, width="stretch",
                  help="Próximamente: subir un vídeo, marcar 4 puntos de la pista y procesarlo.")
st.sidebar.divider()
st.sidebar.markdown(
    "**Cómo funciona**\n\n"
    "1. Un modelo de visión (YOLO26-pose) localiza a los jugadores y sus tobillos.\n"
    "2. Su posición se pasa a metros sobre la pista.\n"
    "3. Se calcula cuánto tiempo pasa cada lado en la zona de red.")

# --- Datos -----------------------------------------------------------------------------
pos = informe.posiciones(match_id)
res = informe.resumen(match_id, pos)
evol = informe.evolucion(pos)
fiable = res["cobertura_pct"] >= informe.COBERTURA_MINIMA

# --- Cabecera --------------------------------------------------------------------------
chip_calidad = (f'<span class="ok">✓ Jugadores localizados en el {res["cobertura_pct"]:.0f} % del vídeo</span>'
                if fiable else
                f'<span class="aviso">⚠ Jugadores localizados solo en el {res["cobertura_pct"]:.0f} % del vídeo</span>')
st.markdown(f"""
<div class="hero">
  <div class="marca">INFORME TÁCTICO</div>
  <h1>{etiquetas[match_id]}</h1>
  <div class="chips">
    <span>⏱ {res['duracion_min']:.0f} min de vídeo</span>
    <span>📍 Zona de red: a menos de {informe.UMBRAL_RED_M:g} m de la red</span>
    {chip_calidad}
  </div>
</div>""", unsafe_allow_html=True)
if not fiable:
    st.warning("Los resultados pueden ser menos fiables: en parte del vídeo no se ha encontrado a los "
               "4 jugadores (cámara movida, jugadores tapados...).")

# --- Pestañas --------------------------------------------------------------------------
tab_resumen, tab_momento, tab_metodo = st.tabs(["📊 Resumen", "🎬 Momento a momento", "ℹ️ Cómo se calcula"])

with tab_resumen:
    c1, c2 = st.columns(2, gap="medium")
    c1.markdown(tarjeta("cerca", res["pct_red"]["cerca"], res["dist_media_red"]["cerca"]), unsafe_allow_html=True)
    c2.markdown(tarjeta("lejos", res["pct_red"]["lejos"], res["dist_media_red"]["lejos"]), unsafe_allow_html=True)
    st.markdown(f'<div class="insight">💬 {informe.texto_resumen(res, evol)}</div>', unsafe_allow_html=True)
    st.caption("El porcentaje es por lado de la pista (no por pareja) e incluye los momentos entre puntos. "
               "Detalles en «Cómo se calcula».")

    col_mapa, col_evol = st.columns([1, 1.7], gap="large")
    with col_mapa:
        st.markdown('<div class="titulo-seccion">Dónde han estado los jugadores</div>'
                    '<div class="sub">Cuanto más intenso el color, más tiempo. La franja verde es la zona de red.</div>',
                    unsafe_allow_html=True)
        st.plotly_chart(g.mapa_calor(pos), width="stretch", config={"displayModeBar": False})
    with col_evol:
        st.markdown('<div class="titulo-seccion">Tiempo en la red a lo largo del partido</div>'
                    '<div class="sub">Porcentaje del tiempo en la zona de red, en tramos de 2 minutos</div>',
                    unsafe_allow_html=True)
        st.plotly_chart(g.evolucion(evol), width="stretch", config={"displayModeBar": False})

with tab_momento:
    st.markdown('<div class="sub">Elige un momento y comprueba que los jugadores del minimapa '
                'están donde se les ve en el vídeo.</div>', unsafe_allow_html=True)
    frames = sorted(pos["frame"].unique())
    fps = float(partidos.set_index("match_id").loc[match_id, "fps"])
    segundo = st.slider("Momento del vídeo", 0, int(frames[-1] / fps), 0, format="%d s")
    frame = min(frames, key=lambda f: abs(f - segundo * fps))   # frame analizado más cercano
    col_video, col_mini = st.columns([2.3, 1], gap="medium")
    with col_video:
        img = informe.frame_video(match_id, frame)
        if img is None:
            st.info("El vídeo original no está disponible en este equipo; se muestra solo el minimapa.")
        else:
            st.image(img, caption=f"Vídeo · {segundo // 60}:{segundo % 60:02d}", width="stretch")
    with col_mini:
        st.plotly_chart(g.instante(pos, frame), width="content", config={"displayModeBar": False})
        st.markdown(f'<div class="leyenda"><span><i class="punto" style="background:{g.COLORES["cerca"]}"></i>'
                    f'Lado cercano</span><span><i class="punto" style="background:{g.COLORES["lejos"]}"></i>'
                    f'Lado lejano</span></div>', unsafe_allow_html=True)

with tab_metodo:
    st.markdown(f"""
**Qué mide el porcentaje de red**
- El porcentaje del tiempo en que los jugadores de **un lado de la pista** están a menos de
  **{informe.UMBRAL_RED_M:g} m de la red** (algo más de un metro por delante de la línea de saque).
- Cuenta **todo el vídeo con los cuatro jugadores en pista**, incluidos los momentos **entre puntos**.
- Es **por lado de la pista**: como las parejas cambian de lado, cada lado mezcla a las dos.

**Cómo de precisa es la medida**
- Error medio de la posición de cada jugador: **{informe.ERROR_MEDIO_M['cerca'] * 100:.0f} cm** en el lado
  cercano y **{informe.ERROR_MEDIO_M['lejos'] * 100:.0f} cm** en el lejano.
- En los partidos de prueba, el porcentaje de red se desvía **menos de 1 punto** del real.
- Los momentos en que no se encuentra a los 4 jugadores **no se usan**: es mejor no dar un dato que dar uno falso.
- La precisión se ha medido con vídeo profesional; con vídeo amateur puede ser menor.
""")