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
  .beta {{ background: rgba(198,244,50,.15); color: {g.ACENTO}; font-size: .7rem; font-weight: 600;
           border-radius: 6px; padding: 2px 7px; margin-left: 8px; vertical-align: middle; text-transform: uppercase; }}
  .punto {{ display: inline-block; width: 11px; height: 11px; border-radius: 50%; margin-right: 6px;
           vertical-align: middle; border: 2px solid white; }}
</style>
""", unsafe_allow_html=True)


def swatch(color: str) -> str:
    return (f'<span style="display:inline-block;width:12px;height:12px;border-radius:3px;background:{color};'
            f'border:1px solid rgba(255,255,255,.5);vertical-align:middle;margin-left:6px;"></span>')


def nombre_grupo(grupo: str, colores_ropa: dict) -> str:
    if grupo in ("A", "B"):
        extra = " · empezó abajo" if grupo == "A" else " · empezó arriba"
        return f"Pareja {grupo}{swatch(colores_ropa[grupo]) if grupo in colores_ropa else ''}{extra}"
    return "Lado cercano · abajo en el vídeo" if grupo == "cerca" else "Lado lejano · arriba en el vídeo"


def tarjeta(grupo: str, pct_red: float, dist_media: float, colores_ropa: dict) -> str:
    color = g.COLORES[grupo]
    return f"""
    <div class="tarjeta" style="border-top: 4px solid {color};">
      <div class="etiqueta">{nombre_grupo(grupo, colores_ropa)}</div>
      <div class="cifra" style="color:{color};">{pct_red:.0f} %</div>
      <div class="detalle">del tiempo en la zona de red</div>
      <div class="barra"><div style="width:{pct_red}%; background:{color};"></div></div>
      <div class="detalle">En el fondo: {100 - pct_red:.0f} % · distancia media a la red: {dist_media:.1f} m</div>
    </div>"""


def tarjeta_coordinacion(grupo: str, pct: float, separacion: float) -> str:
    color = g.COLORES[grupo]
    return f"""
    <div class="tarjeta" style="border-left: 4px solid {color}; padding: 14px 20px;">
      <div class="etiqueta">{g.NOMBRES[grupo]}</div>
      <div style="display:flex; align-items:baseline; gap:10px;">
        <div class="cifra" style="color:{color}; font-size:2.1rem;">{pct:.0f} %</div>
        <div class="detalle">del tiempo con un jugador en la red y el otro al fondo</div>
      </div>
      <div class="detalle">Separación media entre compañeros (en profundidad): {separacion:.1f} m</div>
    </div>"""


def leyenda(grupos) -> str:
    return '<div class="leyenda">' + "".join(
        f'<span><i class="punto" style="background:{g.COLORES[x]}"></i>{g.NOMBRES[x]}</span>' for x in grupos) + "</div>"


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
# --- Datos -----------------------------------------------------------------------------
con_parejas = informe.hay_parejas(match_id)
opciones = (["Por pareja", "Por lado de la pista"] if con_parejas else ["Por lado de la pista"])
vista = st.sidebar.radio("Ver los resultados", opciones,
                         help="Por pareja: cada pareja aunque cambie de lado (se reconoce por el color de su ropa). "
                              "Por lado: lo que pasa en cada mitad de la pista, mezclando a las dos parejas.")
por = "pareja" if vista == "Por pareja" else "lado"
grupos = ["A", "B"] if por == "pareja" else ["cerca", "lejos"]
colores_ropa = informe.parejas(match_id).set_index("pareja_id")["color_hex"].to_dict()

pos = informe.posiciones(match_id)
res = informe.resumen(match_id, pos, por)
evol = informe.evolucion(pos, por)
coord = informe.coordinacion(pos, por=por)
clave = informe.momento_clave(pos, por)
fiable = res["cobertura_pct"] >= informe.COBERTURA_MINIMA
fps = float(partidos.set_index("match_id").loc[match_id, "fps"])
st.sidebar.divider()
st.sidebar.markdown(
    "**Cómo funciona**\n\n"
    "1. Un modelo de visión (YOLO26-pose) localiza a los jugadores y sus tobillos.\n"
    "2. Su posición se pasa a metros sobre la pista.\n"
    "3. Se reconoce a cada pareja por el color de su ropa.\n"
    "4. Se calcula cuánto tiempo pasa cada una en la zona de red.")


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
    for col, grupo in zip((c1, c2), grupos):
        col.markdown(tarjeta(grupo, res["pct_red"][grupo], res["dist_media_red"][grupo], colores_ropa),
                     unsafe_allow_html=True)
    st.markdown(f'<div class="insight">💬 {informe.texto_resumen(res, coord, clave)}</div>', unsafe_allow_html=True)
    if por == "pareja":
        st.caption("Cada pareja se sigue aunque cambie de lado, reconociéndola por el color de su ropa. "
                   "El porcentaje incluye los momentos entre puntos. Detalles en «Cómo se calcula».")
    else:
        st.caption("El porcentaje es por lado de la pista (mezcla a las dos parejas) e incluye los momentos "
                   "entre puntos. Detalles en «Cómo se calcula».")

    # Momento clave: el cambio más claro, señalado en la gráfica y abierto en el vídeo
    st.markdown('<div class="titulo-seccion">Tiempo en la red a lo largo del partido</div>'
                f'<div class="sub">Porcentaje del tiempo en la zona de red, en tramos de {informe.TRAMO_MIN} minutos. '
                'La franja verde marca el momento clave.</div>', unsafe_allow_html=True)
    st.plotly_chart(g.evolucion(evol, clave=clave, tramo_min=informe.TRAMO_MIN), width="stretch",
                    config={"displayModeBar": False})
    if clave is not None:
        quien = g.NOMBRES[clave["grupo"]]
        sentido = "sube" if clave["despues"] > clave["antes"] else "baja"
        st.markdown(f'<div class="titulo-seccion">📍 Momento clave · minuto {clave["minuto"]}</div>'
                    f'<div class="sub">El tiempo en la red de la <b>{quien.lower()}</b> {sentido} del '
                    f'{clave["antes"]:.0f} % al {clave["despues"]:.0f} %. Así se ve en el vídeo, antes y después.</div>',
                    unsafe_allow_html=True)
        columnas = st.columns(2, gap="large")
        for col, etiqueta, frame_k in zip(columnas, ("Antes", "Después"),
                                          (clave["frame_antes"], clave["frame_despues"])):
            with col:
                seg = int(frame_k / fps)
                img = informe.frame_video(match_id, frame_k)
                if img is not None:
                    st.image(img, caption=f"{etiqueta} · {seg // 60}:{seg % 60:02d}", width="stretch")
                else:
                    st.caption(f"{etiqueta} · {seg // 60}:{seg % 60:02d} (vídeo no disponible en este equipo)")
                st.plotly_chart(g.instante(pos, frame_k, alto=330, por=por, resaltar=clave["grupo"]),
                                width="content", config={"displayModeBar": False}, key=f"clave_{etiqueta}")
        st.markdown(leyenda(grupos), unsafe_allow_html=True)
    st.write("")

    st.markdown(f'<div class="titulo-seccion">Coordinación {"de cada pareja" if por == "pareja" else "de cada lado"} '
                '<span class="beta">experimental</span></div>'
                '<div class="sub">Cuando un jugador sube a la red y su compañero se queda al fondo, se abre un hueco '
                'en el centro de la pista. Cuanto más bajo, mejor.</div>', unsafe_allow_html=True)
    k1, k2 = st.columns(2, gap="medium")
    for col, grupo in zip((k1, k2), grupos):
        col.markdown(tarjeta_coordinacion(grupo, coord.loc[grupo, "pct_descoordinados"],
                                          coord.loc[grupo, "separacion_media_m"]), unsafe_allow_html=True)
    st.write("")

    st.markdown('<div class="titulo-seccion">Dónde han estado los jugadores</div>'
                '<div class="sub">Cuanto más intenso el color, más tiempo. La franja verde es la zona de red.</div>',
                unsafe_allow_html=True)
    filtro = st.radio("Mostrar", ["Todos"] + [g.NOMBRES[x] for x in grupos], horizontal=True,
                      label_visibility="collapsed")
    elegido = next((x for x in grupos if g.NOMBRES[x] == filtro), None)
    datos_mapa = pos if elegido is None else pos[pos[por] == elegido]
    cm1, cm2 = st.columns([1, 1.6])
    with cm1:
        st.plotly_chart(g.mapa_calor(datos_mapa), width="stretch", config={"displayModeBar": False})
    with cm2:
        tr = informe.tramos(match_id)
        if por == "pareja" and not tr.empty:
            st.markdown('<div class="titulo-seccion">Cambios de lado detectados</div>'
                        '<div class="sub">Qué pareja estaba abajo en cada tramo del partido y con qué seguridad '
                        '(% de segundos en que el color de la ropa lo confirma).</div>', unsafe_allow_html=True)
            tabla = tr.assign(
                Desde=(tr["frame_inicio"] / fps / 60).map(lambda m: f"{int(m)}:{int(m % 1 * 60):02d}"),
                Abajo=tr["pareja_cerca"].map(lambda x: f"Pareja {x}"),
                Seguridad=tr["coherencia_pct"].map(lambda c: f"{c:.0f} %"))[["Desde", "Abajo", "Seguridad"]]
            st.dataframe(tabla, hide_index=True, width="stretch")

with tab_momento:
    st.markdown('<div class="sub">Elige un momento y comprueba que los jugadores del minimapa '
                'están donde se les ve en el vídeo.</div>', unsafe_allow_html=True)
    frames = sorted(pos["frame"].unique())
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
        st.plotly_chart(g.instante(pos, frame, por=por), width="content", config={"displayModeBar": False})
        st.markdown(leyenda(grupos), unsafe_allow_html=True)

with tab_metodo:
    st.markdown(f"""
**Qué mide el porcentaje de red**
- El porcentaje del tiempo en que los jugadores de **un lado de la pista** están a menos de
  **{informe.UMBRAL_RED_M:g} m de la red** (algo más de un metro por delante de la línea de saque).
- Cuenta **todo el vídeo con los cuatro jugadores en pista**, incluidos los momentos **entre puntos**.
- Se puede ver **por pareja** o **por lado de la pista**. Por lado, cada lado mezcla a las dos parejas,
  porque cambian de lado durante el partido.

**Cómo se reconoce a cada pareja**
- Una vez por segundo se mide el **color de la ropa** de cada jugador (en el torso, entre hombros y caderas).
- Un algoritmo de agrupación (K-Means) separa los colores en **4 jugadores** y forma las parejas viendo
  **quién comparte lado**: los compañeros siempre, los rivales nunca. Así funciona aunque los compañeros no vistan igual.
- Antes se corrige la **luz de cada lado** de la pista, que es distinta y confundía al algoritmo.
- Se ha comprobado a mano en los dos partidos de prueba: **18 de 18 tramos** entre cambios de lado correctos.

**Qué mide la coordinación (experimental)**
- El porcentaje del tiempo en que, en un mismo lado, **un jugador está en la zona de red y su compañero en el fondo**.
- Solo cuenta si están separados al menos **{informe.SEPARACION_MIN_M:g} m** en profundidad, para no contar
  como descoordinados a dos jugadores a la par justo en la frontera de la zona.

**Cómo de precisa es la medida**
- Error medio de la posición de cada jugador: **{informe.ERROR_MEDIO_M['cerca'] * 100:.0f} cm** en el lado
  cercano y **{informe.ERROR_MEDIO_M['lejos'] * 100:.0f} cm** en el lejano.
- En los partidos de prueba, el porcentaje de red se desvía **menos de 1 punto** del real.
- Los momentos en que no se encuentra a los 4 jugadores **no se usan**: es mejor no dar un dato que dar uno falso.
- La precisión se ha medido con vídeo profesional; con vídeo amateur puede ser menor.
""")