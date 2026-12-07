"""Gráficos del frontal (Plotly): la pista vista desde arriba, mapas de calor y evolución."""
import pandas as pd
import plotly.graph_objects as go

from padel_vision.informe import UMBRAL_RED_M
from padel_vision.vision.pista import ANCHO, DIST_SAQUE_RED, LARGO, RED_Y

# Paleta común a toda la app
FONDO = "#0b1220"
PANEL = "#121c2e"
TEXTO = "#e6edf7"
TEXTO_SUAVE = "#8a9bb4"
PISTA = "#1f4f9c"
LINEAS = "rgba(255,255,255,0.9)"
ACENTO = "#c6f432"            # verde lima (color de la bola)
COLORES = {"cerca": "#ffc83d", "lejos": "#ff6b4a", "A": "#38bdf8", "B": "#c084fc"}
NOMBRES = {"cerca": "Lado cercano", "lejos": "Lado lejano", "A": "Pareja A", "B": "Pareja B"}


def _pista(alto: int, marcar_zona_red: bool = True) -> go.Figure:
    """Pista de pádel vista desde arriba, con sus líneas y la zona de red sombreada."""
    fig = go.Figure()
    # Cristal alrededor y superficie de juego (debajo de los datos); las líneas van encima
    fig.add_shape(type="rect", x0=-0.35, y0=-0.35, x1=ANCHO + 0.35, y1=LARGO + 0.35,
                  line=dict(color="rgba(160,200,255,0.35)", width=2), fillcolor="rgba(0,0,0,0)", layer="below")
    fig.add_shape(type="rect", x0=0, y0=0, x1=ANCHO, y1=LARGO,
                  line=dict(color=LINEAS, width=2), fillcolor=PISTA, layer="below")
    if marcar_zona_red:
        fig.add_shape(type="rect", x0=0, y0=RED_Y - UMBRAL_RED_M, x1=ANCHO, y1=RED_Y + UMBRAL_RED_M,
                      line=dict(width=0), fillcolor="rgba(198,244,50,0.10)", layer="below")
        for y in (RED_Y - UMBRAL_RED_M, RED_Y + UMBRAL_RED_M):
            fig.add_shape(type="line", x0=0, y0=y, x1=ANCHO, y1=y,
                          line=dict(color=ACENTO, width=1.5, dash="dot"))
    # Líneas de saque y central
    for y in (RED_Y - DIST_SAQUE_RED, RED_Y + DIST_SAQUE_RED):
        fig.add_shape(type="line", x0=0, y0=y, x1=ANCHO, y1=y, line=dict(color=LINEAS, width=1.5))
    fig.add_shape(type="line", x0=ANCHO / 2, y0=RED_Y - DIST_SAQUE_RED, x1=ANCHO / 2,
                  y1=RED_Y + DIST_SAQUE_RED, line=dict(color=LINEAS, width=1.5))
    # Red
    fig.add_shape(type="line", x0=-0.35, y0=RED_Y, x1=ANCHO + 0.35, y1=RED_Y,
                  line=dict(color="white", width=4))
    fig.update_xaxes(range=[-0.8, ANCHO + 0.8], visible=False, fixedrange=True)
    fig.update_yaxes(range=[-0.8, LARGO + 0.8], visible=False, fixedrange=True,
                     scaleanchor="x", scaleratio=1)
    fig.update_layout(height=alto, margin=dict(l=0, r=0, t=10, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      showlegend=False, font=dict(color=TEXTO))
    return fig


def mapa_calor(pos: pd.DataFrame, alto: int = 620) -> go.Figure:
    """Dónde han estado los jugadores: densidad de posiciones sobre la pista."""
    fig = _pista(alto)
    escala = [[0.0, "rgba(198,244,50,0)"], [0.15, "rgba(198,244,50,0.35)"],
              [0.5, "rgba(255,200,61,0.75)"], [1.0, "rgba(255,90,60,0.95)"]]
    fig.add_trace(go.Histogram2d(
        x=pos["x_m"], y=pos["y_m"], colorscale=escala, showscale=False,
        xbins=dict(start=0, end=ANCHO, size=0.5), ybins=dict(start=0, end=LARGO, size=0.5),
        zsmooth="best", hoverinfo="skip"))
    fig.add_annotation(x=ANCHO + 0.55, y=RED_Y, text="RED", showarrow=False, textangle=-90,
                       font=dict(color=TEXTO_SUAVE, size=10))
    fig.add_annotation(x=ANCHO / 2, y=-0.6, text="▼ cámara", showarrow=False,
                       font=dict(color=TEXTO_SUAVE, size=10))
    return fig


def instante(pos: pd.DataFrame, frame: int, alto: int = 560, por: str = "lado",
             resaltar: str | None = None) -> go.Figure:
    """Los 4 jugadores en un momento concreto, coloreados por lado o por pareja."""
    fig = _pista(alto)
    fig.update_layout(width=int(alto * 0.55))   # tamaño fijo: la pista no se encoge en columnas estrechas
    f = pos[pos["frame"] == frame]
    for grupo, g in f.groupby(por):
        apagado = resaltar is not None and grupo != resaltar
        fig.add_trace(go.Scatter(
            x=g["x_m"], y=g["y_m"], mode="markers",
            marker=dict(size=20, color=COLORES[grupo], opacity=0.35 if apagado else 1,
                        line=dict(color="white", width=2)),
            hovertemplate=f"{NOMBRES[grupo]}<br>a %{{customdata:.1f}} m de la red<extra></extra>",
            customdata=g["dist_red_m"]))
    return fig


def evolucion(evol: pd.DataFrame, alto: int = 360, clave: dict | None = None, tramo_min: int = 2) -> go.Figure:
    """% del tiempo en la red por tramos del partido (una línea por lado o por pareja).

    Si se pasa el momento clave, se marca en la gráfica con una franja.
    """
    fig = go.Figure()
    if clave is not None:
        fig.add_vrect(x0=clave["minuto"] - tramo_min, x1=clave["minuto"],
                      fillcolor=ACENTO, opacity=0.12, line_width=0)
        fig.add_annotation(x=clave["minuto"] - tramo_min / 2, y=97, text="📍 momento clave", showarrow=False,
                           font=dict(color=ACENTO, size=12))
    for grupo in evol.columns:
        fig.add_trace(go.Scatter(
            x=evol.index, y=evol[grupo], name=NOMBRES[grupo], mode="lines+markers",
            line=dict(color=COLORES[grupo], width=3),
            marker=dict(size=7), hovertemplate="min %{x}: %{y:.0f} % en la red<extra></extra>"))
    fig.update_layout(
        height=alto, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color=TEXTO),
        legend=dict(orientation="h", y=1.12, x=0), hovermode="x unified",
        xaxis=dict(title="minuto del vídeo", gridcolor="rgba(255,255,255,0.06)", zeroline=False),
        yaxis=dict(title="% del tiempo en la red", range=[0, 100], gridcolor="rgba(255,255,255,0.08)",
                   ticksuffix=" %", zeroline=False))
    return fig