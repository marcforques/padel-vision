"""Backend del informe del partido: todo lo que muestra el frontal sale de aquí.

Solo lee de la capa Gold (DuckDB), nunca de Silver ni de las predicciones en bruto.
El frontal (app/app.py) no hace cálculos: llama a estas funciones y pinta el resultado.
"""
from pathlib import Path

import cv2
import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from padel_vision.vision.pista import ANCHO, LARGO, RED_Y, dibujar_pista

RAIZ = Path(__file__).resolve().parents[2]
DB = RAIZ / "data/gold/padel.duckdb"
VIDEOS = RAIZ / "data/bronze/padeltracker100"
PASO_INFERENCIA = 5        # el modelo procesa 1 de cada 5 frames (ver modelos/inferencia.py)
UMBRAL_RED_M = 5.5         # mismo umbral que en pipeline/gold.py
COBERTURA_MINIMA = 80.0    # por debajo de este % de frames válidos se avisa al usuario
COLORES = {"cerca": "#f2b705", "lejos": "#e4572e"}   # los mismos en gráficos y minimapa


def _consulta(sql: str, params: list | None = None) -> pd.DataFrame:
    with duckdb.connect(str(DB), read_only=True) as con:
        return con.execute(sql, params or []).df()


def partidos() -> pd.DataFrame:
    """Partidos que tienen análisis del modelo."""
    return _consulta("""
        SELECT DISTINCT d.match_id, d.categoria, d.fps, d.n_frames
        FROM dim_partido d JOIN fact_metrica m USING (match_id)
        WHERE m.fuente = 'pose'
        ORDER BY d.match_id
    """)


def posiciones(match_id: str, fuente: str = "pose") -> pd.DataFrame:
    return _consulta("""
        SELECT p.frame, p.t_s, p.puesto_id, d.lado, p.x_m, p.y_m, p.dist_red_m, p.zona, p.confianza
        FROM fact_posicion p JOIN dim_puesto d USING (puesto_id)
        WHERE p.match_id = ? AND p.fuente = ?
        ORDER BY p.frame, p.puesto_id
    """, [match_id, fuente])


def resumen(match_id: str, pos: pd.DataFrame) -> dict:
    """Cifras principales del informe y calidad del análisis."""
    met = _consulta("""
        SELECT lado, pct_red, pct_fondo FROM fact_metrica
        WHERE match_id = ? AND fuente = 'pose'
    """, [match_id]).set_index("lado")
    info = _consulta("SELECT fps, n_frames FROM dim_partido WHERE match_id = ?", [match_id]).iloc[0]
    procesados = int(np.ceil(info["n_frames"] / PASO_INFERENCIA))
    validos = pos["frame"].nunique()
    return {
        "pct_red": met["pct_red"].to_dict(),
        "duracion_min": info["n_frames"] / info["fps"] / 60,
        "cobertura_pct": 100 * validos / procesados,
        "frames_validos": validos,
        "frames_procesados": procesados,
    }


def evolucion(pos: pd.DataFrame, minutos: int = 2) -> pd.DataFrame:
    """% del tiempo en red de cada lado por tramos de `minutos` minutos."""
    tramo = (pos["t_s"] // (60 * minutos)).astype(int) * minutos
    tabla = (pos.assign(tramo_min=tramo, red=pos["zona"] == "red")
                .groupby(["tramo_min", "lado"])["red"].mean().mul(100).unstack("lado"))
    return tabla.rename(columns={"cerca": "Lado cercano", "lejos": "Lado lejano"})


def texto_resumen(res: dict, evol: pd.DataFrame) -> str:
    """Resumen en lenguaje natural a partir de las cifras (versión con plantilla)."""
    cerca, lejos = res["pct_red"].get("cerca", np.nan), res["pct_red"].get("lejos", np.nan)
    dif = cerca - lejos
    if abs(dif) < 5:
        comparacion = "Los dos lados han ocupado la red de forma muy parecida"
    else:
        dominante = "cercano" if dif > 0 else "lejano"
        comparacion = f"Los jugadores del lado {dominante} han estado más en la red ({abs(dif):.0f} puntos más)"
    texto = (f"{comparacion}: los del lado cercano han estado en la red el {cerca:.0f} % del "
             f"tiempo y los del lado lejano, el {lejos:.0f} %.")
    if not evol.empty:
        columna = "Lado cercano"
        if columna in evol:
            serie = evol[columna].dropna()
            if len(serie) >= 2:
                mejor = serie.idxmax()
                texto += (f" El tramo con más presencia en la red del lado cercano "
                          f"empezó en el minuto {mejor} ({serie.max():.0f} %).")
    return texto


def figura_mapa_calor(pos: pd.DataFrame):
    """Mapa de calor de las posiciones sobre la pista, con la zona de red marcada."""
    fig, ax = plt.subplots(figsize=(4, 7.5))
    dibujar_pista(ax)
    h, xb, yb = np.histogram2d(pos["x_m"], pos["y_m"], bins=[20, 40],
                               range=[[0, ANCHO], [0, LARGO]])
    h = np.ma.masked_where(h == 0, h)
    ax.pcolormesh(xb, yb, h.T, cmap="YlOrRd", alpha=0.85, shading="flat")
    for y in (RED_Y - UMBRAL_RED_M, RED_Y + UMBRAL_RED_M):
        ax.plot([0, ANCHO], [y, y], color="#7CFC00", lw=1.5, ls="--")
    ax.text(ANCHO + 0.2, RED_Y, "zona\nde red", color="#3a7d00", va="center", fontsize=8)
    ax.set_title("Dónde han estado los jugadores", fontsize=11)
    fig.tight_layout()
    return fig


def figura_instante(pos: pd.DataFrame, frame: int):
    """Minimapa con la posición de los 4 jugadores en un frame."""
    fig, ax = plt.subplots(figsize=(3, 5.6))
    dibujar_pista(ax)
    f = pos[pos["frame"] == frame]
    colores = f["lado"].map(COLORES)
    ax.scatter(f["x_m"], f["y_m"], s=120, c=colores, edgecolors="black", zorder=3)
    ax.set_xlabel("")
    ax.set_ylabel("")
    fig.tight_layout()
    return fig


def frame_video(match_id: str, frame: int) -> np.ndarray | None:
    """Imagen del vídeo en ese frame (RGB), o None si el vídeo no está disponible."""
    ruta = VIDEOS / f"{match_id}.mp4"
    if not ruta.exists():
        return None
    cap = cv2.VideoCapture(str(ruta))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, img = cap.read()
    cap.release()
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if ok else None