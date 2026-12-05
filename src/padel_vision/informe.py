"""Backend del informe del partido: datos y cálculos que muestra el frontal.

Solo lee de la capa Gold (DuckDB), nunca de Silver ni de las predicciones en bruto.
No dibuja nada: los gráficos y el diseño están en el frontal (app/).
"""
from pathlib import Path

import cv2
import duckdb
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
DB = RAIZ / "data/gold/padel.duckdb"
VIDEOS = RAIZ / "data/bronze/padeltracker100"
PASO_INFERENCIA = 5        # el modelo procesa 1 de cada 5 frames (ver modelos/inferencia.py)
UMBRAL_RED_M = 5.5         # mismo umbral que en pipeline/gold.py
COBERTURA_MINIMA = 80.0    # por debajo de este % de frames válidos se avisa al usuario
ERROR_MEDIO_M = {"cerca": 0.06, "lejos": 0.12}   # medido en la Entrega 3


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
        "dist_media_red": pos.groupby("lado")["dist_red_m"].mean().to_dict(),
    }


def evolucion(pos: pd.DataFrame, minutos: int = 2) -> pd.DataFrame:
    """% del tiempo en red de cada lado por tramos de `minutos` minutos (columnas: cerca, lejos)."""
    tramo = (pos["t_s"] // (60 * minutos)).astype(int) * minutos
    return (pos.assign(tramo_min=tramo, red=pos["zona"] == "red")
               .groupby(["tramo_min", "lado"])["red"].mean().mul(100).unstack("lado"))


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
    if "cerca" in evol:
        serie = evol["cerca"].dropna()
        if len(serie) >= 2:
            texto += (f" El tramo con más presencia en la red del lado cercano "
                      f"empezó en el minuto {serie.idxmax()} ({serie.max():.0f} %).")
    return texto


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