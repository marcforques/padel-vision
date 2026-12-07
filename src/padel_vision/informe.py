"""Backend del informe del partido: datos y cálculos que muestra el frontal.

Solo lee de la capa Gold (DuckDB), nunca de Silver ni de las predicciones en bruto.
No dibuja nada: los gráficos y el diseño están en el frontal (app/).

Casi todos los cálculos se pueden hacer de dos formas, según la columna `por`:
  - por = "pareja": cada pareja, aunque cambie de lado (necesita modelos/parejas.py)
  - por = "lado":   cada lado de la pista (cercano y lejano)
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
SEPARACION_MIN_M = 2.0     # para contar como descoordinados, al menos 2 m de diferencia en profundidad
TRAMO_MIN = 2              # minutos de cada tramo en la evolución
NOMBRES = {"cerca": "lado cercano", "lejos": "lado lejano", "A": "pareja A", "B": "pareja B"}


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


def hay_parejas(match_id: str) -> bool:
    """True si ya se ha ejecutado el seguimiento de parejas para este partido."""
    try:
        return len(_consulta("SELECT 1 FROM fact_tramo WHERE match_id = ? LIMIT 1", [match_id])) > 0
    except duckdb.Error:
        return False


def parejas(match_id: str) -> pd.DataFrame:
    """Color de la ropa de cada pareja (detectado por el modelo)."""
    if not hay_parejas(match_id):
        return pd.DataFrame(columns=["pareja_id", "color_hex"])
    return _consulta("SELECT pareja_id, color_hex FROM dim_pareja WHERE match_id = ? ORDER BY pareja_id",
                     [match_id])


def tramos(match_id: str) -> pd.DataFrame:
    """Tramos del partido entre cambios de lado."""
    if not hay_parejas(match_id):
        return pd.DataFrame()
    return _consulta("SELECT * FROM fact_tramo WHERE match_id = ? ORDER BY tramo_id", [match_id])


def posiciones(match_id: str, fuente: str = "pose") -> pd.DataFrame:
    """Posición de cada jugador en cada frame, con su lado y, si se conoce, su pareja."""
    pos = _consulta("""
        SELECT p.frame, p.t_s, p.puesto_id, d.lado, p.x_m, p.y_m, p.dist_red_m, p.zona, p.confianza
        FROM fact_posicion p JOIN dim_puesto d USING (puesto_id)
        WHERE p.match_id = ? AND p.fuente = ?
        ORDER BY p.frame, p.puesto_id
    """, [match_id, fuente])
    pos["pareja"] = None
    tr = tramos(match_id)
    if not tr.empty:
        i = np.searchsorted(tr["frame_inicio"].to_numpy(), pos["frame"].to_numpy(), side="right") - 1
        cerca = tr["pareja_cerca"].to_numpy()[np.clip(i, 0, len(tr) - 1)]
        otra = np.where(cerca == "A", "B", "A")
        pos["pareja"] = np.where(pos["lado"] == "cerca", cerca, otra)
    return pos


def resumen(match_id: str, pos: pd.DataFrame, por: str = "lado") -> dict:
    """Cifras principales del informe y calidad del análisis."""
    info = _consulta("SELECT fps, n_frames FROM dim_partido WHERE match_id = ?", [match_id]).iloc[0]
    procesados = int(np.ceil(info["n_frames"] / PASO_INFERENCIA))
    validos = pos["frame"].nunique()
    g = pos.groupby(por)
    return {
        "pct_red": (g["zona"].apply(lambda z: (z == "red").mean()) * 100).to_dict(),
        "dist_media_red": g["dist_red_m"].mean().to_dict(),
        "duracion_min": info["n_frames"] / info["fps"] / 60,
        "cobertura_pct": 100 * validos / procesados,
        "frames_validos": validos,
        "frames_procesados": procesados,
    }


def evolucion(pos: pd.DataFrame, por: str = "lado", minutos: int = TRAMO_MIN) -> pd.DataFrame:
    """% del tiempo en red por tramos de `minutos` minutos (una columna por lado o por pareja)."""
    tramo = (pos["t_s"] // (60 * minutos)).astype(int) * minutos
    return (pos.assign(tramo_min=tramo, red=pos["zona"] == "red")
               .groupby(["tramo_min", por])["red"].mean().mul(100).unstack(por))


def coordinacion(pos: pd.DataFrame, separacion_min_m: float = SEPARACION_MIN_M,
                 por: str = "lado") -> pd.DataFrame:
    """Coordinación de los dos jugadores de cada lado (o de cada pareja).

    Están descoordinados cuando uno está en la zona de red y su compañero en el fondo,
    separados al menos `separacion_min_m` metros en profundidad (así no cuentan dos
    jugadores a la par justo en la frontera de la zona).
    """
    ancho = (pos.assign(posicion=pos["puesto_id"].str.split("_").str[1])
                .pivot_table(index=["frame", "lado"], columns="posicion", values="dist_red_m"))
    ancho = ancho.dropna().reset_index()
    if por != "lado":
        grupo = pos.drop_duplicates(["frame", "lado"])[["frame", "lado", por]]
        ancho = ancho.merge(grupo, on=["frame", "lado"])
    separacion = (ancho["izq"] - ancho["der"]).abs()
    zonas_distintas = (ancho["izq"] < UMBRAL_RED_M) != (ancho["der"] < UMBRAL_RED_M)
    ancho["descoordinados"] = zonas_distintas & (separacion >= separacion_min_m)
    ancho["separacion_m"] = separacion
    return (ancho.groupby(por)
                 .agg(pct_descoordinados=("descoordinados", lambda d: 100 * d.mean()),
                      separacion_media_m=("separacion_m", "mean")))


def momento_clave(pos: pd.DataFrame, por: str = "lado") -> dict | None:
    """El cambio más grande en el tiempo en la red entre dos tramos seguidos.

    Devuelve qué grupo cambia, en qué minuto, el % antes y después, y dos frames de ejemplo
    (uno de cada tramo) en los que ese grupo está en la situación típica de cada tramo.
    """
    evol = evolucion(pos, por)
    # Solo tramos con datos suficientes (el último suele estar incompleto y sería ruido)
    tramo = (pos["t_s"] // (60 * TRAMO_MIN)).astype(int) * TRAMO_MIN
    frames_tramo = pos.assign(tramo_min=tramo).groupby("tramo_min")["frame"].nunique()
    evol = evol[frames_tramo.reindex(evol.index) >= 0.5 * frames_tramo.median()]
    if len(evol) < 2:
        return None
    contiguo = pd.Series(evol.index, index=evol.index).diff() == TRAMO_MIN
    saltos = evol.diff()[contiguo]
    if saltos.empty:
        return None
    grupo = saltos.abs().max().idxmax()
    minuto = saltos[grupo].abs().idxmax()
    anterior = evol.index[evol.index.get_loc(minuto) - 1]
    antes, despues = evol.loc[anterior, grupo], evol.loc[minuto, grupo]

    def ejemplo(desde_min: int, zona: str) -> int:
        """Frame del tramo en el que los dos jugadores del grupo están en `zona`."""
        v = pos[(pos["t_s"] >= desde_min * 60) & (pos["t_s"] < (desde_min + TRAMO_MIN) * 60) & (pos[por] == grupo)]
        por_frame = v.groupby("frame")["zona"].agg(lambda z: (z == zona).all())
        candidatos = por_frame[por_frame].index
        frames = candidatos if len(candidatos) else v["frame"].unique()
        return int(sorted(frames)[len(frames) // 2])

    zona_antes, zona_despues = ("red", "fondo") if antes > despues else ("fondo", "red")
    return {"grupo": grupo, "minuto": int(minuto), "antes": float(antes), "despues": float(despues),
            "frame_antes": ejemplo(int(anterior), zona_antes),
            "frame_despues": ejemplo(int(minuto), zona_despues)}


def texto_resumen(res: dict, coord: pd.DataFrame | None = None, clave: dict | None = None) -> str:
    """Resumen en lenguaje natural a partir de las cifras (versión con plantilla)."""
    (g1, v1), (g2, v2) = sorted(res["pct_red"].items())
    n1, n2 = NOMBRES.get(g1, g1), NOMBRES.get(g2, g2)
    dif = v1 - v2
    if abs(dif) < 5:
        texto = (f"Han ocupado la red de forma muy parecida: la {n1} el {v1:.0f} % del tiempo "
                 f"y la {n2} el {v2:.0f} %.") if g1 in ("A", "B") else (
                 f"Los dos lados han ocupado la red de forma muy parecida: el {n1} un {v1:.0f} % del "
                 f"tiempo y el {n2} un {v2:.0f} %.")
    else:
        dominante, otro = ((n1, n2), (n2, n1))[dif < 0]
        texto = (f"La red ha sido más de la {dominante}: {max(v1, v2):.0f} % del tiempo frente al "
                 f"{min(v1, v2):.0f} % de la {otro}.") if g1 in ("A", "B") else (
                 f"El {dominante} ha estado más en la red: {max(v1, v2):.0f} % del tiempo frente al "
                 f"{min(v1, v2):.0f} % del {otro}.")
    if clave is not None:
        sentido = "subió" if clave["despues"] > clave["antes"] else "bajó"
        quien = NOMBRES.get(clave["grupo"], clave["grupo"])
        de = "de la" if clave["grupo"] in ("A", "B") else "del"
        texto += (f" El cambio más claro llega en el minuto {clave['minuto']}, cuando el tiempo en la red "
                  f"{de} {quien} {sentido} del {clave['antes']:.0f} % al {clave['despues']:.0f} %.")
    if coord is not None and not coord.empty:
        valores = coord["pct_descoordinados"]
        if valores.max() < 3:
            texto += " Han subido y bajado casi siempre coordinados."
        elif valores.max() - valores.min() < 3:
            texto += (f" Los dos han pasado alrededor de un {valores.mean():.0f} % del tiempo descoordinados, "
                      f"con un jugador en la red y otro al fondo.")
        else:
            peor = NOMBRES.get(valores.idxmax(), valores.idxmax())
            texto += (f" La {peor} es la que más tiempo pasa descoordinada, con un jugador en la red y otro "
                      f"al fondo ({valores.max():.0f} % del tiempo).") if valores.idxmax() in ("A", "B") else (
                      f" El {peor} es el que más tiempo pasa descoordinado, con un jugador en la red y otro "
                      f"al fondo ({valores.max():.0f} % del tiempo).")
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