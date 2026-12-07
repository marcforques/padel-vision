"""Seguir a cada pareja aunque cambie de lado, por el color de la ropa.

1. Una vez por segundo, para cada jugador situado por el modelo, se recorta el torso
   (entre los hombros y las caderas que da la pose) y se calcula su color mediano.
2. K-Means agrupa esos colores en 4 grupos, uno por jugador. Después se miran qué jugadores
   aparecen juntos en el mismo lado: los compañeros siempre, los rivales nunca. Así se forman
   las parejas aunque los dos compañeros no vistan igual.
3. En cada segundo se mira qué pareja está en el lado cercano. Como las parejas solo
   cambian de lado entre juegos, el resultado se suaviza en el tiempo y se divide el
   partido en tramos (entre cambios de lado).
4. Los tramos y el color de cada pareja se guardan en Gold (fact_tramo y dim_pareja).

Uso: uv run python -m padel_vision.modelos.parejas
"""
from pathlib import Path

import cv2
import duckdb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from padel_vision.modelos.evaluar import PREDICCIONES, SUFIJO, punto_tobillos
from padel_vision.pipeline.gold import DB, PARTIDOS

RAIZ = Path(__file__).resolve().parents[3]
VIDEOS = RAIZ / "data/bronze/padeltracker100"
CADA_FRAMES = 30          # una muestra por segundo (30 fps)
CONF_PUNTO = 0.3          # confianza mínima de hombros y caderas para recortar el torso
DIST_MAX_PX = 25          # distancia máxima para emparejar una posición de Gold con su detección
VENTANA_S = 31            # suavizado: mayoría en una ventana de 31 segundos
TRAMO_MIN_S = 20          # un cambio de lado no puede durar menos de 20 s entre dos cambios
TORSO = ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]


def muestras(partido: str) -> pd.DataFrame:
    """Posiciones del modelo (Gold) en los frames de muestra, con la caja del torso de su detección."""
    with duckdb.connect(str(DB), read_only=True) as con:
        pos = con.execute("""
            SELECT p.frame, d.lado, p.puesto_id, p.u_px, p.v_px
            FROM fact_posicion p JOIN dim_puesto d USING (puesto_id)
            WHERE p.match_id = ? AND p.fuente = 'pose' AND p.frame % ? = 0
        """, [partido, CADA_FRAMES]).df()
    pred = pd.read_parquet(PREDICCIONES / f"{partido}_{SUFIJO}.parquet")
    pred = pred[pred["frame"] % CADA_FRAMES == 0].copy()
    suelo, _ = punto_tobillos(pred)
    pred["u_det"], pred["v_det"] = suelo[:, 0], suelo[:, 1]

    filas = []
    for frame, g in pos.groupby("frame"):
        dets = pred[pred["frame"] == frame]
        for _, p in g.iterrows():
            d = np.hypot(dets["u_det"] - p["u_px"], dets["v_det"] - p["v_px"])
            if d.empty or d.min() > DIST_MAX_PX:
                continue
            det = dets.loc[d.idxmin()]
            if any(det[f"{k}_c"] < CONF_PUNTO for k in TORSO):
                continue
            xs = [det[f"{k}_x"] for k in TORSO]
            y1 = (det["left_shoulder_y"] + det["right_shoulder_y"]) / 2
            y2 = (det["left_hip_y"] + det["right_hip_y"]) / 2
            if np.isnan(xs + [y1, y2]).any():
                continue
            filas.append({"frame": frame, "lado": p["lado"], "puesto_id": p["puesto_id"],
                          "x1": min(xs), "x2": max(xs), "y1": y1, "y2": y2})
    return pd.DataFrame(filas)


def colores(partido: str, m: pd.DataFrame) -> pd.DataFrame:
    """Color mediano del torso (en espacio Lab) de cada muestra, leyendo el vídeo una vez."""
    cap = cv2.VideoCapture(str(VIDEOS / f"{partido}.mp4"))
    frames = set(m["frame"])
    ultimo = max(frames)
    lab, frame = {}, 0
    while frame <= ultimo:
        if frame not in frames:
            if not cap.grab():
                break
            frame += 1
            continue
        ok, img = cap.read()
        if not ok:
            break
        img_lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        for i, r in m[m["frame"] == frame].iterrows():
            ancho, alto = r["x2"] - r["x1"], r["y2"] - r["y1"]
            if ancho < 4 or alto < 6:
                continue
            x1, x2 = int(r["x1"] + 0.15 * ancho), int(r["x2"] - 0.15 * ancho)
            y1, y2 = int(r["y1"] + 0.15 * alto), int(r["y2"] - 0.15 * alto)
            recorte = img_lab[max(y1, 0):y2, max(x1, 0):x2].reshape(-1, 3)
            if len(recorte) >= 10:
                lab[i] = np.median(recorte, axis=0)
        frame += 1
    cap.release()
    out = m.loc[list(lab)].copy()
    out[["L", "a", "b"]] = np.array(list(lab.values()))
    return out


def tramos(c: pd.DataFrame, partido: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Agrupa los colores en dos parejas y divide el partido en tramos entre cambios de lado."""
    # Cada lado de la pista tiene su propia luz (distancia, ángulo, cristal). Para que K-Means
    # separe camisetas y no lados, a cada color se le resta el color mediano de su lado:
    # como las dos parejas pasan por los dos lados, esa mediana es "la luz del lado".
    lab = c[["L", "a", "b"]]
    corregido = lab - lab.groupby(c["lado"]).transform("median")
    km = KMeans(n_clusters=4, n_init=10, random_state=0).fit(corregido)
    c = c.assign(jugador=km.labels_)

    # Qué "jugadores" (grupos de color) aparecen juntos en el mismo lado
    juntos = np.zeros((4, 4))
    for jug in c.groupby(["frame", "lado"])["jugador"].apply(list):
        if len(jug) == 2 and jug[0] != jug[1]:
            juntos[jug[0], jug[1]] += 1
            juntos[jug[1], jug[0]] += 1
    opciones = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]
    mejor = max(opciones, key=lambda o: juntos[o[0]] + juntos[o[1]])
    pareja_de = {mejor[0][0]: 0, mejor[0][1]: 0, mejor[1][0]: 1, mejor[1][1]: 1}
    c["grupo"] = c["jugador"].map(pareja_de)
    total = juntos[np.triu_indices(4, 1)].sum()
    pureza = 100 * (juntos[mejor[0]] + juntos[mejor[1]]) / total if total else np.nan

    # Qué pareja está en el lado cercano en cada segundo (voto de sus dos jugadores)
    voto = (c[c["lado"] == "cerca"].groupby("frame")["grupo"].agg(["mean", "size"]))
    voto = voto[(voto["size"] == 2) & voto["mean"].isin([0.0, 1.0])]["mean"]
    serie = voto.reindex(range(0, int(c["frame"].max()) + 1, CADA_FRAMES))
    suave = serie.rolling(VENTANA_S, center=True, min_periods=5).mean().round()
    suave = suave.ffill().bfill()

    # Tramos y eliminación de tramos demasiado cortos (no puede haber dos cambios de lado tan seguidos)
    t = (suave != suave.shift()).cumsum()
    tr = (pd.DataFrame({"frame": suave.index, "pareja_cerca": suave.values, "t": t.values})
            .groupby("t").agg(frame_inicio=("frame", "min"), frame_fin=("frame", "max"),
                               pareja_cerca=("pareja_cerca", "first")))
    while len(tr) > 1 and ((tr["frame_fin"] - tr["frame_inicio"]) / 30 < TRAMO_MIN_S).any():
        i = ((tr["frame_fin"] - tr["frame_inicio"])).idxmin()
        pos_i = tr.index.get_loc(i)
        vecino = tr.index[pos_i - 1] if pos_i > 0 else tr.index[pos_i + 1]
        tr.loc[vecino, "frame_inicio"] = min(tr.loc[vecino, "frame_inicio"], tr.loc[i, "frame_inicio"])
        tr.loc[vecino, "frame_fin"] = max(tr.loc[vecino, "frame_fin"], tr.loc[i, "frame_fin"])
        tr = tr.drop(i)
        tr = tr.groupby((tr["pareja_cerca"] != tr["pareja_cerca"].shift()).cumsum()).agg(
            frame_inicio=("frame_inicio", "min"), frame_fin=("frame_fin", "max"),
            pareja_cerca=("pareja_cerca", "first"))
    tr = tr.reset_index(drop=True)
    ultimo = int(suave.index.max()) + CADA_FRAMES - 1
    tr["frame_fin"] = (tr["frame_inicio"].shift(-1) - 1).fillna(ultimo).astype(int)   # tramos sin huecos

    # Coherencia: % de segundos del tramo en que el voto sin suavizar coincide con el tramo
    coh = []
    for _, r in tr.iterrows():
        v = voto[(voto.index >= r["frame_inicio"]) & (voto.index <= r["frame_fin"])]
        coh.append(100 * (v == r["pareja_cerca"]).mean() if len(v) else np.nan)
    tr["coherencia_pct"] = coh

    nombres = {0: "A", 1: "B"} if tr.loc[0, "pareja_cerca"] == 0 else {0: "B", 1: "A"}  # A empieza abajo
    tr["pareja_cerca"] = tr["pareja_cerca"].astype(int).map(nombres)
    tr.insert(0, "tramo_id", range(1, len(tr) + 1))
    tr.insert(0, "match_id", partido)

    parejas = []
    for g in (0, 1):
        centro = c.loc[c["grupo"] == g, ["L", "a", "b"]].median().to_numpy()   # color real, sin corregir
        bgr = cv2.cvtColor(np.uint8([[centro]]), cv2.COLOR_LAB2BGR)[0, 0]
        parejas.append({"match_id": partido, "pareja_id": nombres[g],
                        "color_hex": "#{:02x}{:02x}{:02x}".format(bgr[2], bgr[1], bgr[0]),
                        "n_muestras": int((c["grupo"] == g).sum())})
    parejas = pd.DataFrame(parejas)
    parejas["pureza_pct"] = pureza
    return tr, parejas


def guardar(tr: pd.DataFrame, parejas: pd.DataFrame) -> None:
    with duckdb.connect(str(DB)) as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS dim_pareja (
                match_id VARCHAR, pareja_id VARCHAR, color_hex VARCHAR, n_muestras INTEGER,
                PRIMARY KEY (match_id, pareja_id))""")
        con.execute("""
            CREATE TABLE IF NOT EXISTS fact_tramo (
                match_id VARCHAR, tramo_id INTEGER, frame_inicio INTEGER, frame_fin INTEGER,
                pareja_cerca VARCHAR, coherencia_pct DOUBLE,
                PRIMARY KEY (match_id, tramo_id))""")
        partido = tr["match_id"].iloc[0]
        for tabla in ("dim_pareja", "fact_tramo"):
            con.execute(f"DELETE FROM {tabla} WHERE match_id = ?", [partido])
        con.register("p", parejas)
        con.execute("INSERT INTO dim_pareja SELECT match_id, pareja_id, color_hex, n_muestras FROM p")
        con.register("t", tr)
        con.execute("""INSERT INTO fact_tramo SELECT match_id, tramo_id, frame_inicio, frame_fin,
                       pareja_cerca, coherencia_pct FROM t""")


def main():
    for partido in PARTIDOS:
        print(f"\n{partido}: buscando torsos...")
        m = muestras(partido)
        print(f"  {len(m)} jugadores con torso visible. Leyendo colores del vídeo...")
        c = colores(partido, m)
        tr, parejas = tramos(c, partido)
        guardar(tr, parejas)
        print(f"  Pureza del emparejamiento: {parejas['pureza_pct'].iloc[0]:.1f} % "
              "(veces en que los dos jugadores de un lado resultan ser compañeros)")
        print("  Parejas:")
        print(parejas.drop(columns="pureza_pct").to_string(index=False))
        reparto = parejas["n_muestras"] / parejas["n_muestras"].sum()
        if reparto.min() < 0.35:
            print("  AVISO: los dos grupos están muy descompensados; puede que el color no separe bien a las parejas.")
        if len(tr) == 1 and tr["frame_fin"].iloc[0] > 10 * 1800:
            print("  AVISO: un solo tramo en más de 10 minutos; lo normal es que haya cambios de lado.")
        print("  Tramos (entre cambios de lado):")
        vista = tr.assign(inicio_min=(tr["frame_inicio"] / 1800).round(1),
                          duracion_min=((tr["frame_fin"] - tr["frame_inicio"] + 1) / 1800).round(1))
        print(vista[["tramo_id", "inicio_min", "duracion_min", "pareja_cerca", "coherencia_pct"]]
              .round(1).to_string(index=False))


if __name__ == "__main__":
    main()