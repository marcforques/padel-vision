"""Experimento de la Entrega 3: baseline frente a pose, evaluados contra el ground truth.

Parte de las detecciones guardadas por modelos/inferencia.py (mismo modelo, mismas
detecciones) y solo cambia el PUNTO DE APOYO de cada jugador:
  - baseline: punto inferior central de la caja (los pies), en el suelo.
  - pose:     punto medio de los tobillos detectados, con la corrección de 12 cm.
              Si ningún tobillo es fiable, usa la caja (y se cuenta cuántas veces pasa).

Después aplica a las dos fuentes el mismo proceso que al ground truth (filtrar fuera de
pista, asignar puestos, zona), las escribe en Gold y las compara con el ground truth
en los mismos frames.

"""
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from padel_vision.pipeline.gold import (
    ALTURA_TOBILLO_M,
    ANCHO,
    DB,
    LARGO,
    PARTIDOS,
    RED_Y,
    asignar_puestos,
    filtrar_pista,
    proyectar,
    zona,
)
from padel_vision.vision.camara import calibrar_camara
from padel_vision.vision.pista import calcular_homografia, cargar_calibracion

RAIZ = Path(__file__).resolve().parents[3]
PREDICCIONES = RAIZ / "data/predicciones"
RESULTADOS = RAIZ / "docs/resultados"
FIGURAS = RAIZ / "docs/img"
SUFIJO = "yolo26s-pose_1920"
CONF_TOBILLO = 0.30   # confianza mínima para fiarse de un tobillo detectado
PASO_INFERENCIA = 5   # debe coincidir con PASO en modelos/inferencia.py
MARGEN_FONDO_M = 0.3  # detrás de las paredes del fondo no puede haber jugadores (fotógrafos...)
ZONA_PARED_M = 1.0    # franja junto a los cristales laterales donde aparecen reflejos


def punto_caja(df: pd.DataFrame) -> np.ndarray:
    """Baseline: punto inferior central de la caja."""
    return np.column_stack([df["bbox_x"] + df["bbox_w"] / 2, df["bbox_y"] + df["bbox_h"]])


def punto_tobillos(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Pose: punto medio de los tobillos fiables; si no hay ninguno, la caja.

    Devuelve los puntos y una máscara de qué filas han tenido que usar la caja.
    """
    xs, ys = [], []
    for lado in ("left", "right"):
        fiable = df[f"{lado}_ankle_c"] >= CONF_TOBILLO
        xs.append(df[f"{lado}_ankle_x"].where(fiable))
        ys.append(df[f"{lado}_ankle_y"].where(fiable))
    x = pd.concat(xs, axis=1).mean(axis=1)
    y = pd.concat(ys, axis=1).mean(axis=1)
    sin_tobillos = x.isna().to_numpy()
    puntos = np.column_stack([x, y])
    puntos[sin_tobillos] = punto_caja(df)[sin_tobillos]
    return puntos, sin_tobillos


def limpiar_detecciones(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Reglas para quedarse con los jugadores entre todo lo que detecta el modelo.

    1. Nadie puede estar detrás de las paredes del fondo: se descartan las detecciones con
       y fuera de [-0,3, 20,3] m (por ejemplo, los fotógrafos detrás del cristal).
    2. Si en un lado hay más de 2 personas, se quedan las 2 más seguras, pero las que están
       pegadas a los cristales laterales van al final de la cola: ahí aparecen los reflejos
       de los jugadores en el cristal, que el modelo detecta con mucha seguridad.
    """
    n0 = len(df)
    df = df[df["y_m"].between(-MARGEN_FONDO_M, LARGO + MARGEN_FONDO_M)].copy()
    n_fondo = n0 - len(df)

    df["lado"] = np.where(df["y_m"] < RED_Y, "cerca", "lejos")
    junto_pared = (df["x_m"] < ZONA_PARED_M) | (df["x_m"] > ANCHO - ZONA_PARED_M)
    df["prioridad"] = df["conf"] - junto_pared.astype(float)   # junto a la pared: siempre detrás
    rango = df.groupby(["frame", "lado"])["prioridad"].rank(method="first", ascending=False)
    descartadas = df[rango > 2]
    df = df[rango <= 2].drop(columns="prioridad")
    return df, {"detras_del_fondo": n_fondo,
                "sobrantes_junto_pared": int((descartadas["prioridad"] < 0).sum()),
                "sobrantes_resto": int((descartadas["prioridad"] >= 0).sum())}


def posiciones(pred: pd.DataFrame, partido: str, metodo: str) -> tuple[pd.DataFrame, dict]:
    pts_px, pts_m = cargar_calibracion(partido)
    H, cam = calcular_homografia(pts_px, pts_m), calibrar_camara(pts_px, pts_m)
    if metodo == "baseline":
        suelo, pct_respaldo = punto_caja(pred), 0.0
        altura = 0.0                     # la parte de abajo de la caja ya es la suela
    else:
        suelo, sin_tobillos = punto_tobillos(pred)
        pct_respaldo = 100 * sin_tobillos.mean()
        altura = ALTURA_TOBILLO_M
    df = proyectar(pred, H, cam, altura, suelo_px=suelo)
    df, descartes = limpiar_detecciones(filtrar_pista(df))
    df = zona(asignar_puestos(df))
    df["fuente"], df["confianza"] = metodo, df["conf"]
    return df, {"pct_usa_caja": pct_respaldo, **descartes}


def escribir_gold(con, df: pd.DataFrame, metodo: str) -> None:
    con.execute("DELETE FROM fact_posicion WHERE fuente = ?", [metodo])
    con.execute("DELETE FROM fact_metrica WHERE fuente = ?", [metodo])
    con.register("pred_df", df)
    con.execute("""
        INSERT INTO fact_posicion
        SELECT match_id, frame, t_s, puesto_id, fuente, u_px, v_px,
               x_m, y_m, dist_red_m, zona, confianza
        FROM pred_df
    """)
    con.unregister("pred_df")
    con.execute("""
        INSERT INTO fact_metrica
        SELECT p.match_id, d.lado, p.fuente,
               round(100 * avg(CASE WHEN p.zona = 'red'   THEN 1 ELSE 0 END), 1),
               round(100 * avg(CASE WHEN p.zona = 'fondo' THEN 1 ELSE 0 END), 1),
               count(DISTINCT p.frame)
        FROM fact_posicion p JOIN dim_puesto d USING (puesto_id)
        WHERE p.fuente = ?
        GROUP BY p.match_id, d.lado, p.fuente
    """, [metodo])


def emparejar(pos: pd.DataFrame) -> pd.DataFrame:
    """Empareja cada jugador del modelo con el jugador real de su mismo lado.

    Las etiquetas izquierda/derecha se deciden por la coordenada x, y cuando los dos
    jugadores de un lado están uno delante del otro (misma x) la etiqueta es arbitraria.
    Por eso, en cada lado se prueban las dos asignaciones posibles y se elige la que
    da menor distancia total (emparejamiento óptimo entre 2 y 2).
    """
    claves = ["match_id", "frame", "lado"]
    ancho = pos.pivot_table(index=claves + ["fuente"], columns="posicion",
                            values=["x_m", "y_m", "dist_red_m", "zona"], aggfunc="first")
    ancho.columns = [f"{v}_{p}" for v, p in ancho.columns]
    ancho = ancho.reset_index()
    gt = ancho[ancho["fuente"] == "gt"].drop(columns="fuente")
    mod = ancho[ancho["fuente"] != "gt"]
    m = mod.merge(gt, on=claves, suffixes=("", "_gt"))

    def dist(a, b):
        return np.hypot(m[f"x_m_{a}"] - m[f"x_m_{b}_gt"], m[f"y_m_{a}"] - m[f"y_m_{b}_gt"])

    cruzado = (dist("izq", "der") + dist("der", "izq")) < (dist("izq", "izq") + dist("der", "der"))
    filas = []
    for propio, directo, cruce in [("izq", "izq", "der"), ("der", "der", "izq")]:
        real = np.where(cruzado, cruce, directo)
        def col_gt(v):
            return np.where(real == "izq", m[f"{v}_izq_gt"], m[f"{v}_der_gt"])
        filas.append(pd.DataFrame({
            "match_id": m["match_id"], "fuente": m["fuente"], "lado": m["lado"], "frame": m["frame"],
            "error_m": np.hypot(m[f"x_m_{propio}"] - col_gt("x_m"), m[f"y_m_{propio}"] - col_gt("y_m")),
            "error_dist_red_m": m[f"dist_red_m_{propio}"] - col_gt("dist_red_m"),
            "dist_red_gt": col_gt("dist_red_m"),
            "zona_modelo": m[f"zona_{propio}"], "zona_gt": col_gt("zona"),
            "etiqueta_cruzada": cruzado,
        }))
    return pd.concat(filas, ignore_index=True)


def evaluar(con) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compara cada fuente con el ground truth en los frames que procesó el modelo."""
    # Frames que el modelo procesó y en los que el ground truth es válido (2 + 2)
    n_gt = con.sql(f"""
        SELECT match_id, count(DISTINCT frame) AS n
        FROM fact_posicion
        WHERE fuente = 'gt' AND frame % {PASO_INFERENCIA} = 0
        GROUP BY match_id
    """).df().set_index("match_id")["n"]

    # Posiciones del modelo y del ground truth en los mismos frames
    pos = con.sql("""
        SELECT p.match_id, p.fuente, p.frame, d.lado, d.posicion, p.x_m, p.y_m,
               p.dist_red_m, p.zona
        FROM fact_posicion p JOIN dim_puesto d USING (puesto_id)
    """).df()
    pares = emparejar(pos)

    # 1. Calidad de la posición
    filas = []
    for (partido, fuente, lado), g in pares.groupby(["match_id", "fuente", "lado"]):
        filas.append({
            "match_id": partido, "fuente": fuente, "lado": lado,
            "cobertura_pct": 100 * g["frame"].nunique() / n_gt[partido],
            "error_medio_m": g["error_m"].mean(),
            "error_p90_m": g["error_m"].quantile(0.9),
            "error_max_m": g["error_m"].max(),
            "sesgo_dist_red_m": g["error_dist_red_m"].mean(),
            "acierto_zona_pct": 100 * (g["zona_modelo"] == g["zona_gt"]).mean(),
            "pct_etiqueta_cruzada": 100 * g["etiqueta_cruzada"].mean(),
        })
    metricas = pd.DataFrame(filas)

    # 2. Métrica del producto: % del tiempo en red, en los mismos frames para gt y modelo
    metrica = (pares.assign(red_gt=pares["zona_gt"] == "red", red_modelo=pares["zona_modelo"] == "red")
                    .groupby(["fuente", "match_id", "lado"])[["red_gt", "red_modelo"]].mean()
                    .mul(100).round(1)
                    .rename(columns={"red_gt": "pct_red_gt", "red_modelo": "pct_red_modelo"})
                    .reset_index())
    metrica["diferencia_puntos"] = (metrica["pct_red_modelo"] - metrica["pct_red_gt"]).round(1)
    return metricas, metrica, pares


def figura_errores(pares: pd.DataFrame) -> Path:
    """Error medio según la distancia del jugador a la red y el lado de la pista."""
    bins = np.arange(0, 11, 1.0)
    fig, ejes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, (lado, g) in zip(ejes, pares.groupby("lado")):
        for fuente, color in [("baseline", "#999999"), ("pose", "#1f77b4")]:
            gf = g[g["fuente"] == fuente]
            medias = gf.groupby(pd.cut(gf["dist_red_gt"], bins), observed=False)["error_m"].mean()
            ax.plot(bins[:-1] + 0.5, medias.to_numpy(), marker="o", color=color, label=fuente)
        ax.axvline(5.5, color="black", ls="--", lw=1, label="umbral red 5,5 m")
        ax.set_title(f"Lado {lado}")
        ax.set_xlabel("distancia real a la red (m)")
        ax.legend()
    ejes[0].set_ylabel("error medio de posición (m)")
    plt.tight_layout()
    ruta = FIGURAS / "error_posicion_por_distancia.png"
    plt.savefig(ruta, dpi=120)
    return ruta


def main():
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    FIGURAS.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB))
    respaldo = []
    for metodo in ("baseline", "pose"):
        todas = []
        for partido in PARTIDOS:
            pred = pd.read_parquet(PREDICCIONES / f"{partido}_{SUFIJO}.parquet")
            pred["ann_id"] = pred["det_id"]          # asignar_puestos cuenta por esta columna
            df, info = posiciones(pred, partido, metodo)
            df["match_id"] = partido
            todas.append(df)
            respaldo.append({"match_id": partido, "fuente": metodo, **info})
        escribir_gold(con, pd.concat(todas, ignore_index=True), metodo)
        print(f"{metodo}: escrito en Gold")

    metricas, metrica, pares = evaluar(con)
    con.close()

    pd.set_option("display.width", 160)
    print("\n1. Calidad de la posición (frente al ground truth, mismos frames y puestos):")
    print(metricas.round(2).to_string(index=False))
    print("\n2. Métrica del producto: % del tiempo en la zona de red (mismos frames):")
    print(metrica.to_string(index=False))
    print("\n3. Limpieza de detecciones y uso de la caja como respaldo en la pose:")
    print(pd.DataFrame(respaldo).round(2).to_string(index=False))

    metricas.round(3).to_csv(RESULTADOS / "e3_calidad_posicion.csv", index=False)
    metrica.to_csv(RESULTADOS / "e3_metrica_red.csv", index=False)
    peores = pares.sort_values("error_m", ascending=False).head(50)
    peores.round(3).to_csv(RESULTADOS / "e3_peores_errores.csv", index=False)
    print("\nFigura:", figura_errores(pares))
    print("Resultados en", RESULTADOS)


if __name__ == "__main__":
    main()