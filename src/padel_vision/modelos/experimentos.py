"""Experimentos del detector registrados en MLflow.

Compara varias configuraciones del detector (tamaño del modelo, tamaño de imagen y
umbral de confianza) en una muestra de frames de los dos partidos de PadelTracker100.
Cada configuración es un run de MLflow con sus parámetros, el dataset_id de los vídeos
(data/catalog.json) y sus métricas frente a las anotaciones:

  - precision: de los jugadores que el sistema da por buenos, cuántos son reales
  - recall:    de los jugadores reales, cuántos encuentra el sistema
  - error_medio_m: distancia media entre el jugador detectado y el anotado
  - pct_frames_4_jugadores: frames en los que encuentra a los 4 jugadores (2 + 2)
  - ms_por_frame y fps_proceso: velocidad
  - error de la homografía de cada vídeo (validación leave-one-out, Entrega 2)

Un jugador detectado cuenta como acierto si está a menos de 1 m de un jugador anotado
del mismo frame (emparejamiento óptimo, cada anotado solo se puede usar una vez).

Uso:
  uv run python -m padel_vision.modelos.experimentos
  uv run mlflow ui --backend-store-uri sqlite:///mlflow.db     (y abrir http://127.0.0.1:5000)
"""
import time
from pathlib import Path

import cv2
import mlflow
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

from padel_vision.modelos.evaluar import limpiar_detecciones, punto_tobillos
from padel_vision.modelos.inferencia import a_filas
from padel_vision.pipeline.catalogo import cargar_catalogo
from padel_vision.pipeline.gold import ALTURA_TOBILLO_M, PARTIDOS, asignar_puestos, filtrar_pista, proyectar
from padel_vision.vision.camara import calibrar_camara
from padel_vision.vision.pista import calcular_homografia, cargar_calibracion, error_validacion

RAIZ = Path(__file__).resolve().parents[3]
SILVER = RAIZ / "data/silver"
RESULTADOS = RAIZ / "docs/resultados"
TRACKING_URI = f"sqlite:///{(RAIZ / 'mlflow.db').as_posix()}"
EXPERIMENTO = "padel-vision"

N_FRAMES = 150          # frames por partido, repartidos por todo el vídeo
DIST_ACIERTO_M = 1.0    # distancia máxima para que una detección cuente como acierto
CONFIGURACIONES = [     # (pesos, tamaño de imagen, umbral de confianza)
    ("yolo26s-pose.pt", 1280, 0.15),
    ("yolo26s-pose.pt", 1920, 0.15),
    ("yolo26s-pose.pt", 1920, 0.40),
    ("yolo26m-pose.pt", 1920, 0.15),
]


def contexto(partido: str) -> dict:
    """Todo lo que no depende del detector: calibración, anotaciones y frames de la muestra."""
    pts_px, pts_m = cargar_calibracion(partido)
    H, cam = calcular_homografia(pts_px, pts_m), calibrar_camara(pts_px, pts_m)
    gt = pd.read_parquet(SILVER / f"{partido}_pose.parquet")
    frames = np.unique(gt["frame"])
    muestra = frames[np.linspace(0, len(frames) - 1, N_FRAMES, dtype=int)]
    gt = filtrar_pista(proyectar(gt[gt["frame"].isin(muestra)], H, cam))
    return {"H": H, "cam": cam, "gt": gt, "frames": muestra,
            "homografia_error_m": error_validacion(pts_px, pts_m)["error_medio_m"]}


def leer_frames(partido: str, frames: np.ndarray) -> list[np.ndarray]:
    video = RAIZ / cargar_catalogo()[partido]["ruta"]
    cap = cv2.VideoCapture(str(video))
    imagenes = []
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, img = cap.read()
        imagenes.append(img if ok else None)
    cap.release()
    return imagenes


def detectar(modelo: YOLO, imagenes: list, frames: np.ndarray, partido: str,
             imgsz: int, conf: float) -> tuple[pd.DataFrame, float]:
    """Pasa el detector por los frames. Devuelve las detecciones y los ms por frame."""
    modelo.predict(imagenes[0], imgsz=imgsz, verbose=False)   # calentamiento de la GPU
    filas, t0 = [], time.perf_counter()
    for f, img in zip(frames, imagenes):
        if img is None:
            continue
        r = modelo.predict(img, imgsz=imgsz, conf=conf, classes=[0], verbose=False)[0]
        filas.extend(a_filas(r, partido, int(f)))
    ms = 1000 * (time.perf_counter() - t0) / len(frames)
    return pd.DataFrame(filas), ms


def emparejar_con_anotaciones(pred: pd.DataFrame, gt: pd.DataFrame) -> tuple[int, int, int, list[float]]:
    """Aciertos, detecciones, anotados y distancias de los aciertos, frame a frame."""
    aciertos, distancias = 0, []
    for frame, g in gt.groupby("frame"):
        p = pred[pred["frame"] == frame]
        if p.empty:
            continue
        d = np.linalg.norm(p[["x_m", "y_m"]].to_numpy()[:, None] - g[["x_m", "y_m"]].to_numpy()[None], axis=2)
        filas, cols = linear_sum_assignment(d)
        buenos = d[filas, cols] < DIST_ACIERTO_M
        aciertos += int(buenos.sum())
        distancias += d[filas, cols][buenos].tolist()
    return aciertos, len(pred), len(gt), distancias


def evaluar_config(pesos: str, imgsz: int, conf: float, datos: dict) -> dict:
    modelo = YOLO(pesos)
    metricas, total = {}, {"aciertos": 0, "detecciones": 0, "anotados": 0, "frames4": 0, "ms": []}
    distancias = []
    for partido, ctx in datos.items():
        corto = "F" if "FinalF" in partido else "M"
        det, ms = detectar(modelo, ctx["imagenes"], ctx["frames"], partido, imgsz, conf)
        if det.empty:
            pred = pd.DataFrame(columns=["frame", "det_id", "x_m", "y_m"])
        else:
            suelo, _ = punto_tobillos(det)
            pred = proyectar(det, ctx["H"], ctx["cam"], ALTURA_TOBILLO_M, suelo_px=suelo)
            pred, _ = limpiar_detecciones(filtrar_pista(pred))
        a, n_det, n_gt, dist = emparejar_con_anotaciones(pred, ctx["gt"])
        # frames con los 4 jugadores bien repartidos (2 + 2), igual que en Gold
        frames4 = asignar_puestos(pred.assign(ann_id=pred["det_id"]))["frame"].nunique() if len(pred) else 0
        metricas |= {f"precision_{corto}": a / max(n_det, 1), f"recall_{corto}": a / max(n_gt, 1),
                     f"pct_frames_4_jugadores_{corto}": 100 * frames4 / len(ctx["frames"]),
                     f"ms_por_frame_{corto}": ms}
        total["aciertos"] += a
        total["detecciones"] += n_det
        total["anotados"] += n_gt
        total["frames4"] += frames4
        total["ms"].append(ms)
        distancias += dist
    n_frames = sum(len(c["frames"]) for c in datos.values())
    ms = float(np.mean(total["ms"]))
    metricas |= {
        "precision": total["aciertos"] / max(total["detecciones"], 1),
        "recall": total["aciertos"] / max(total["anotados"], 1),
        "error_medio_m": float(np.mean(distancias)) if distancias else float("nan"),
        "pct_frames_4_jugadores": 100 * total["frames4"] / n_frames,
        "ms_por_frame": ms,
        "fps_proceso": 1000 / ms,
    }
    return metricas


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENTO)
    catalogo = cargar_catalogo()

    print("Preparando calibración, anotaciones y frames de la muestra...")
    datos = {}
    for partido in PARTIDOS:
        ctx = contexto(partido)
        ctx["imagenes"] = leer_frames(partido, ctx["frames"])
        datos[partido] = ctx

    resumen = []
    for pesos, imgsz, conf in CONFIGURACIONES:
        nombre = f"{Path(pesos).stem}_{imgsz}_conf{conf}"
        print(f"\n{nombre}")
        with mlflow.start_run(run_name=nombre):
            mlflow.set_tag("fase", "seleccion_detector")
            mlflow.log_params({"modelo": Path(pesos).stem, "imgsz": imgsz, "conf": conf,
                               "frames_por_partido": N_FRAMES, "dist_acierto_m": DIST_ACIERTO_M,
                               "altura_tobillo_m": ALTURA_TOBILLO_M})
            for partido, ctx in datos.items():
                corto = "F" if "FinalF" in partido else "M"
                mlflow.log_param(f"dataset_id_{corto}", catalogo[partido]["dataset_id"])
                mlflow.log_metric(f"homografia_error_m_{corto}", ctx["homografia_error_m"])
            metricas = evaluar_config(pesos, imgsz, conf, datos)
            mlflow.log_metrics(metricas)
        fila = {"configuracion": nombre, **{k: round(metricas[k], 3) for k in
                ("precision", "recall", "error_medio_m", "pct_frames_4_jugadores", "ms_por_frame", "fps_proceso")}}
        print("  ", fila)
        resumen.append(fila)

    tabla = pd.DataFrame(resumen)
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(RESULTADOS / "mlflow_detector.csv", index=False)
    print("\n", tabla.to_string(index=False))
    print(f"\nTabla guardada en {RESULTADOS / 'mlflow_detector.csv'}")
    print("Para verlo en MLflow: uv run mlflow ui --backend-store-uri sqlite:///mlflow.db")


if __name__ == "__main__":
    main()