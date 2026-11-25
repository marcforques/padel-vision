"""Diagnóstico de la detección de jugadores con YOLO26-pose preentrenado.

Compara varias configuraciones (tamaño del modelo y de la imagen) en una muestra de
frames y mide cuántos jugadores detecta DENTRO de la pista, separando el lado cercano
y el lejano a la cámara. Lo ideal es 2 + 2 en cada frame.

Uso: uv run python -m padel_vision.modelos.diagnostico_deteccion
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

RAIZ = Path(__file__).resolve().parents[3]
VIDEOS = RAIZ / "data/bronze/padeltracker100"
CALIBRACION = RAIZ / "data/calibracion"

PARTIDO = "2022_BCN_FinalF_1"
N_FRAMES = 30
CONF = 0.10              # umbral bajo a propósito: queremos ver si "las ve pero duda"
MARGEN_PX = 40           # tolerancia alrededor del contorno de la pista, en píxeles
CONFIGURACIONES = [
    ("yolo26s-pose.pt", 1280),
    ("yolo26s-pose.pt", 1920),
    ("yolo26m-pose.pt", 1280),
    ("yolo26m-pose.pt", 1920),
]


def contorno_pista(partido: str) -> tuple[np.ndarray, float]:
    """Contorno de la pista en la imagen (4 esquinas) y altura en píxeles de la red."""
    puntos = {p["nombre"]: p for p in
              json.loads((CALIBRACION / f"{partido}.json").read_text(encoding="utf-8"))["puntos"]}
    esquinas = ["fondo_cerca_izq", "fondo_cerca_der", "fondo_lejos_der", "fondo_lejos_izq"]
    poligono = np.array([[puntos[n]["u_px"], puntos[n]["v_px"]] for n in esquinas], np.float32)
    # la red está a mitad de camino entre las dos líneas de saque
    v_red = (puntos["saque_cerca_T"]["v_px"] + puntos["saque_lejos_T"]["v_px"]) / 2
    return poligono, v_red


def frames_muestra(ruta_video: Path, n: int) -> list[np.ndarray]:
    """Lee n frames repartidos uniformemente por el vídeo."""
    cap = cv2.VideoCapture(str(ruta_video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for idx in np.linspace(0, total - 1, n, dtype=int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, img = cap.read()
        if ok:
            frames.append(img)
    cap.release()
    return frames


def main():
    poligono, v_red = contorno_pista(PARTIDO)
    frames = frames_muestra(VIDEOS / f"{PARTIDO}.mp4", N_FRAMES)
    print(f"{len(frames)} frames de {PARTIDO}\n")

    filas = []
    for pesos, tam in CONFIGURACIONES:
        modelo = YOLO(pesos)
        modelo.predict(frames[0], imgsz=tam, verbose=False)  # calentamiento de la GPU
        cerca, lejos, completos, conf_lejos = [], [], 0, []
        t0 = time.time()
        for img in frames:
            r = modelo.predict(img, imgsz=tam, conf=CONF, classes=[0], verbose=False)[0]
            n_cerca = n_lejos = 0
            for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                pie = ((x1 + x2) / 2, y2)  # punto inferior central de la caja
                if cv2.pointPolygonTest(poligono, pie, True) < -MARGEN_PX:
                    continue  # fuera de la pista: público, árbitro...
                if pie[1] > v_red:
                    n_cerca += 1
                else:
                    n_lejos += 1
                    conf_lejos.append(c)
            cerca.append(n_cerca)
            lejos.append(n_lejos)
            completos += int(n_cerca == 2 and n_lejos == 2)
        ms = (time.time() - t0) / len(frames) * 1000
        filas.append({
            "modelo": pesos.replace("-pose.pt", ""), "imgsz": tam,
            "cerca_media": np.mean(cerca), "lejos_media": np.mean(lejos),
            "pct_frames_2+2": 100 * completos / len(frames),
            "conf_media_lejos": np.mean(conf_lejos) if conf_lejos else np.nan,
            "ms_por_frame": ms,
        })
        print(f"  {pesos} @ {tam}: hecho")

    print("\nResultados (lo ideal: 2 cerca, 2 lejos, 100 % de frames 2+2):")
    print(pd.DataFrame(filas).round(2).to_string(index=False))


if __name__ == "__main__":
    main()