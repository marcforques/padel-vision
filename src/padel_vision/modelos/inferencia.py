"""Detección de jugadores en los vídeos con YOLO26-pose preentrenado.

Pasa el modelo por los partidos (1 de cada PASO frames) y guarda todo lo que detecta:
caja, confianza y los 17 puntos del cuerpo. No decide nada, el filtrado y la conversión
a metros se hacen después (modelos/evaluar.py). Así el paso caro se ejecuta una sola vez.

Configuración elegida con modelos/diagnostico_deteccion.py:
yolo26s-pose a 1920 px (93 % de frames con los 4 jugadores, 85 ms por frame).

"""
import time
from pathlib import Path

import cv2
import pandas as pd
from ultralytics import YOLO

from padel_vision.pipeline.silver import KEYPOINTS

RAIZ = Path(__file__).resolve().parents[3]
VIDEOS = RAIZ / "data/bronze/padeltracker100"
SALIDA = RAIZ / "data/predicciones"

PESOS = "yolo26s-pose.pt"
IMGSZ = 1920
CONF = 0.15   # umbral bajo: guardamos también las detecciones dudosas y filtramos después
PASO = 5      # 1 de cada 5 frames = 6 frames por segundo de vídeo
FPS = 30.0
PARTIDOS = ["2022_BCN_FinalF_1", "2022_BCN_FinalM_1"]


def a_filas(r, partido: str, frame: int, fps: float = FPS) -> list[dict]:
    """Convierte el resultado de YOLO en un frame en filas: caja, confianza y 17 puntos.

    La usan también modelos/experimentos.py y el CLI scripts/analizar_partido.py, para que
    todos guarden las detecciones exactamente igual.
    """
    filas = []
    cajas = r.boxes.xywh.tolist()             # centro x, centro y, ancho, alto
    confs = r.boxes.conf.tolist()
    kps = r.keypoints.data.tolist()           # 17 x (x, y, confianza) por persona
    for det_id, ((cx, cy, w, h), c, kp) in enumerate(zip(cajas, confs, kps)):
        fila = {"match_id": partido, "frame": frame, "t_s": frame / fps, "det_id": det_id,
                "conf": c, "bbox_x": cx - w / 2, "bbox_y": cy - h / 2, "bbox_w": w, "bbox_h": h}
        for nombre, (x, y, kc) in zip(KEYPOINTS, kp):
            fila[f"{nombre}_x"], fila[f"{nombre}_y"], fila[f"{nombre}_c"] = x, y, kc
        filas.append(fila)
    return filas


def procesar(modelo: YOLO, partido: str) -> pd.DataFrame:
    cap = cv2.VideoCapture(str(VIDEOS / f"{partido}.mp4"))
    if not cap.isOpened():
        raise FileNotFoundError(f"No se encuentra el vídeo de {partido}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    filas, frame, t0 = [], 0, time.time()
    while True:
        if frame % PASO != 0:          # frames que no procesamos: solo avanzamos
            if not cap.grab():
                break
            frame += 1
            continue
        ok, img = cap.read()
        if not ok:
            break
        r = modelo.predict(img, imgsz=IMGSZ, conf=CONF, classes=[0], verbose=False)[0]
        filas.extend(a_filas(r, partido, frame))

        if frame % (PASO * 1000) == 0:
            hecho = frame / total
            mins = (time.time() - t0) / 60
            restante = mins / hecho - mins if hecho > 0 else 0
            print(f"  {partido}: {100 * hecho:5.1f} % | {mins:5.1f} min | quedan ~{restante:.0f} min")
        frame += 1

    cap.release()
    return pd.DataFrame(filas)


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    modelo = YOLO(PESOS)
    for partido in PARTIDOS:
        ruta = SALIDA / f"{partido}_{Path(PESOS).stem}_{IMGSZ}.parquet"
        if ruta.exists():
            print(f"{partido}: ya procesado ({ruta.name}), se omite")
            continue
        print(f"{partido}: procesando...")
        t0 = time.time()
        df = procesar(modelo, partido)
        df.to_parquet(ruta, index=False)
        print(f"{partido}: {df['frame'].nunique()} frames, {len(df)} detecciones, "
              f"{(time.time() - t0) / 60:.1f} min -> {ruta.name}")


if __name__ == "__main__":
    main()