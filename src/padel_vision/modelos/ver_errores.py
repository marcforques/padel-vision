"""Dibuja sobre el vídeo los frames con errores grandes, para ver qué ha pasado.

En cada frame dibuja:
  - en amarillo, TODAS las personas que detectó el modelo (con su confianza),
    incluidas las que después se descartaron;
  - en verde, el punto de apoyo del ground truth de cada puesto;
  - en rojo, el punto de apoyo que usó el modelo (pose) para cada puesto.

Las imágenes se guardan en data/errores/ (no se suben al repo: son imágenes de la retransmisión).
"""
import sys
from pathlib import Path

import cv2
import duckdb
import pandas as pd

from padel_vision.pipeline.gold import DB

RAIZ = Path(__file__).resolve().parents[3]
VIDEOS = RAIZ / "data/bronze/padeltracker100"
PREDICCIONES = RAIZ / "data/predicciones"
SALIDA = RAIZ / "data/errores"
SUFIJO = "yolo26s-pose_1920"

AMARILLO, VERDE, ROJO = (0, 220, 255), (0, 200, 0), (0, 0, 255)


def main(partido: str, frames: list[int]) -> None:
    SALIDA.mkdir(parents=True, exist_ok=True)
    pred = pd.read_parquet(PREDICCIONES / f"{partido}_{SUFIJO}.parquet")
    con = duckdb.connect(str(DB), read_only=True)
    pos = con.sql(f"""
        SELECT fuente, frame, puesto_id, u_px, v_px FROM fact_posicion
        WHERE match_id = '{partido}' AND fuente IN ('gt', 'pose')
    """).df()
    con.close()

    cap = cv2.VideoCapture(str(VIDEOS / f"{partido}.mp4"))
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            print(f"No se pudo leer el frame {f}")
            continue
        for _, d in pred[pred["frame"] == f].iterrows():
            x, y, w, h = int(d.bbox_x), int(d.bbox_y), int(d.bbox_w), int(d.bbox_h)
            cv2.rectangle(img, (x, y), (x + w, y + h), AMARILLO, 2)
            cv2.putText(img, f"{d.conf:.2f}", (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, AMARILLO, 2)
        for _, p in pos[pos["frame"] == f].iterrows():
            color, dy = (VERDE, -10) if p.fuente == "gt" else (ROJO, 22)
            centro = (int(p.u_px), int(p.v_px))
            cv2.circle(img, centro, 7, color, -1)
            cv2.putText(img, f"{p.fuente}:{p.puesto_id}", (centro[0] + 10, centro[1] + dy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(img, f"{partido}  frame {f}   amarillo=detecciones  verde=ground truth  rojo=modelo",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        ruta = SALIDA / f"{partido}_f{f:06d}.jpg"
        cv2.imwrite(str(ruta), img)
        print("Guardado", ruta)
    cap.release()


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("Uso: uv run python -m padel_vision.modelos.ver_errores <partido> <frame> [<frame> ...]")
    main(sys.argv[1], [int(a) for a in sys.argv[2:]])