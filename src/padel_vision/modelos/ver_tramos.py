"""Comprobación visual de las parejas: una imagen del centro de cada tramo.

Genera una lámina con un fotograma de cada tramo y la pareja que el sistema cree que está
abajo (lado cercano). Si en todos los tramos marcados con la misma letra se ve abajo a los
mismos jugadores, el seguimiento de parejas funciona.

La imagen se guarda en data/errores/ (no se sube al repo: son imágenes de la retransmisión).

Uso: uv run python -m padel_vision.modelos.ver_tramos [partido]
"""
import sys
from pathlib import Path

import cv2
import duckdb
import numpy as np

from padel_vision.pipeline.gold import DB

RAIZ = Path(__file__).resolve().parents[3]
VIDEOS = RAIZ / "data/bronze/padeltracker100"
SALIDA = RAIZ / "data/errores"
ANCHO, ALTO, COLUMNAS = 640, 360, 3


def main(partido: str) -> None:
    with duckdb.connect(str(DB), read_only=True) as con:
        tramos = con.execute("SELECT * FROM fact_tramo WHERE match_id = ? ORDER BY tramo_id", [partido]).df()
        n_frames = con.execute("SELECT n_frames FROM dim_partido WHERE match_id = ?", [partido]).fetchone()[0]
    cap = cv2.VideoCapture(str(VIDEOS / f"{partido}.mp4"))
    vinetas = []
    for _, t in tramos.iterrows():
        fin = min(int(t["frame_fin"]), n_frames - 1)
        centro = (int(t["frame_inicio"]) + fin) // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, centro)
        ok, img = cap.read()
        if not ok:
            continue
        img = cv2.resize(img, (ANCHO, ALTO))
        cv2.rectangle(img, (0, 0), (ANCHO, 34), (0, 0, 0), -1)
        texto = f"Tramo {t['tramo_id']}  min {centro / 1800:.1f}  ABAJO: pareja {t['pareja_cerca']}"
        cv2.putText(img, texto, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        vinetas.append(img)
    cap.release()
    while len(vinetas) % COLUMNAS:
        vinetas.append(np.zeros((ALTO, ANCHO, 3), np.uint8))
    filas = [np.hstack(vinetas[i:i + COLUMNAS]) for i in range(0, len(vinetas), COLUMNAS)]
    SALIDA.mkdir(parents=True, exist_ok=True)
    ruta = SALIDA / f"{partido}_tramos.jpg"
    cv2.imwrite(str(ruta), np.vstack(filas))
    print("Lámina guardada en", ruta)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "2022_BCN_FinalF_1")