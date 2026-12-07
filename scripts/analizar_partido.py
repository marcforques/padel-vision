"""Analiza un vídeo de pádel desde la terminal y deja los resultados en una carpeta.

Uso:
  uv run python scripts/analizar_partido.py VIDEO SALIDA [--calibracion NOMBRE] [--minutos N] [--paso N]

Ejemplo:
  uv run python scripts/analizar_partido.py data/amateur/amateur_1.mp4 salida/amateur_1 --minutos 10

Antes hay que marcar la pista una vez con:
  uv run python -m padel_vision.vision.marcar_pista data/amateur/amateur_1.mp4

Deja en SALIDA:
  posiciones.csv  posición de cada jugador en metros, frame a frame
  metricas.csv    tiempo en la red y coordinación de cada lado
  frames.csv      datos por frame (brillo, jugadores, confianza) para el análisis de drift
  resumen.json    resumen del análisis
Y añade una línea JSON en logs/analisis.jsonl con el resultado (ok, aviso o error).
"""
import argparse
import sys
import traceback
from pathlib import Path

from padel_vision.analizar import PASO, analizar
from padel_vision.registro import logger_json


def main() -> int:
    parser = argparse.ArgumentParser(description="Análisis táctico de un vídeo de pádel")
    parser.add_argument("video", type=Path, help="ruta del vídeo")
    parser.add_argument("salida", type=Path, help="carpeta donde guardar los resultados")
    parser.add_argument("--calibracion", help="nombre de la calibración en data/calibracion/ (por defecto, el del vídeo)")
    parser.add_argument("--minutos", type=float, help="analizar solo los primeros N minutos")
    parser.add_argument("--paso", type=int, default=PASO, help=f"procesar 1 de cada N frames (por defecto {PASO})")
    args = parser.parse_args()

    log = logger_json("analisis")
    try:
        resumen = analizar(args.video, args.salida, args.calibracion, args.minutos, args.paso)
    except Exception as e:
        log.error("video_procesado", extra={"datos": {"video": args.video.name, "estado": "error",
                                                       "error": f"{type(e).__name__}: {e}"}})
        traceback.print_exc()
        return 1
    nivel = log.warning if resumen["estado"] == "aviso" else log.info
    nivel("video_procesado", extra={"datos": resumen})
    for aviso in resumen["avisos"]:
        print("AVISO:", aviso)
    print(f"\nResultados en {args.salida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())