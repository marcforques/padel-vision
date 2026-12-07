"""Catálogo de vídeos: una ficha por vídeo con su huella (sha256) y sus características.

Los vídeos no se suben al repo, así que hace falta otra forma de saber con qué datos se
ha hecho cada experimento. La huella sha256 se calcula con el contenido del fichero, de
modo que si el vídeo cambia aunque sea un byte, cambia su id. Cada experimento guarda el
`dataset_id` del vídeo que ha usado (ver modelos/experimentos.py).

El catálogo se guarda en data/catalog.json y sí se sube al repo (no contiene imágenes).

Uso: uv run python -m padel_vision.pipeline.catalogo
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2

RAIZ = Path(__file__).resolve().parents[3]
CATALOGO = RAIZ / "data/catalog.json"

# Carpeta de cada origen de datos y de dónde viene
ORIGENES = {
    "pt100": {
        "carpeta": RAIZ / "data/bronze/padeltracker100",
        "fuente": "PadelTracker100, Zenodo, doi 10.5281/zenodo.14653706, licencia CC BY 4.0",
    },
    "amateur": {
        "carpeta": RAIZ / "data/amateur",
        "fuente": "YouTube, canal Padel Match Point, licencia Creative Commons Atribución",
    },
}
EXTENSIONES = {".mp4", ".mov", ".avi"}


def sha256(ruta: Path, bloque: int = 8 * 1024 * 1024) -> str:
    """Huella del fichero, leyéndolo por bloques para no cargar el vídeo entero en memoria."""
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        while datos := f.read(bloque):
            h.update(datos)
    return h.hexdigest()


def ficha(ruta: Path, origen: str, fuente: str) -> dict:
    """Características del vídeo leídas con OpenCV."""
    cap = cv2.VideoCapture(str(ruta))
    if not cap.isOpened():
        raise ValueError(f"No se puede abrir el vídeo {ruta}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    huella = sha256(ruta)
    return {
        "dataset_id": huella[:12],          # versión corta para mostrar y para MLflow
        "sha256": huella,
        "nombre": ruta.stem,
        "ruta": ruta.relative_to(RAIZ).as_posix(),
        "origen": origen,
        "fuente": fuente,
        "ancho_px": ancho,
        "alto_px": alto,
        "fps": round(fps, 3),
        "n_frames": n_frames,
        "duracion_s": round(n_frames / fps, 1) if fps else None,
        "tamano_mb": round(ruta.stat().st_size / 1e6, 1),
    }


def crear_catalogo() -> list[dict]:
    fichas = []
    for origen, info in ORIGENES.items():
        carpeta = info["carpeta"]
        if not carpeta.exists():
            print(f"  (no existe {carpeta.relative_to(RAIZ)}, se salta)")
            continue
        for ruta in sorted(p for p in carpeta.iterdir() if p.suffix.lower() in EXTENSIONES):
            print(f"  {origen:8s} {ruta.name} ...", flush=True)
            fichas.append(ficha(ruta, origen, info["fuente"]))
    return fichas


def cargar_catalogo() -> dict[str, dict]:
    """Catálogo indexado por nombre del vídeo (por ejemplo '2022_BCN_FinalF_1')."""
    datos = json.loads(CATALOGO.read_text(encoding="utf-8"))
    return {v["nombre"]: v for v in datos["videos"]}


def main():
    print("Calculando la huella de cada vídeo (tarda unos segundos por GB)")
    fichas = crear_catalogo()
    salida = {"generado": datetime.now(timezone.utc).isoformat(timespec="seconds"), "videos": fichas}
    CATALOGO.write_text(json.dumps(salida, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n{len(fichas)} vídeos en {CATALOGO.relative_to(RAIZ)}")
    for v in fichas:
        print(f"  {v['dataset_id']}  {v['origen']:8s} {v['ancho_px']}x{v['alto_px']} "
              f"{v['fps']} fps  {v['duracion_s'] / 60:.1f} min  {v['nombre']}")


if __name__ == "__main__":
    main()