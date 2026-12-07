"""Análisis completo de un vídeo nuevo: de los fotogramas a las métricas tácticas.

Es el mismo proceso que siguen los partidos de PadelTracker100 en el pipeline (detección,
tobillos, metros, filtros, puestos y zona), pero para un vídeo cualquiera y sin anotaciones.
Usa las mismas funciones del paquete, así que un vídeo nuevo se analiza exactamente igual.

Lo llama el CLI (scripts/analizar_partido.py). Cada etapa se cronometra y el resumen se
escribe como una línea JSON en logs/analisis.jsonl (ver registro.py).
"""
import json
import time
from pathlib import Path

import cv2
import pandas as pd
from ultralytics import YOLO
from ultralytics import __version__ as version_yolo

from padel_vision.informe import coordinacion
from padel_vision.modelos.evaluar import limpiar_detecciones, punto_tobillos
from padel_vision.modelos.inferencia import a_filas
from padel_vision.pipeline.catalogo import sha256
from padel_vision.pipeline.gold import ALTURA_TOBILLO_M, asignar_puestos, filtrar_pista, proyectar, zona
from padel_vision.vision.camara import calibrar_camara
from padel_vision.vision.pista import calcular_homografia, cargar_calibracion, error_validacion

PESOS = "yolo26s-pose.pt"   # configuración elegida con los experimentos de MLflow
IMGSZ = 1920
CONF = 0.15
PASO = 5

# Umbrales de alerta: por debajo o por encima, el resultado se marca para revisar
MIN_PCT_FRAMES_4 = 90.0     # % mínimo de frames con los 4 jugadores
MAX_ERROR_HOMOGRAFIA_M = 0.30


def info_video(video: Path) -> dict:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"No se puede abrir el vídeo {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    info = {"fps_video": round(fps, 3), "n_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "ancho_px": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "alto_px": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    cap.release()
    info["duracion_s"] = round(info["n_frames"] / fps, 1)
    return info


def calibrar(nombre: str, ancho_px: int, alto_px: int) -> dict:
    """Homografía, modelo de cámara y error de la homografía a partir de los puntos marcados."""
    pts_px, pts_m = cargar_calibracion(nombre)
    H = calcular_homografia(pts_px, pts_m)
    cam = calibrar_camara(pts_px, pts_m, ancho_px, alto_px)
    # la validación leave-one-out necesita al menos 5 puntos (4 para la homografía + 1 para probar)
    error = error_validacion(pts_px, pts_m)["error_medio_m"] if len(pts_px) >= 5 else None
    return {"H": H, "cam": cam, "n_puntos": len(pts_px), "homografia_error_m": error,
            "camara_altura_m": round(float(cam.centro[2]), 2)}


def detectar(modelo, video: Path, nombre: str, fps: float, paso: int, max_frames: int | None,
             imgsz: int, conf: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pasa el detector por 1 de cada `paso` frames.

    Devuelve las detecciones y una tabla por frame con el brillo de la imagen, que sirve
    para comparar las condiciones de grabación entre vídeos (drift).
    """
    cap = cv2.VideoCapture(str(video))
    filas, frames, frame = [], [], 0
    while max_frames is None or frame < max_frames:
        if frame % paso:
            if not cap.grab():
                break
            frame += 1
            continue
        ok, img = cap.read()
        if not ok:
            break
        r = modelo.predict(img, imgsz=imgsz, conf=conf, classes=[0], verbose=False)[0]
        nuevas = a_filas(r, nombre, frame, fps)
        filas.extend(nuevas)
        frames.append({"frame": frame, "brillo": float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean()),
                       "n_detecciones": len(nuevas)})
        frame += 1
    cap.release()
    return pd.DataFrame(filas), pd.DataFrame(frames)


def posiciones(det: pd.DataFrame, calib: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """De detecciones a jugadores en metros, con las mismas reglas que en el pipeline.

    Devuelve los jugadores que quedan tras los filtros (para estadísticas por frame) y
    las posiciones finales en frames con 2 + 2 jugadores (para las métricas).
    """
    if det.empty:
        vacio = pd.DataFrame(columns=["frame", "conf", "bbox_h", "x_m", "y_m"])
        return vacio, vacio
    suelo, _ = punto_tobillos(det)
    df = proyectar(det, calib["H"], calib["cam"], ALTURA_TOBILLO_M, suelo_px=suelo)
    jugadores, _ = limpiar_detecciones(filtrar_pista(df))
    pos = zona(asignar_puestos(jugadores.assign(ann_id=jugadores["det_id"])))
    return jugadores, pos


def metricas(pos: pd.DataFrame) -> pd.DataFrame:
    """Tiempo en la zona de red y coordinación de cada lado de la pista."""
    if pos.empty:
        return pd.DataFrame(columns=["lado", "pct_red", "pct_fondo", "dist_media_red_m", "pct_descoordinados"])
    m = pos.groupby("lado").agg(pct_red=("zona", lambda z: 100 * (z == "red").mean()),
                                dist_media_red_m=("dist_red_m", "mean"))
    m["pct_fondo"] = 100 - m["pct_red"]
    m = m.join(coordinacion(pos, por="lado")[["pct_descoordinados"]])
    return m.reset_index().round(2)[["lado", "pct_red", "pct_fondo", "dist_media_red_m", "pct_descoordinados"]]


def analizar(video: Path, salida: Path, calibracion: str | None = None, minutos: float | None = None,
             paso: int = PASO, pesos: str = PESOS, imgsz: int = IMGSZ, conf: float = CONF) -> dict:
    """Analiza un vídeo y deja en `salida/` los CSV de posiciones, métricas y frames.

    Devuelve el resumen que se escribe en el log (estado ok, aviso o error).
    """
    nombre = calibracion or video.stem
    etapas, t = {}, time.perf_counter()
    resumen = {"video": video.name, "modelo": Path(pesos).stem, "version_ultralytics": version_yolo,
               "imgsz": imgsz, "conf": conf, "paso": paso}

    resumen["video_id"] = sha256(video)[:12]
    resumen |= info_video(video)
    etapas["lectura_s"] = time.perf_counter() - t

    t = time.perf_counter()
    calib = calibrar(nombre, resumen["ancho_px"], resumen["alto_px"])
    resumen |= {k: calib[k] for k in ("n_puntos", "homografia_error_m", "camara_altura_m")}
    etapas["calibracion_s"] = time.perf_counter() - t

    t = time.perf_counter()
    max_frames = int(minutos * 60 * resumen["fps_video"]) if minutos else None
    det, frames = detectar(YOLO(pesos), video, nombre, resumen["fps_video"], paso, max_frames, imgsz, conf)
    etapas["deteccion_s"] = time.perf_counter() - t

    t = time.perf_counter()
    jugadores, pos = posiciones(det, calib)
    etapas["posiciones_s"] = time.perf_counter() - t

    t = time.perf_counter()
    tabla = metricas(pos)
    etapas["metricas_s"] = time.perf_counter() - t

    # Estadísticas por frame (sirven para el análisis de drift)
    por_frame = jugadores.groupby("frame").agg(n_jugadores=("conf", "size"), conf_media=("conf", "mean"),
                                               altura_media_px=("bbox_h", "mean"))
    frames = frames.merge(por_frame, on="frame", how="left").fillna({"n_jugadores": 0})
    frames["completo"] = frames["frame"].isin(pos["frame"])
    frames.insert(0, "video_id", resumen["video_id"])

    salida.mkdir(parents=True, exist_ok=True)
    columnas = ["frame", "t_s", "puesto_id", "lado", "x_m", "y_m", "dist_red_m", "zona", "conf"]
    pos.reindex(columns=columnas).to_csv(salida / "posiciones.csv", index=False)
    tabla.to_csv(salida / "metricas.csv", index=False)
    frames.to_csv(salida / "frames.csv", index=False)

    n = len(frames)
    resumen |= {
        "frames_procesados": n,
        "fps_proceso": round(n / etapas["deteccion_s"], 2) if n else 0,
        "jugadores_medios_por_frame": round(float(frames["n_jugadores"].mean()), 2) if n else 0,
        "pct_frames_4_jugadores": round(100 * frames["completo"].mean(), 1) if n else 0,
        "etapas_s": {k: round(v, 2) for k, v in etapas.items()},
        "pct_red": dict(zip(tabla["lado"], tabla["pct_red"])),
    }
    resumen["avisos"] = avisos(resumen)
    resumen["estado"] = "aviso" if resumen["avisos"] else "ok"
    (salida / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    return resumen


def avisos(resumen: dict) -> list[str]:
    """Mensajes accionables si el análisis puede no ser fiable."""
    lista = []
    if resumen["pct_frames_4_jugadores"] < MIN_PCT_FRAMES_4:
        lista.append(f"Solo se localiza a los 4 jugadores en el {resumen['pct_frames_4_jugadores']} % de los frames "
                     f"(mínimo {MIN_PCT_FRAMES_4:.0f} %). Revisa que la cámara vea la pista entera o sube la resolución.")
    error = resumen["homografia_error_m"]
    if error is None:
        lista.append("No se ha podido validar la homografía: marca al menos 5 puntos de la pista.")
    elif error > MAX_ERROR_HOMOGRAFIA_M:
        lista.append(f"El error de la homografía es de {error:.2f} m (máximo {MAX_ERROR_HOMOGRAFIA_M} m). "
                     "Vuelve a marcar los puntos de la pista con marcar_pista.")
    return lista