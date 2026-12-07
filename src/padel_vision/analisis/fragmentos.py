"""Fragmentos de vídeo para la prueba con usuarios.

Elige automáticamente varios momentos variados de un partido y, para cada uno, genera:
  - fragmento_N_solo_video.mp4     el vídeo tal cual (primera parte de la prueba)
  - fragmento_N_con_resumen.mp4    el vídeo con un panel lateral con el minimapa y el
                                   % del tiempo en la red de cada lado (segunda parte)
y una tabla con lo que dice el sistema de cada fragmento, para rellenar el guion.

Usa las posiciones calculadas por el modelo (fuente 'pose'), es decir, lo que vería un usuario real.
Los vídeos se guardan en data/fragmentos/ (no se suben al repo: son imágenes de la retransmisión).

Uso: uv run python -m padel_vision.analisis.fragmentos [partido]
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from padel_vision import informe
from padel_vision.vision.pista import ANCHO, DIST_SAQUE_RED, LARGO, RED_Y

RAIZ = Path(__file__).resolve().parents[3]
SALIDA = RAIZ / "data/fragmentos"
DURACION_S = 30
COBERTURA_MIN = 0.90     # solo fragmentos con los 4 jugadores localizados en el 90 % del tiempo
SEMILLA = 7              # para mezclar el orden de los fragmentos de forma reproducible

# Colores en BGR (OpenCV): los mismos que en la app
AMARILLO, NARANJA = (61, 200, 255), (74, 107, 255)
AZUL_PISTA, BLANCO, LIMA, FONDO = (156, 79, 31), (255, 255, 255), (50, 244, 198), (32, 18, 11)


def candidatos(pos: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Calcula, para ventanas de DURACION_S segundos cada 15 s, qué pasa en cada una."""
    largo = int(DURACION_S * fps)
    esperados = largo / informe.PASO_INFERENCIA
    filas = []
    for inicio in range(0, int(pos["frame"].max()) - largo, int(15 * fps)):
        v = pos[(pos["frame"] >= inicio) & (pos["frame"] < inicio + largo)]
        if v["frame"].nunique() < COBERTURA_MIN * esperados:
            continue
        red = v.assign(red=v["zona"] == "red").groupby("lado")["red"].mean() * 100
        cambios = (v.sort_values("frame").groupby("puesto_id")["zona"]
                     .apply(lambda z: int((z != z.shift()).sum() - 1)).sum())
        filas.append({"inicio": inicio, "red_cerca": red.get("cerca", 0), "red_lejos": red.get("lejos", 0),
                      "cambios_zona": cambios})
    return pd.DataFrame(filas)


def elegir(c: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Elige 5 momentos distintos entre sí y sin solaparse."""
    criterios = [
        ("lado cercano más en la red", c["red_cerca"] - c["red_lejos"]),
        ("lado lejano más en la red", c["red_lejos"] - c["red_cerca"]),
        ("los dos lados al fondo", -(c["red_cerca"] + c["red_lejos"])),
        ("los dos lados en la red", c["red_cerca"] + c["red_lejos"]),
        ("muchas subidas y bajadas", c["cambios_zona"]),
    ]
    largo = DURACION_S * fps
    elegidos = []
    for tipo, puntuacion in criterios:
        for i in puntuacion.sort_values(ascending=False).index:
            inicio = c.loc[i, "inicio"]
            if all(abs(inicio - e["inicio"]) >= largo for e in elegidos):
                elegidos.append({**c.loc[i].to_dict(), "tipo": tipo})
                break
    sel = pd.DataFrame(elegidos).sample(frac=1, random_state=SEMILLA).reset_index(drop=True)
    sel.insert(0, "fragmento", range(1, len(sel) + 1))
    return sel


def panel(pos_frame: pd.DataFrame, red_cerca: float, red_lejos: float, alto: int) -> np.ndarray:
    """Panel lateral: minimapa con los jugadores y el % de red del fragmento."""
    ancho_panel = int(alto * 0.5)
    img = np.full((alto, ancho_panel, 3), FONDO, np.uint8)
    escala = (alto * 0.62) / LARGO
    x0 = int((ancho_panel - ANCHO * escala) / 2)
    y0 = int(alto * 0.05)

    def a_px(x, y):   # metros -> píxeles del panel (el lado cercano abajo, como en el vídeo)
        return int(x0 + x * escala), int(y0 + (LARGO - y) * escala)

    cv2.rectangle(img, a_px(0, LARGO), a_px(ANCHO, 0), AZUL_PISTA, -1)
    cv2.rectangle(img, a_px(0, LARGO), a_px(ANCHO, 0), BLANCO, 2)
    for y in (RED_Y - informe.UMBRAL_RED_M, RED_Y + informe.UMBRAL_RED_M):
        cv2.line(img, a_px(0, y), a_px(ANCHO, y), LIMA, 1, cv2.LINE_AA)
    for y in (RED_Y - DIST_SAQUE_RED, RED_Y + DIST_SAQUE_RED):
        cv2.line(img, a_px(0, y), a_px(ANCHO, y), BLANCO, 1, cv2.LINE_AA)
    cv2.line(img, a_px(ANCHO / 2, RED_Y - DIST_SAQUE_RED), a_px(ANCHO / 2, RED_Y + DIST_SAQUE_RED), BLANCO, 1)
    cv2.line(img, a_px(-0.3, RED_Y), a_px(ANCHO + 0.3, RED_Y), BLANCO, 3)
    for _, p in pos_frame.iterrows():
        color = AMARILLO if p["lado"] == "cerca" else NARANJA
        cv2.circle(img, a_px(p["x_m"], p["y_m"]), 9, color, -1, cv2.LINE_AA)
        cv2.circle(img, a_px(p["x_m"], p["y_m"]), 9, BLANCO, 2, cv2.LINE_AA)

    y_texto = int(y0 + LARGO * escala + alto * 0.07)
    cv2.putText(img, "Tiempo en la red", (12, y_texto), cv2.FONT_HERSHEY_SIMPLEX, 0.6, BLANCO, 1, cv2.LINE_AA)
    cv2.putText(img, "(en este fragmento)", (12, y_texto + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 160, 140), 1, cv2.LINE_AA)
    for i, (nombre, valor, color) in enumerate([("Lado lejano", red_lejos, NARANJA),
                                                ("Lado cercano", red_cerca, AMARILLO)]):
        y = y_texto + 60 + i * 42
        cv2.putText(img, nombre, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        cv2.putText(img, f"{valor:.0f} %", (ancho_panel - 85, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    return img


def generar(match_id: str, sel: pd.DataFrame, pos: pd.DataFrame, fps: float) -> None:
    ruta_video = informe.VIDEOS / f"{match_id}.mp4"
    cap = cv2.VideoCapture(str(ruta_video))
    if not cap.isOpened():
        sys.exit(f"No se encuentra el vídeo {ruta_video}")
    alto_salida = 720
    for _, f in sel.iterrows():
        inicio, n = int(f["inicio"]), int(DURACION_S * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, inicio)
        v = pos[(pos["frame"] >= inicio) & (pos["frame"] < inicio + n)]
        frames_pos = np.array(sorted(v["frame"].unique()))
        solo = con = None
        for k in range(n):
            ok, img = cap.read()
            if not ok:
                break
            img = cv2.resize(img, (int(img.shape[1] * alto_salida / img.shape[0]), alto_salida))
            mas_cercano = frames_pos[np.abs(frames_pos - (inicio + k)).argmin()]
            lateral = panel(v[v["frame"] == mas_cercano], f["red_cerca"], f["red_lejos"], alto_salida)
            compuesto = np.hstack([img, lateral])
            if solo is None:
                cod = cv2.VideoWriter_fourcc(*"mp4v")
                base = SALIDA / f"{match_id}_fragmento_{int(f['fragmento'])}"
                solo = cv2.VideoWriter(f"{base}_solo_video.mp4", cod, fps, (img.shape[1], img.shape[0]))
                con = cv2.VideoWriter(f"{base}_con_resumen.mp4", cod, fps,
                                      (compuesto.shape[1], compuesto.shape[0]))
            solo.write(img)
            con.write(compuesto)
        if solo is None:
            print(f"  fragmento {int(f['fragmento'])}: no se pudo leer el vídeo en ese momento")
            continue
        solo.release()
        con.release()
        print(f"  fragmento {int(f['fragmento'])} listo")
    cap.release()


def main(match_id: str) -> None:
    SALIDA.mkdir(parents=True, exist_ok=True)
    fps = float(informe.partidos().set_index("match_id").loc[match_id, "fps"])
    pos = informe.posiciones(match_id)
    sel = elegir(candidatos(pos, fps), fps)
    sel["minuto_inicio"] = (sel["inicio"] / fps / 60).round(1)
    tabla = sel[["fragmento", "minuto_inicio", "red_cerca", "red_lejos", "cambios_zona", "tipo"]].round({"red_cerca": 0, "red_lejos": 0})
    tabla.to_csv(SALIDA / f"{match_id}_fragmentos.csv", index=False)
    print("Lo que dice el sistema de cada fragmento (para el guion; NO se lo enseñes antes de tiempo):")
    print(tabla.to_string(index=False))
    print("\nGenerando vídeos...")
    generar(match_id, sel, pos, fps)
    print("Vídeos en", SALIDA)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "2022_BCN_FinalF_1")