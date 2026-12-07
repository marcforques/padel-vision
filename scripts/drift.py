# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "evidently==0.7.23",
#     "pandas<3",
#     "matplotlib",
# ]
# ///
"""Drift entre los vídeos de PadelTracker100 (referencia) y un vídeo amateur.

Pregunta que responde: ¿el sistema ve lo mismo en un vídeo de club que en el vídeo
profesional con el que se ha desarrollado y validado? Compara, frame a frame, las
condiciones de la imagen y lo que encuentra el detector:

  brillo           luz media de la imagen (0-255)
  n_detecciones    personas que detecta YOLO (incluye público, reflejos...)
  n_jugadores      jugadores que quedan tras los filtros de pista
  conf_media       confianza media del detector en esos jugadores
  altura_media_px  tamaño de los jugadores en la imagen

Las columnas se declaran numéricas con DataDefinition y se compara cada una con
ValueDrift usando la distancia de Wasserstein normalizada (umbral 0,1). Con miles de
frames, un test de hipótesis daría "drift" por diferencias minúsculas. La distancia
mide si la diferencia es grande de verdad.

Evidently 0.7 necesita plotly<6 y la app usa plotly 7, así que este script declara sus
propias dependencias (PEP 723) y uv lo ejecuta en un entorno aislado:

  uv run scripts/drift.py salida/pt100_F salida/amateur_1
"""
import json
import sys
from pathlib import Path

import matplotlib
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import ValueDrift

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
RESULTADOS = RAIZ / "docs/resultados"
FIGURAS = RAIZ / "docs/img"
COLUMNAS = ["brillo", "n_detecciones", "n_jugadores", "conf_media", "altura_media_px"]
METODO, UMBRAL = "wasserstein", 0.1


def cargar(carpeta: Path) -> tuple[pd.DataFrame, dict]:
    frames = pd.read_csv(carpeta / "frames.csv")
    resumen = json.loads((carpeta / "resumen.json").read_text(encoding="utf-8"))
    return frames, resumen


def main(ref_dir: Path, act_dir: Path) -> None:
    ref, res_ref = cargar(ref_dir)
    act, res_act = cargar(act_dir)

    definicion = DataDefinition(numerical_columns=COLUMNAS)
    referencia = Dataset.from_pandas(ref[COLUMNAS], data_definition=definicion)
    actual = Dataset.from_pandas(act[COLUMNAS], data_definition=definicion)
    informe = Report([ValueDrift(column=c, method=METODO, threshold=UMBRAL) for c in COLUMNAS])
    evaluacion = informe.run(current_data=actual, reference_data=referencia)

    # Tabla con la distancia de cada columna y las medias, para la memoria
    distancias = [m["value"] for m in evaluacion.dict()["metrics"]]
    tabla = pd.DataFrame({
        "variable": COLUMNAS,
        "media_pt100": ref[COLUMNAS].mean().round(2).values,
        "media_amateur": act[COLUMNAS].mean().round(2).values,
        "distancia_wasserstein": [round(d, 3) for d in distancias],
    })
    tabla["drift"] = tabla["distancia_wasserstein"] > UMBRAL
    # Lo que se mide una vez por vídeo no es una distribución: se compara directamente
    por_video = pd.DataFrame([
        {"video": r["video"], "camara_altura_m": r["camara_altura_m"], "homografia_error_m": r["homografia_error_m"],
         "pct_frames_4_jugadores": r["pct_frames_4_jugadores"], "jugadores_medios_por_frame": r["jugadores_medios_por_frame"],
         "fps_proceso": r["fps_proceso"], "estado": r["estado"]}
        for r in (res_ref, res_act)])

    RESULTADOS.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(RESULTADOS / "drift_variables.csv", index=False)
    por_video.to_csv(RESULTADOS / "drift_por_video.csv", index=False)
    evaluacion.save_html(str(RESULTADOS / "drift_pt100_vs_amateur.html"))
    figura(ref, act, tabla)

    print("\nDrift por variable (frame a frame):\n", tabla.to_string(index=False))
    print("\nComparación por vídeo:\n", por_video.to_string(index=False))
    print(f"\nInforme de Evidently en {RESULTADOS / 'drift_pt100_vs_amateur.html'}")


def figura(ref: pd.DataFrame, act: pd.DataFrame, tabla: pd.DataFrame) -> None:
    """Distribución de cada variable en los dos vídeos."""
    fig, ejes = plt.subplots(1, len(COLUMNAS), figsize=(16, 3.2))
    for ax, col, (_, fila) in zip(ejes, COLUMNAS, tabla.iterrows()):
        datos = [ref[col].dropna(), act[col].dropna()]
        discreta = col.startswith("n_")
        bins = range(0, int(max(d.max() for d in datos)) + 2) if discreta else 30
        for d, nombre, color in zip(datos, ("PadelTracker100", "amateur"), ("#2a5caa", "#e8833a")):
            ax.hist(d, bins=bins, density=True, alpha=0.55, label=nombre, color=color, align="left" if discreta else "mid")
        marca = "drift" if fila["drift"] else "sin drift"
        ax.set_title(f"{col}\nWasserstein {fila['distancia_wasserstein']:.2f} · {marca}", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.set_yticks([])
    ejes[0].legend(fontsize=8)
    fig.tight_layout()
    FIGURAS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURAS / "drift_pt100_vs_amateur.png", dpi=130)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))