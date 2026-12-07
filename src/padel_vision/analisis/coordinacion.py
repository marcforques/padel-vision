"""Validación de la métrica de coordinación: modelo frente a anotaciones.

Calcula el % del tiempo descoordinado de cada lado con las posiciones del modelo ('pose')
y con las anotadas a mano ('gt'), en los mismos frames, y compara los resultados.
También prueba otras separaciones mínimas para ver cuánto depende la métrica de ese valor.

Uso: uv run python -m padel_vision.analisis.coordinacion
"""
import pandas as pd

from padel_vision import informe


def main():
    filas = []
    for match_id in informe.partidos()["match_id"]:
        pose = informe.posiciones(match_id, "pose")
        gt = informe.posiciones(match_id, "gt")
        comunes = set(pose["frame"]) & set(gt["frame"])
        pose, gt = pose[pose["frame"].isin(comunes)], gt[gt["frame"].isin(comunes)]
        for sep in (1.0, 2.0, 3.0):
            c_pose, c_gt = informe.coordinacion(pose, sep), informe.coordinacion(gt, sep)
            for lado in ("cerca", "lejos"):
                filas.append({
                    "match_id": match_id, "separacion_min_m": sep, "lado": lado,
                    "pct_descoord_gt": c_gt.loc[lado, "pct_descoordinados"],
                    "pct_descoord_modelo": c_pose.loc[lado, "pct_descoordinados"],
                })
    res = pd.DataFrame(filas)
    res["diferencia_puntos"] = res["pct_descoord_modelo"] - res["pct_descoord_gt"]
    pd.set_option("display.width", 160)
    print("% del tiempo descoordinado (un jugador en la red y el otro al fondo):")
    print(res.round(1).to_string(index=False))
    res.round(2).to_csv(informe.RAIZ / "docs/resultados/coordinacion_validacion.csv", index=False)


if __name__ == "__main__":
    main()