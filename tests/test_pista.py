"""Tests de la homografía, del modelo de cámara y de los filtros de pista.

No necesitan vídeos: usan los puntos de calibración que ya están en el repo
(data/calibracion/) y casos sintéticos en los que conocemos la respuesta exacta.

Uso: uv run pytest
"""
import numpy as np
import pandas as pd
import pytest

from padel_vision.pipeline.gold import MARGEN_PISTA_M, UMBRAL_RED_M, filtrar_pista, zona
from padel_vision.vision.camara import calibrar_camara, px_a_metros_altura
from padel_vision.vision.pista import (
    ANCHO,
    LARGO,
    RED_Y,
    calcular_homografia,
    cargar_calibracion,
    error_validacion,
    px_a_metros,
)

PARTIDOS = ["2022_BCN_FinalF_1", "2022_BCN_FinalM_1"]

# Puntos clave de la pista: las cuatro esquinas y los dos extremos de la red
ESQUINAS_Y_RED = np.array([
    [0, 0], [ANCHO, 0], [ANCHO, LARGO], [0, LARGO],
    [0, RED_Y], [ANCHO, RED_Y],
], dtype=float)


# --- Homografía con un caso sintético (respuesta conocida) -----------------------

def test_homografia_recupera_esquinas_y_red():
    """Si inventamos una cámara, la homografía debe devolver cada punto a su sitio exacto."""
    H_real = np.array([[95.0, -30.0, 400.0],
                       [2.0, -25.0, 950.0],
                       [0.0, -0.03, 1.0]])            # metros -> píxeles (perspectiva)
    puntos_m = np.array([[0, 0], [10, 0], [0, 3.05], [5, 3.05], [10, 3.05],
                         [0, 16.95], [5, 16.95], [10, 16.95], [0, 20], [10, 20]], dtype=float)
    puntos_px = px_a_metros(H_real, puntos_m)          # la misma función sirve en los dos sentidos

    H = calcular_homografia(puntos_px, puntos_m)
    vuelta = px_a_metros(H, px_a_metros(H_real, ESQUINAS_Y_RED))
    assert np.allclose(vuelta, ESQUINAS_Y_RED, atol=0.01)


def test_homografia_pide_al_menos_4_puntos():
    with pytest.raises(ValueError):
        calcular_homografia(np.zeros((3, 2)), np.zeros((3, 2)))


# --- Homografía con la calibración real de los dos partidos -----------------------

@pytest.mark.parametrize("partido", PARTIDOS)
def test_puntos_marcados_vuelven_a_su_sitio(partido):
    """Los puntos marcados a mano, proyectados con la homografía, caen a menos de 30 cm."""
    pts_px, pts_m = cargar_calibracion(partido)
    H = calcular_homografia(pts_px, pts_m)
    errores = np.linalg.norm(px_a_metros(H, pts_px) - pts_m, axis=1)
    assert errores.max() < 0.30


@pytest.mark.parametrize("partido", PARTIDOS)
def test_validacion_leave_one_out(partido):
    """Un punto que la homografía no ha visto también cae cerca de su sitio (Entrega 2)."""
    pts_px, pts_m = cargar_calibracion(partido)
    error = error_validacion(pts_px, pts_m)
    assert error["error_medio_m"] < 0.20
    assert error["error_max_m"] < 0.35


@pytest.mark.parametrize("partido", PARTIDOS)
def test_centro_de_la_imagen_cae_dentro_de_la_pista(partido):
    """El centro de la pista en la imagen debe caer cerca del centro de la pista real."""
    pts_px, pts_m = cargar_calibracion(partido)
    H = calcular_homografia(pts_px, pts_m)
    centro_px = pts_px.mean(axis=0, keepdims=True)
    x, y = px_a_metros(H, centro_px)[0]
    assert 0 <= x <= ANCHO and 0 <= y <= LARGO


# --- Modelo 3D de la cámara ------------------------------------------------------

@pytest.mark.parametrize("partido", PARTIDOS)
def test_camara_en_un_sitio_fisicamente_posible(partido):
    """La cámara debe estar detrás de la pista, centrada y en alto, con poco error."""
    pts_px, pts_m = cargar_calibracion(partido)
    cam = calibrar_camara(pts_px, pts_m)
    x, y, z = cam.centro
    assert 3 < x < 7          # más o menos centrada a lo ancho
    assert y < 0              # detrás del fondo cercano
    assert 2 < z < 20         # por encima del suelo, a una altura razonable
    assert cam.rms_px < 6


@pytest.mark.parametrize("partido", PARTIDOS)
def test_camara_a_altura_cero_coincide_con_homografia(partido):
    """Para puntos del suelo, el modelo de cámara y la homografía deben dar casi lo mismo."""
    pts_px, pts_m = cargar_calibracion(partido)
    cam = calibrar_camara(pts_px, pts_m)
    H = calcular_homografia(pts_px, pts_m)
    diferencia = np.linalg.norm(px_a_metros_altura(cam, pts_px, 0.0) - px_a_metros(H, pts_px), axis=1)
    assert diferencia.max() < 0.30


@pytest.mark.parametrize("partido", PARTIDOS)
def test_correccion_de_paralaje_acerca_el_punto_a_la_camara(partido):
    """Un tobillo levantado del suelo se ve más lejos de lo que está: la corrección lo acerca."""
    pts_px, pts_m = cargar_calibracion(partido)
    cam = calibrar_camara(pts_px, pts_m)
    en_suelo = px_a_metros_altura(cam, pts_px, 0.0)
    a_12_cm = px_a_metros_altura(cam, pts_px, 0.12)
    dist_suelo = np.linalg.norm(en_suelo - cam.centro[:2], axis=1)
    dist_tobillo = np.linalg.norm(a_12_cm - cam.centro[:2], axis=1)
    assert np.all(dist_tobillo < dist_suelo)


# --- Filtros de la pista y zona de red --------------------------------------------

def test_ningun_jugador_fuera_de_la_pista():
    """Tras filtrar, nadie queda fuera de la pista (con el margen de 1 m para la pared)."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x_m": rng.uniform(-5, 15, 500), "y_m": rng.uniform(-5, 25, 500)})
    dentro = filtrar_pista(df)
    m = MARGEN_PISTA_M
    assert dentro["x_m"].between(-m, ANCHO + m).all()
    assert dentro["y_m"].between(-m, LARGO + m).all()
    # y no se pierde a nadie que estuviera dentro
    esperados = df["x_m"].between(-m, ANCHO + m) & df["y_m"].between(-m, LARGO + m)
    assert len(dentro) == esperados.sum()


def test_zona_de_red_y_fondo():
    """A menos de 5,5 m de la red es zona de red, a partir de ahí es fondo, en los dos lados."""
    df = pd.DataFrame({"y_m": [RED_Y - UMBRAL_RED_M + 0.1, RED_Y - UMBRAL_RED_M - 0.1,
                               RED_Y + UMBRAL_RED_M - 0.1, RED_Y + UMBRAL_RED_M + 0.1]})
    assert zona(df)["zona"].tolist() == ["red", "fondo", "red", "fondo"]