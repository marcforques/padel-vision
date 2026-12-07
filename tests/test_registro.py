"""Tests del log estructurado y de las alertas del análisis."""
import json

from padel_vision.analizar import MAX_ERROR_HOMOGRAFIA_M, MIN_PCT_FRAMES_4, avisos
from padel_vision.registro import logger_json


def test_cada_evento_es_una_linea_json(tmp_path):
    log = logger_json("prueba_test", carpeta=tmp_path)
    log.info("video_procesado", extra={"datos": {"video_id": "abc123", "estado": "ok"}})
    linea = json.loads((tmp_path / "prueba_test.jsonl").read_text(encoding="utf-8").strip())
    assert linea["evento"] == "video_procesado"
    assert linea["video_id"] == "abc123" and linea["estado"] == "ok"
    assert {"ts", "nivel"} <= linea.keys()


def test_sin_avisos_si_todo_va_bien():
    assert avisos({"pct_frames_4_jugadores": 96.0, "homografia_error_m": 0.15}) == []


def test_avisa_si_faltan_jugadores_o_la_homografia_es_mala():
    malos = avisos({"pct_frames_4_jugadores": MIN_PCT_FRAMES_4 - 1, "homografia_error_m": MAX_ERROR_HOMOGRAFIA_M + 0.1})
    assert len(malos) == 2


def test_avisa_si_no_se_puede_validar_la_homografia():
    assert len(avisos({"pct_frames_4_jugadores": 95.0, "homografia_error_m": None})) == 1