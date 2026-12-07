"""Tests del catálogo de vídeos: la huella identifica el contenido, no el nombre."""
from padel_vision.pipeline.catalogo import sha256


def test_mismo_contenido_misma_huella(tmp_path):
    a, b = tmp_path / "a.mp4", tmp_path / "otro_nombre.mp4"
    a.write_bytes(b"padel" * 1000)
    b.write_bytes(b"padel" * 1000)
    assert sha256(a) == sha256(b)


def test_un_byte_distinto_cambia_la_huella(tmp_path):
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    a.write_bytes(b"padel" * 1000)
    b.write_bytes(b"padel" * 999 + b"padeL")
    assert sha256(a) != sha256(b)