"""Log estructurado: una línea JSON por evento, fácil de leer por un programa.

Basado en el StructuredFormatter de la sesión 8 del módulo de MLOps. En vez de mensajes
de texto libre, cada línea es un JSON con campos fijos, así se puede cargar con
pandas (pd.read_json(ruta, lines=True)) y vigilar cómo va el sistema con el tiempo.

Uso:
    log = logger_json("analisis")
    log.info("video_procesado", extra={"datos": {"video_id": "...", "estado": "ok"}})
"""
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
LOGS = RAIZ / "logs"


class StructuredFormatter(logging.Formatter):
    """Convierte cada registro de logging en una línea JSON."""

    def format(self, record: logging.LogRecord) -> str:
        linea = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="seconds"),
            "nivel": record.levelname,
            "evento": record.getMessage(),
            **getattr(record, "datos", {}),
        }
        return json.dumps(linea, ensure_ascii=False, default=str)


def logger_json(nombre: str, carpeta: Path = LOGS) -> logging.Logger:
    """Logger que añade cada evento al fichero logs/<nombre>.jsonl y lo muestra en pantalla."""
    log = logging.getLogger(f"padel_vision.{nombre}")
    if log.handlers:                      # ya configurado (por ejemplo, si se llama dos veces)
        return log
    carpeta.mkdir(parents=True, exist_ok=True)
    formato = StructuredFormatter()
    for handler in (logging.FileHandler(carpeta / f"{nombre}.jsonl", encoding="utf-8"), logging.StreamHandler()):
        handler.setFormatter(formato)
        log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False
    return log