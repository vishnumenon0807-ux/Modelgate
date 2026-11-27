"""ASGI entry point: `uvicorn modelgate.main:app`."""

import json
import logging

from .api import create_app
from .config import load_settings


class JsonFormatter(logging.Formatter):
    """One JSON object per line, which is what log collectors on hosting platforms expect."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry)


settings = load_settings()
handler = logging.StreamHandler()
handler.setFormatter(
    JsonFormatter()
    if settings.log_json
    else logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
)
logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
app = create_app(settings)
