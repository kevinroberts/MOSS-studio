"""Take turns with Caramel Studio: both models at once don't fit in this Mac's memory."""

import json
import urllib.request

CARAMEL = "Caramel Studio"
CARAMEL_STATUS_URL = "http://127.0.0.1:7861/api/status"


def caramel_busy(url: str = CARAMEL_STATUS_URL, timeout: float = 2) -> bool:
    """Whether Caramel Studio has lines to render. No answer, or a strange one, means it isn't in the way."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as reply:
            return int(json.loads(reply.read())["pending_lines"]) > 0
    except (OSError, ValueError, TypeError, KeyError):
        return False
