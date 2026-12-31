"""A real MOSS Studio HTTP server with the fake engine, for the MCP tests. Prints its port, then serves."""
import shutil
import signal
import sys
import tempfile
from pathlib import Path

from studio import make_server
from studio_jobs import Studio
from tests.test_studio_checks import SoundListener
from tests.test_studio_jobs import VOICES, FakeEngine


class CheckListener(SoundListener):
    """Hears word checks but not lines, so jobs here have unchecked lines."""

    def hear(self, path):
        return None if Path(path).name.startswith("line-") else super().hear(path)


def main():
    root = Path(tempfile.mkdtemp())
    engine = FakeEngine()
    studio = Studio(lambda: engine, root, lambda: VOICES, use_caffeinate=False,
                    listener=CheckListener(engine, cortex="Cortez", kortex="Cortez"),
                    reference=lambda text, path: path.write_text(text))
    server = make_server(studio, port=0)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    print(server.server_port, flush=True)
    try:
        server.serve_forever()
    finally:
        studio.shutdown()
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
