"""Talk to the speech-to-text helper (studio_whisper.py), which runs in its own process and Python environment."""

import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional, Sequence, Union


class Heard(str):
    """The words in a file. `words` says when each was said: [[word, start, end], ...] in seconds, or [] if unknown."""

    def __new__(cls, text: str, words: Sequence[Sequence] = ()):
        heard = super().__new__(cls, text)
        heard.words = list(words)
        return heard


class Listener:
    """`hear(wav)` returns the words in a file (a Heard), or None when the helper can't say. It never raises.

    The helper starts on first use and prints {"ready": true}. After that, each {"path": ...} line on its stdin
    gets one {"text": ..., "words": [[word, start, end], ...]} or {"error": ...} line back.
    """

    def __init__(self, command: Sequence[str], start_timeout_s: float = 600, line_timeout_s: float = 60,
                 retry_after_s: float = 600):
        self.command = list(command)
        self.start_timeout_s = start_timeout_s  # the first start ever downloads the packages and the model
        self.line_timeout_s = line_timeout_s
        self.retry_after_s = retry_after_s
        self._proc: Optional[subprocess.Popen] = None
        self._replies: "queue.Queue[Optional[bytes]]" = queue.Queue()
        self._not_before = 0.0

    def hear(self, path: Union[str, Path]) -> Optional[Heard]:
        if self._proc is None and time.monotonic() < self._not_before:
            return None
        try:
            if self._proc is None:
                self._start()
            self._proc.stdin.write(json.dumps({"path": str(path)}).encode() + b"\n")
            self._proc.stdin.flush()
            reply = self._reply(self.line_timeout_s)
        except Exception as exc:
            print(f"moss-studio: word check is off for {self.retry_after_s:.0f}s: {exc!r}", file=sys.stderr, flush=True)
            self.close()
            self._not_before = time.monotonic() + self.retry_after_s
            return None
        if "text" not in reply:
            print(f"moss-studio: word check couldn't read {path}: {reply.get('error')}", file=sys.stderr, flush=True)
            return None
        return Heard(reply["text"], reply.get("words") or ())

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            os.killpg(proc.pid, signal.SIGKILL)  # `uv run` keeps the helper as a child, so end the whole group
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait()
        for pipe in (proc.stdin, proc.stdout):
            try:
                pipe.close()
            except OSError:
                pass

    def _start(self) -> None:
        self._replies = queue.Queue()
        self._proc = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      start_new_session=True)
        threading.Thread(target=self._read, args=(self._proc.stdout, self._replies), daemon=True).start()
        if not self._reply(self.start_timeout_s).get("ready"):
            raise RuntimeError("the helper didn't start properly")

    @staticmethod
    def _read(stdout, replies: "queue.Queue[Optional[bytes]]") -> None:
        try:
            for row in stdout:
                replies.put(row)
        except (OSError, ValueError):  # closed under us
            pass
        replies.put(None)

    def _reply(self, timeout_s: float) -> dict:
        try:
            row = self._replies.get(timeout=timeout_s)
        except queue.Empty:
            raise TimeoutError(f"no answer from the helper in {timeout_s:g}s") from None
        if row is None:
            raise RuntimeError("the helper stopped")
        return json.loads(row)
