#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["mlx-whisper==0.4.3"]
# ///
"""Speech-to-text helper for the word check. Studio runs it with uv, apart from MOSS's own environment.

Prints {"ready": true} once the model is loaded, then answers each {"path": "x.wav"} line on stdin with one
{"text": ..., "words": [[word, start, end], ...]} or {"error": ...} line. It stops when stdin closes. See studio_listener.py.
"""
import json
import os
import sys

replies = os.fdopen(os.dup(1), "w", encoding="utf-8")
os.dup2(2, 1)  # anything a library prints goes to the log, not into the replies
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import mlx.core as mx  # noqa: E402
import mlx_whisper  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from huggingface_hub.errors import LocalEntryNotFoundError  # noqa: E402
from mlx_whisper.transcribe import ModelHolder  # noqa: E402

MODEL = "mlx-community/whisper-small.en-mlx"
REVISION = "52a88bf6e98b114a210c21bb83e22d6e1505cb73"


def reply(row: dict) -> None:
    replies.write(json.dumps(row) + "\n")
    replies.flush()


def main() -> None:
    try:
        model = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    except LocalEntryNotFoundError:
        model = snapshot_download(MODEL, revision=REVISION)
    ModelHolder.get_model(model, mx.float16)  # load it now, so "ready" means ready
    reply({"ready": True})
    for row in sys.stdin:
        try:
            # The script is never given as a prompt: Whisper would then "hear" the words we hope for.
            out = mlx_whisper.transcribe(json.loads(row)["path"], path_or_hf_repo=model, language="en",
                                         condition_on_previous_text=False, word_timestamps=True)
            words = [[w["word"].strip(), float(w["start"]), float(w["end"])]
                     for s in out["segments"] for w in s.get("words", [])]
            reply({"text": out["text"].strip(), "words": words})
        except Exception as exc:
            reply({"error": repr(exc)})


if __name__ == "__main__":
    main()
