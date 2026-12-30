"""The challenger: InternVL3.5-4B, asked the same questions as the planner, to see if a second
model catches the planner's mistakes.

It runs as a worker under the base Anaconda python (where this checkpoint is known to work),
and needs the GPU to itself, so it is measured offline (scripts/09_challenger.py) rather than
loaded inside the app. See the README for what the measurement showed.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from . import config


class Challenger:
    def __init__(self, python=None, model_dir=None):
        self.python = str(python or config.CHALLENGER_PYTHON)
        self.model_dir = str(model_dir or config.INTERNVL_DIR)
        self._proc: subprocess.Popen | None = None
        self._next_id = 0

    def _start(self) -> None:
        worker = Path(__file__).with_name("challenger_worker.py")
        self._proc = subprocess.Popen([self.python, "-u", str(worker), self.model_dir],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.DEVNULL, text=True, encoding="utf-8")
        if not self._read_line().get("ready"):
            raise RuntimeError("The challenger worker did not start.")

    def _read_line(self) -> dict:
        while True:
            line = self._proc.stdout.readline()
            if not line:
                raise RuntimeError("The challenger worker exited. Check config.CHALLENGER_PYTHON, "
                                   "config.INTERNVL_DIR and free GPU memory (about 9.5 GB).")
            line = line.strip()
            if line.startswith("{"):       # skip any library chatter on stdout
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    continue

    def ask(self, image_path: str | Path, prompt: str, max_new_tokens: int = 48) -> tuple[str, float]:
        """Return (answer text, seconds)."""
        if self._proc is None or self._proc.poll() is not None:
            self._start()
        self._next_id += 1
        self._proc.stdin.write(json.dumps({"id": self._next_id, "image": str(image_path), "prompt": prompt,
                                           "max_new_tokens": max_new_tokens}, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()
        reply = self._read_line()
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["text"], float(reply.get("seconds", 0.0))

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.stdin.close()
                self._proc.wait(timeout=30)
            except Exception:
                self._proc.kill()
        self._proc = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
