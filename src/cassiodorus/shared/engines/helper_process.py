"""A helper program that is started once and answers one JSON line per JSON line: Kraken and fête load a model for
seconds and need another Python environment, so each runs as such a process."""

from __future__ import annotations

import json
import subprocess
import threading


class JsonWorker:
    """Starts on first use. Its first line says {"ready": true}; after that it answers a job with one line, or with
    {"error": message}. One job at a time, whichever page thread asks."""

    def __init__(self, name: str, command: list[str], env: dict[str, str]):
        self.name, self.command, self.env = name, command, env
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()

    def _start(self) -> subprocess.Popen:
        proc = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, text=True, env=self.env)
        started = json.loads(proc.stdout.readline() or "{}")
        if not started.get("ready"):
            proc.kill()
            proc.communicate()  # waits, and closes both pipes
            raise RuntimeError(f"{self.name} worker did not start: {started.get('error', 'no answer')}")
        return proc

    def close(self) -> None:
        with self._lock:
            if self._proc is not None:
                self._proc.terminate()  # nothing, when it has ended
                self._proc.communicate()  # waits, and closes both pipes
            self._proc = None

    def ask(self, job: dict) -> dict:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._proc = self._start()
            self._proc.stdin.write(json.dumps(job) + "\n")
            self._proc.stdin.flush()
            reply = json.loads(self._proc.stdout.readline() or '{"error": "worker ended"}')
        if "error" in reply:
            raise RuntimeError(f"{self.name} worker: {reply['error']}")
        return reply
