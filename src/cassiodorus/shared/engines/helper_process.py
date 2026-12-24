"""A helper program that is started once and answers one JSON line per JSON line: Kraken and fête load a model for
seconds and need another Python environment, so each runs as such a process."""

from __future__ import annotations

import json
import subprocess
import threading


class JsonWorker:
    """Starts on first use. Its first line says {"ready": true}; after that it answers a job with one line, or with
    {"error": message}. One job at a time, whichever page thread asks."""

    def __init__(self, name: str, command: list[str], environment: dict[str, str]):
        self.name, self.command, self.environment = name, command, environment
        self._process: subprocess.Popen | None = None
        self._lock = threading.Lock()

    def close(self) -> None:
        with self._lock:
            if self._process is not None:
                self._process.terminate()  # nothing, when it has ended
                self._process.communicate()  # waits, and closes both pipes
            self._process = None

    def ask(self, job: dict) -> dict:
        with self._lock:
            if self._process is None or self._process.poll() is not None:
                self._process = self._start()
            self._process.stdin.write(json.dumps(job) + "\n")
            self._process.stdin.flush()
            reply = json.loads(self._process.stdout.readline() or '{"error": "worker ended"}')
        if "error" in reply:
            raise RuntimeError(f"{self.name} worker: {reply['error']}")
        return reply

    def _start(self) -> subprocess.Popen:
        process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, text=True, env=self.environment)
        first_reply = json.loads(process.stdout.readline() or "{}")
        if not first_reply.get("ready"):
            process.kill()
            process.communicate()  # waits, and closes both pipes
            raise RuntimeError(f"{self.name} worker did not start: {first_reply.get('error', 'no answer')}")
        return process
