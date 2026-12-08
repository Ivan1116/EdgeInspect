"""ESP32 newline-delimited sensor and inspection result bridge."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone

log = logging.getLogger(__name__)


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class TriggerState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: dict = {
            "connected": False,
            "state": "disabled",
            "last_trigger": None,
            "last_result": None,
        }

    def update(self, **values) -> None:
        with self._lock:
            self._state.update(values)

    def snapshot(self) -> dict:
        with self._lock:
            return self._state.copy()


class SerialBridge:
    def __init__(self, port: str, baud: int, state: TriggerState, inspect: Callable[[], dict]):
        self.port = port
        self.baud = baud
        self.state = state
        self.inspect = inspect
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True, name="esp32-serial")

    def run(self) -> None:
        import serial

        while not self.stop.is_set():
            try:
                self.state.update(state="connecting", connected=False)
                with serial.Serial(self.port, self.baud, timeout=0.25, write_timeout=1) as connection:
                    self.state.update(connected=True, state="idle")
                    self.read(connection)
            except (serial.SerialException, OSError) as error:
                log.warning("ESP32 serial %s: %s", self.port, error)
                self.state.update(connected=False, state="disconnected")
                self.stop.wait(2)
        self.state.update(connected=False, state="disabled")

    def read(self, connection) -> None:
        line_buffer = bytearray()
        dropping_line = False
        while not self.stop.is_set():
            fragment = connection.read_until(b"\n", 128)
            if dropping_line:
                dropping_line = not fragment.endswith(b"\n")
                continue
            line_buffer.extend(fragment)
            if len(line_buffer) > 128:
                dropping_line = not line_buffer.endswith(b"\n")
                line_buffer.clear()
                continue
            if not line_buffer.endswith(b"\n"):
                continue
            line = line_buffer.decode("ascii", errors="replace").strip()
            line_buffer.clear()
            if line == "READY":
                self.state.update(state="idle")
            if line == "TRIGGER":
                self.trigger(connection)

    def trigger(self, connection) -> None:
        self.state.update(state="inspecting", last_trigger=timestamp())
        started = time.monotonic()
        brief = {}
        try:
            payload = self.inspect()
            response = "FAIL" if payload["is_anomaly"] else "PASS"
            keys = ("category", "method", "score", "is_anomaly", "inspection_id")
            brief = {key: payload[key] for key in keys}
        except TimeoutError:
            response = "BUSY"
        except Exception:
            log.exception("ESP32-triggered inspection failed")
            response = "ERROR"
        timed_out = time.monotonic() - started >= 30
        if timed_out:
            response = "TIMEOUT"
        elif not self.stop.is_set():
            connection.write(f"{response}\n".encode("ascii"))
        self.state.update(state="timeout" if timed_out else "idle",
                          last_result={**brief, "response": response, "source": "esp32"})
