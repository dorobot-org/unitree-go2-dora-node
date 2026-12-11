"""HeartbeatWatchdog — thread-safe deadman timer firing `on_timeout` once during motion."""

from __future__ import annotations

import threading
import time
from typing import Callable


class HeartbeatWatchdog:
    def __init__(
        self,
        timeout_s: float,
        clock: Callable[[], float] = time.monotonic,
        on_timeout: Callable[[], None] = lambda: None,
    ) -> None:
        self._timeout_s = float(timeout_s)
        self._clock = clock
        self._on_timeout = on_timeout
        self._lock = threading.Lock()
        self._last_beat: float = clock()
        self._motion_active: bool = False
        self._fired: bool = False

    def beat(self) -> None:
        with self._lock:
            self._last_beat = self._clock()
            self._fired = False

    def set_motion_active(self, active: bool) -> None:
        with self._lock:
            if active and not self._motion_active:
                self._last_beat = self._clock()
                self._fired = False
            self._motion_active = bool(active)

    def tick(self) -> bool:
        should_fire = False
        with self._lock:
            if self._motion_active and not self._fired:
                if self._clock() - self._last_beat > self._timeout_s:
                    self._fired = True
                    should_fire = True
        if should_fire:
            self._on_timeout()
            return True
        return False
