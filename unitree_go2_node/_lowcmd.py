"""Low-level 12-DOF Go2 LowCmd controller — publishes `rt/lowcmd` at up to 500 Hz.

Follows official Unitree Go2 SDK2 motor ordering (`FR, FL, RR, RL`, 12 motors)
and packet framing (`head = [0xFE, 0xEF]`, `level_flag = 0xFF`, CRC).
"""

from __future__ import annotations

import logging
import math
import threading
import time as _time
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Protocol, Sequence

logger = logging.getLogger("unitree_go2_node.lowcmd")

GO2_NUM_MOTOR = 12

# Canonical Go2 PD gains per unitree_sdk2_python low-level examples
DEFAULT_KP: List[float] = [60.0] * GO2_NUM_MOTOR
DEFAULT_KD: List[float] = [5.0] * GO2_NUM_MOTOR

# Standing pose matching unitree_mujoco go2/scene.xml `<key name="home"/>`
STAND_READY_POSE: List[float] = [
    0.0, 0.9, -1.8,   # FR (hip, thigh, calf)
    0.0, 0.9, -1.8,   # FL
    0.0, 0.9, -1.8,   # RR
    0.0, 0.9, -1.8,   # RL
]

# Crouch / stand-down pose
STAND_DOWN_POSE: List[float] = [
    0.0, 1.36, -2.65,  # FR
    0.0, 1.36, -2.65,  # FL
    0.0, 1.36, -2.65,  # RR
    0.0, 1.36, -2.65,  # RL
]


class Go2JointIndex:
    """Canonical Unitree Go2 SDK2 12-motor ordering (FR, FL, RR, RL)."""

    FR_HIP = 0
    FR_THIGH = 1
    FR_CALF = 2
    FL_HIP = 3
    FL_THIGH = 4
    FL_CALF = 5
    RR_HIP = 6
    RR_THIGH = 7
    RR_CALF = 8
    RL_HIP = 9
    RL_THIGH = 10
    RL_CALF = 11


class _LowCmdPublisher(Protocol):
    def Write(self, low_cmd: Any) -> Any: ...


class _LowStateProvider(Protocol):
    def latest(self) -> Optional[Any]: ...


_CrcFn = Callable[[Any], int]


def _set_go2_header(low_cmd: Any) -> None:
    head = getattr(low_cmd, "head", None)
    if head is not None and len(head) >= 2:
        head[0] = 0xFE
        head[1] = 0xEF
    if hasattr(low_cmd, "level_flag"):
        low_cmd.level_flag = 0xFF


class Routine(Protocol):
    def fill(self, low_cmd: Any, low_state: Optional[Any], elapsed_s: float) -> None: ...


class Off:
    """Disable all 12 motors (zero torque/stiffness — passive safe default)."""

    def fill(self, low_cmd: Any, low_state: Optional[Any], elapsed_s: float) -> None:
        del low_state, elapsed_s
        _set_go2_header(low_cmd)
        for i in range(GO2_NUM_MOTOR):
            mc = low_cmd.motor_cmd[i]
            mc.mode = 0x00
            mc.q = 0.0
            mc.dq = 0.0
            mc.kp = 0.0
            mc.kd = 0.0
            mc.tau = 0.0


@dataclass
class HoldPose:
    """Linearly interpolate from initial LowState joint angles to `target_q` over `duration_s`."""

    target_q: Sequence[float]
    duration_s: float = 2.0
    kp: Sequence[float] = field(default_factory=lambda: list(DEFAULT_KP))
    kd: Sequence[float] = field(default_factory=lambda: list(DEFAULT_KD))
    _start_q: Optional[List[float]] = field(default=None, init=False, repr=False)

    def fill(self, low_cmd: Any, low_state: Optional[Any], elapsed_s: float) -> None:
        if low_state is None:
            Off().fill(low_cmd, None, elapsed_s)
            return
        _set_go2_header(low_cmd)
        motors = getattr(low_state, "motor_state", [])
        if self._start_q is None:
            start: List[float] = []
            for i in range(GO2_NUM_MOTOR):
                q_val = float(motors[i].q) if i < len(motors) else 0.0
                start.append(q_val if math.isfinite(q_val) else 0.0)
            self._start_q = start
        ratio = 1.0 if self.duration_s <= 0 else min(1.0, max(0.0, elapsed_s / self.duration_s))
        for i in range(GO2_NUM_MOTOR):
            q0 = self._start_q[i]
            q1 = float(self.target_q[i]) if i < len(self.target_q) else 0.0
            mc = low_cmd.motor_cmd[i]
            mc.mode = 0x01
            mc.q = (1.0 - ratio) * q0 + ratio * q1
            mc.dq = 0.0
            mc.kp = float(self.kp[i]) if i < len(self.kp) else DEFAULT_KP[i]
            mc.kd = float(self.kd[i]) if i < len(self.kd) else DEFAULT_KD[i]
            mc.tau = 0.0


class LowCmdController:
    """Dedicated background thread publishing Go2 LowCmd frames to `rt/lowcmd`."""

    def __init__(
        self,
        publisher: _LowCmdPublisher,
        lowstate_provider: _LowStateProvider,
        low_cmd_factory: Callable[[], Any],
        crc_fn: _CrcFn,
        control_dt_s: float = 0.002,
    ) -> None:
        self._pub = publisher
        self._state = lowstate_provider
        self._make_low_cmd = low_cmd_factory
        self._crc = crc_fn
        self._dt = float(control_dt_s)
        self._lock = threading.Lock()
        self._routine: Routine = Off()
        self._routine_start = _time.monotonic()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def routine(self) -> Routine:
        with self._lock:
            return self._routine

    def set_routine(self, routine: Routine) -> None:
        with self._lock:
            self._routine = routine
            self._routine_start = _time.monotonic()

    def disarm(self) -> None:
        """Atomically switch routine to Off() and flush one passive frame under lock."""
        with self._lock:
            self._routine = Off()
            self._routine_start = _time.monotonic()
            self._publish_locked()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="unitree-go2-lowcmd", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _publish_locked(self) -> None:
        elapsed = _time.monotonic() - self._routine_start
        low_state = self._state.latest() if self._state is not None else None
        cmd = self._make_low_cmd()
        self._routine.fill(cmd, low_state, elapsed)
        cmd.crc = self._crc(cmd)
        self._pub.Write(cmd)

    def tick_once(self) -> None:
        with self._lock:
            self._publish_locked()

    def _loop(self) -> None:
        while not self._stop.is_set():
            t0 = _time.monotonic()
            try:
                self.tick_once()
            except Exception:  # noqa: BLE001
                logger.exception("lowcmd tick failed")
            rem = self._dt - (_time.monotonic() - t0)
            if rem > 0:
                self._stop.wait(rem)
