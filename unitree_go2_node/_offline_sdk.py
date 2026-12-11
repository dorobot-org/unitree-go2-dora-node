"""Offline in-memory fakes for Unitree Go2 unitree_sdk2_python clients.

Activated via UNITREE_GO2_DISABLE_DDS=1 for offline demos, tests, and conformance.
Pure stdlib — zero unitree_sdk2py or dora imports.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Tuple


@dataclass
class FakeSportClient:
    """In-memory stand-in for unitree_sdk2py.go2.sport.sport_client.SportClient."""

    calls: List[Tuple[str, tuple, dict]] = field(default_factory=list)
    raises: Optional[BaseException] = None
    posture: str = "balance_stand"
    speed_level: int = 0
    damped: bool = False

    def _record(self, name: str, *args: Any, **kwargs: Any) -> int:
        if self.raises is not None:
            raise self.raises
        self.calls.append((name, args, kwargs))
        return 0

    def Init(self) -> None:
        self._record("Init")

    def Damp(self) -> int:
        self.damped = True
        self.posture = "damp"
        return self._record("Damp")

    def BalanceStand(self) -> int:
        self.damped = False
        self.posture = "balance_stand"
        return self._record("BalanceStand")

    def StopMove(self) -> int:
        return self._record("StopMove")

    def StandUp(self) -> int:
        self.damped = False
        self.posture = "stand_up"
        return self._record("StandUp")

    def StandDown(self) -> int:
        self.posture = "stand_down"
        return self._record("StandDown")

    def RecoveryStand(self) -> int:
        self.damped = False
        self.posture = "recovery_stand"
        return self._record("RecoveryStand")

    def Euler(self, roll: float, pitch: float, yaw: float) -> int:
        return self._record("Euler", roll, pitch, yaw)

    def Move(self, vx: float, vy: float, vyaw: float) -> int:
        return self._record("Move", vx, vy, vyaw)

    def Sit(self) -> int:
        self.posture = "sit"
        return self._record("Sit")

    def RiseSit(self) -> int:
        self.posture = "balance_stand"
        return self._record("RiseSit")

    def SpeedLevel(self, level: int) -> int:
        self.speed_level = int(level)
        return self._record("SpeedLevel", int(level))

    def Hello(self) -> int:
        return self._record("Hello")

    def Stretch(self) -> int:
        return self._record("Stretch")

    def StaticWalk(self) -> int:
        self.posture = "static_walk"
        return self._record("StaticWalk")

    def TrotRun(self) -> int:
        self.posture = "trot_run"
        return self._record("TrotRun")


@dataclass
class FakeVuiClient:
    """In-memory stand-in for unitree_sdk2py.go2.vui.vui_client.VuiClient."""

    calls: List[Tuple[str, tuple, dict]] = field(default_factory=list)
    raises: Optional[BaseException] = None
    volume: int = 5
    brightness: int = 5

    def _record(self, name: str, *args: Any, **kwargs: Any) -> None:
        if self.raises is not None:
            raise self.raises
        self.calls.append((name, args, kwargs))

    def SetVolume(self, level: int) -> int:
        self._record("SetVolume", int(level))
        self.volume = int(level)
        return 0

    def GetVolume(self) -> Tuple[int, int]:
        self._record("GetVolume")
        return 0, self.volume

    def SetBrightness(self, level: int) -> int:
        self._record("SetBrightness", int(level))
        self.brightness = int(level)
        return 0

    def GetBrightness(self) -> Tuple[int, int]:
        self._record("GetBrightness")
        return 0, self.brightness


@dataclass
class FakeObstaclesAvoidClient:
    """In-memory stand-in for unitree_sdk2py.go2.obstacles_avoid.ObstaclesAvoidClient."""

    calls: List[Tuple[str, tuple, dict]] = field(default_factory=list)
    raises: Optional[BaseException] = None
    enabled: bool = False

    def _record(self, name: str, *args: Any, **kwargs: Any) -> None:
        if self.raises is not None:
            raise self.raises
        self.calls.append((name, args, kwargs))

    def SwitchSet(self, on: bool) -> int:
        self._record("SwitchSet", bool(on))
        self.enabled = bool(on)
        return 0

    def SwitchGet(self) -> Tuple[int, bool]:
        self._record("SwitchGet")
        return 0, self.enabled


@dataclass
class FakeMotionSwitcherClient:
    calls: List[Tuple[str, tuple, dict]] = field(default_factory=list)
    raises: Optional[BaseException] = None
    current_mode: str = ""

    def _record(self, name: str, *args: Any, **kwargs: Any) -> None:
        if self.raises is not None:
            raise self.raises
        self.calls.append((name, args, kwargs))

    def CheckMode(self) -> str:
        self._record("CheckMode")
        return self.current_mode

    def SelectMode(self, name: str) -> int:
        self._record("SelectMode", name)
        self.current_mode = str(name)
        return 0

    def ReleaseMode(self) -> int:
        self._record("ReleaseMode")
        self.current_mode = ""
        return 0


@dataclass
class _FakeMotorCmd:
    mode: int = 0
    q: float = 0.0
    dq: float = 0.0
    tau: float = 0.0
    kp: float = 0.0
    kd: float = 0.0


@dataclass
class FakeLowCmd:
    """Stand-in for unitree_go.msg.dds_.LowCmd_ (12 active Go2 motors)."""

    head: List[int] = field(default_factory=lambda: [0xFE, 0xEF])
    level_flag: int = 0xFF
    crc: int = 0
    motor_cmd: List[_FakeMotorCmd] = field(default_factory=lambda: [_FakeMotorCmd() for _ in range(20)])


@dataclass
class _FakeMotorState:
    q: float = 0.0
    dq: float = 0.0
    tau_est: float = 0.0
    temperature: int = 30
    mode: int = 1
    lost: bool = False


@dataclass
class FakeLowState:
    """Stand-in for unitree_go.msg.dds_.LowState_."""

    tick: int = 0
    motor_state: List[_FakeMotorState] = field(
        default_factory=lambda: [_FakeMotorState() for _ in range(12)]
    )
    bms_state: Optional[dict[str, Any]] = None


@dataclass
class FakeLowStateSub:
    _latest: Optional[Any] = None
    _callback: Optional[Callable[[Any], None]] = None

    def Init(self, callback: Optional[Callable[[Any], None]] = None, queue_size: int = 10) -> None:
        del queue_size
        self._callback = callback

    def inject(self, lowstate: Any) -> None:
        self._latest = lowstate
        if self._callback is not None:
            self._callback(lowstate)

    def latest(self) -> Optional[Any]:
        return self._latest


@dataclass
class FakeLowCmdPublisher:
    writes: List[Any] = field(default_factory=list)

    def Init(self) -> None:
        pass

    def Write(self, low_cmd: Any) -> int:
        self.writes.append(copy.deepcopy(low_cmd))
        return 0
