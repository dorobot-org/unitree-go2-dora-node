"""Pure-Python Mode-C data types for Unitree Go2 (unitree_sdk2).

No dora, unitree_sdk2py, or mujoco imports — safe to import anywhere.
"""

from __future__ import annotations

import enum
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


class Go2MotionMode(str, enum.Enum):
    """MotionSwitcherClient.SelectMode names on Unitree Go2."""

    NORMAL = "normal"
    AI = "ai"
    ADVANCED = "advanced"
    MCF = "mcf"


class Go2SpeedLevel(enum.IntEnum):
    """SportClient.SpeedLevel levels on Unitree Go2."""

    SLOW = -1
    NORMAL = 0
    FAST = 1


@dataclass
class Go2Imu:
    accelerometer: List[float] = field(default_factory=lambda: [0.0, 0.0, 9.81])
    gyroscope: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    quaternion: List[float] = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])
    rpy: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    temperature: int = 0


@dataclass
class Go2MotorState:
    """Per-joint state for Go2's 12 actuated leg motors (FR, FL, RR, RL)."""

    q: float = 0.0
    dq: float = 0.0
    tau_est: float = 0.0
    temperature: int = 0
    mode: int = 0
    lost: bool = False


@dataclass
class Go2LowState:
    """Shape of vendor.unitree.go2.lowstate.v1 stream payload."""

    tick: int = 0
    imu: Go2Imu = field(default_factory=Go2Imu)
    motors: List[Go2MotorState] = field(default_factory=list)
    bms_state: Optional[Dict[str, Any]] = None


@dataclass
class Go2Capabilities:
    vendor: str = "unitree"
    model: str = "go2"
    sdk_version: str = "unitree_sdk2 v2.x"
    supported: List[str] = field(default_factory=list)
    motion_modes: List[str] = field(default_factory=lambda: [m.value for m in Go2MotionMode])

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
