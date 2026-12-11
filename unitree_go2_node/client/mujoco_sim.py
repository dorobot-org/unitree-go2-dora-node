"""MuJoCo 12-DOF physics backend for Unitree Go2 (official unitreerobotics/unitree_mujoco MJCF).

Exposes drop-in adapters matching UnitreeGo2Node's injected dependencies:
  - ``sim.sport_client``       (SportClient: Damp, BalanceStand, StandUp, StandDown, Move, Euler, Hello, Stretch, Sit, ...)
  - ``sim.vui_client``         (VuiClient: SetVolume, GetVolume, SetBrightness, GetBrightness)
  - ``sim.obstacles_client``   (ObstaclesAvoidClient: SwitchSet, SwitchGet)
  - ``sim.motion_switcher``    (MotionSwitcherClient: CheckMode, SelectMode, ReleaseMode)
  - ``sim.lowstate_sub``       (latest() returning live 12-DOF MuJoCo joint + IMU + base pose state)
  - ``sim.lowcmd_publisher``   (Write(low_cmd) driving real 12-DOF PD+FF torques from LowCmdController)

CRITICAL Go2 XML mapping detail:
  ``unitree_robots/go2/go2.xml`` declares joints in ``FL, FR, RL, RR`` order whereas
  actuators and Unitree Go2 SDK2 ``LowCmd``/``LowState`` use ``FR, FL, RR, RL`` (indices 0..11).
  Every motor index ``aid`` is explicitly resolved through ``model.actuator_trnid[aid][0]``
  to its exact ``qpos_adr`` and ``dof_adr``.

Mode-C safety: does not import ``dora`` or ``unitree_sdk2py``; ``mujoco`` is lazy-imported inside ``__init__``.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

from unitree_go2_node._lowcmd import (
    DEFAULT_KD,
    DEFAULT_KP,
    GO2_NUM_MOTOR,
    Go2JointIndex,
    STAND_DOWN_POSE,
    STAND_READY_POSE,
)


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return f


def _strict_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def _rpy_to_quat(roll: float, pitch: float, yaw: float) -> Tuple[float, float, float, float]:
    """Convert ZYX Euler angles (rad) to unit quaternion (w, x, y, z)."""
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return (w, x, y, z)


@dataclass
class _SimImuState:
    accelerometer: List[float] = field(default_factory=lambda: [0.0, 0.0, 9.81])
    gyroscope: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    quaternion: List[float] = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])
    rpy: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    temperature: int = 30


@dataclass
class _SimMotorState:
    q: float = 0.0
    dq: float = 0.0
    tau_est: float = 0.0
    temperature: int = 32
    mode: int = 1
    lost: bool = False


@dataclass
class _SimLowState:
    tick: int = 0
    imu_state: _SimImuState = field(default_factory=_SimImuState)
    motor_state: List[_SimMotorState] = field(
        default_factory=lambda: [_SimMotorState() for _ in range(GO2_NUM_MOTOR)]
    )
    bms_state: dict[str, Any] = field(default_factory=dict)


class _SimSportClient:
    def __init__(self, sim: "MujocoGo2Sim") -> None:
        self._sim = sim

    def Init(self) -> None:
        pass

    def Damp(self) -> int:
        self._sim._engage_damp()
        return 0

    def BalanceStand(self) -> int:
        self._sim._set_posture("balance_stand")
        return 0

    def StopMove(self) -> int:
        self._sim._set_velocity(0.0, 0.0, 0.0)
        return 0

    def StandUp(self) -> int:
        self._sim._set_posture("stand_up")
        return 0

    def StandDown(self) -> int:
        self._sim._set_posture("stand_down")
        return 0

    def RecoveryStand(self) -> int:
        self._sim._set_posture("balance_stand")
        return 0

    def Euler(self, roll: float, pitch: float, yaw: float) -> int:
        self._sim._set_euler(roll, pitch, yaw)
        return 0

    def Move(self, vx: float, vy: float, vyaw: float) -> int:
        self._sim._set_velocity(vx, vy, vyaw)
        return 0

    def Sit(self) -> int:
        self._sim._set_posture("sit")
        return 0

    def RiseSit(self) -> int:
        self._sim._set_posture("balance_stand")
        return 0

    def SpeedLevel(self, level: int) -> int:
        self._sim._set_speed_level(_strict_int(level, "level"))
        return 0

    def Hello(self) -> int:
        self._sim._start_gesture("hello")
        return 0

    def Stretch(self) -> int:
        self._sim._start_gesture("stretch")
        return 0

    def StaticWalk(self) -> int:
        self._sim._set_posture("static_walk")
        return 0

    def TrotRun(self) -> int:
        self._sim._set_posture("trot_run")
        return 0


class _SimVuiClient:
    def __init__(self, sim: "MujocoGo2Sim") -> None:
        self._sim = sim

    def Init(self) -> None:
        pass

    def SetVolume(self, level: int) -> int:
        lvl = _strict_int(level, "level")
        with self._sim._lock:
            self._sim._vui_volume = max(0, min(10, lvl))
        return 0

    def GetVolume(self) -> Tuple[int, int]:
        with self._sim._lock:
            return 0, self._sim._vui_volume

    def SetBrightness(self, level: int) -> int:
        lvl = _strict_int(level, "level")
        with self._sim._lock:
            self._sim._vui_brightness = max(0, min(10, lvl))
        return 0

    def GetBrightness(self) -> Tuple[int, int]:
        with self._sim._lock:
            return 0, self._sim._vui_brightness


class _SimObstaclesAvoidClient:
    def __init__(self, sim: "MujocoGo2Sim") -> None:
        self._sim = sim

    def Init(self) -> None:
        pass

    def SwitchSet(self, on: bool) -> int:
        with self._sim._lock:
            self._sim._obstacles_avoid = bool(on)
        return 0

    def SwitchGet(self) -> Tuple[int, bool]:
        with self._sim._lock:
            return 0, self._sim._obstacles_avoid


class _SimMotionSwitcher:
    def __init__(self, sim: "MujocoGo2Sim") -> None:
        self._sim = sim

    def Init(self) -> None:
        pass

    def CheckMode(self) -> str:
        with self._sim._lock:
            return self._sim._motion_mode

    def SelectMode(self, name: str) -> int:
        with self._sim._lock:
            self._sim._motion_mode = str(name)
        return 0

    def ReleaseMode(self) -> int:
        with self._sim._lock:
            self._sim._motion_mode = ""
        return 0


class _SimLowStateSub:
    def __init__(self, sim: "MujocoGo2Sim") -> None:
        self._sim = sim
        self._callback: Optional[Callable[[Any], None]] = None

    def Init(self, callback: Optional[Callable[[Any], None]] = None, queue_size: int = 10) -> None:
        del queue_size
        self._callback = callback

    def latest(self) -> Optional[_SimLowState]:
        return self._sim._latest_lowstate()


class _SimLowCmdPublisher:
    def __init__(self, sim: "MujocoGo2Sim") -> None:
        self._sim = sim

    def Init(self) -> None:
        pass

    def Write(self, low_cmd: Any) -> int:
        self._sim._apply_lowcmd(low_cmd)
        return 0


class MujocoGo2Sim:
    """In-process MuJoCo 12-DOF physics simulator for Unitree Go2."""

    def __init__(
        self,
        scene_path: str | Path,
        *,
        viewer: bool = False,
        realtime: bool = True,
    ) -> None:
        raw = str(scene_path).strip() if scene_path is not None else ""
        if not raw:
            raise ValueError("GO2_MUJOCO_SCENE must be set to a valid MuJoCo go2 scene.xml path")
        path = Path(raw)
        if not path.is_file():
            raise FileNotFoundError(f"MuJoCo Go2 scene file not found: {path}")

        import mujoco  # noqa: PLC0415

        self._mj = mujoco
        self._scene_path = path
        self._realtime = bool(realtime)
        self._use_viewer = bool(viewer)
        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.data = mujoco.MjData(self.model)

        self._has_free_root = (
            self.model.njnt > 0 and self.model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
        )

        # Actuator mapping via actuator_trnid -> jnt_qposadr / jnt_dofadr.
        # This guarantees SDK2 FR(0..2), FL(3..5), RR(6..8), RL(9..11) indexing
        # even though go2.xml declares joints in FL, FR, RL, RR order.
        self._actuators: list[tuple[int, int, int, float, float, float, float]] = []
        for aid in range(min(self.model.nu, GO2_NUM_MOTOR)):
            jid = int(self.model.actuator_trnid[aid][0])
            qadr = int(self.model.jnt_qposadr[jid])
            dadr = int(self.model.jnt_dofadr[jid])
            lo = float(self.model.actuator_ctrlrange[aid][0])
            hi = float(self.model.actuator_ctrlrange[aid][1])
            if lo == 0.0 and hi == 0.0:
                lo, hi = -45.43, 45.43
            self._actuators.append((aid, qadr, dadr, DEFAULT_KP[aid], DEFAULT_KD[aid], lo, hi))

        # Initialize pose into STAND_READY_POSE using mapped qpos_adr
        self._base_x = 0.0
        self._base_y = 0.0
        self._base_z = 0.28
        self._base_yaw = 0.0
        self._euler_roll = 0.0
        self._euler_pitch = 0.0
        self._euler_yaw = 0.0
        if self._has_free_root:
            self.data.qpos[0:7] = [0.0, 0.0, self._base_z, 1.0, 0.0, 0.0, 0.0]
        for aid, qadr, _dadr, _kp, _kd, _lo, _hi in self._actuators:
            self.data.qpos[qadr] = STAND_READY_POSE[aid]
        mujoco.mj_forward(self.model, self.data)

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._closed = False
        self._viewer = None

        self._posture: str = "balance_stand"
        self._speed_level: int = 0
        self._motion_mode: str = ""
        self._vui_volume: int = 5
        self._vui_brightness: int = 5
        self._obstacles_avoid: bool = False
        self._cmd_vel: dict[str, float] = {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}
        self._gait_phase: float = 0.0
        self._gesture: Optional[str] = None
        self._gesture_phase: float = 0.0
        self._gesture_until: float = 0.0
        self._step_count: int = 0
        self._battery_soc: float = 95.0

        self._lowcmd_active: bool = False
        self._lowcmd_targets: list[tuple[int, float, float, float, float, float]] = [
            (0, 0.0, 0.0, 0.0, 0.0, 0.0) for _ in range(GO2_NUM_MOTOR)
        ]
        self._latest_state: Optional[_SimLowState] = None

        self.sport_client = _SimSportClient(self)
        self.vui_client = _SimVuiClient(self)
        self.obstacles_client = _SimObstaclesAvoidClient(self)
        self.motion_switcher = _SimMotionSwitcher(self)
        self.lowstate_sub = _SimLowStateSub(self)
        self.lowcmd_publisher = _SimLowCmdPublisher(self)

        with self._lock:
            self._refresh_lowstate_locked()

        if self._use_viewer:
            import mujoco.viewer  # noqa: PLC0415

            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)

        self._thread = threading.Thread(
            target=self._sim_loop, name="unitree-go2-mujoco-sim", daemon=True
        )
        self._thread.start()

    # ---- high-level & low-level control setters ----

    def _engage_damp(self) -> None:
        with self._lock:
            self._posture = "damp"
            self._cmd_vel = {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}
            self._gesture = None
            self._lowcmd_active = False

    def _set_posture(self, posture: str) -> None:
        with self._lock:
            self._posture = posture
            self._lowcmd_active = False
            self._gesture = None
            if posture in ("stand_down", "sit", "damp"):
                self._cmd_vel = {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}
            if posture in ("balance_stand", "stand_up", "stand_down", "sit"):
                self._euler_roll = 0.0
                self._euler_pitch = 0.0
                self._euler_yaw = 0.0

    def _set_speed_level(self, level: int) -> None:
        with self._lock:
            self._speed_level = max(-1, min(1, int(level)))

    def _set_velocity(self, vx: float, vy: float, vyaw: float) -> None:
        try:
            fvx = _finite(vx, "vx")
            fvy = _finite(vy, "vy")
            fvyaw = _finite(vyaw, "vyaw")
        except (TypeError, ValueError):
            with self._lock:
                self._cmd_vel = {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}
            return
        with self._lock:
            if self._posture in ("damp", "stand_down", "sit"):
                self._cmd_vel = {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}
                return
            self._lowcmd_active = False
            self._cmd_vel = {"vx": fvx, "vy": fvy, "vyaw": fvyaw}

    def _set_euler(self, roll: float, pitch: float, yaw: float) -> None:
        try:
            fr = _finite(roll, "roll")
            fp = _finite(pitch, "pitch")
            fy = _finite(yaw, "yaw")
        except (TypeError, ValueError):
            return
        with self._lock:
            if self._posture in ("damp", "stand_down"):
                return
            self._lowcmd_active = False
            self._euler_roll = max(-0.5, min(0.5, fr))
            self._euler_pitch = max(-0.5, min(0.5, fp))
            self._euler_yaw = max(-0.6, min(0.6, fy))

    def _start_gesture(self, kind: str) -> None:
        with self._lock:
            if self._posture == "damp":
                return
            self._lowcmd_active = False
            self._posture = "balance_stand"
            self._cmd_vel = {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}
            self._gesture = kind
            self._gesture_phase = 0.0
            self._gesture_until = time.monotonic() + 3.0

    def _apply_lowcmd(self, low_cmd: Any) -> None:
        cmds = getattr(low_cmd, "motor_cmd", [])
        parsed: list[tuple[int, float, float, float, float, float]] = []
        any_enabled = False
        for i in range(GO2_NUM_MOTOR):
            if i < len(cmds):
                mc = cmds[i]
                try:
                    raw_mode = getattr(mc, "mode", 0)
                    if isinstance(raw_mode, bool):
                        return
                    mode = int(raw_mode)
                    q = _finite(getattr(mc, "q", 0.0), "q")
                    dq = _finite(getattr(mc, "dq", 0.0), "dq")
                    kp = _finite(getattr(mc, "kp", 0.0), "kp")
                    kd = _finite(getattr(mc, "kd", 0.0), "kd")
                    tau = _finite(getattr(mc, "tau", 0.0), "tau")
                except (TypeError, ValueError):
                    return
                if mode != 0:
                    any_enabled = True
                parsed.append((mode, q, dq, kp, kd, tau))
            else:
                parsed.append((0, 0.0, 0.0, 0.0, 0.0, 0.0))
        with self._lock:
            if self._posture == "damp" and any_enabled:
                self._posture = "balance_stand"
            self._lowcmd_targets = parsed
            self._lowcmd_active = any_enabled

    # ---- physics loop ----

    def _sim_loop(self) -> None:
        dt = float(self.model.opt.timestep)
        substeps = max(1, int(round(0.006 / dt)))  # ~6 ms control batch
        tick_wall = substeps * dt
        while not self._stop_evt.is_set():
            t0 = time.monotonic()
            with self._lock:
                self._step_batch_locked(substeps, dt)
                self._refresh_lowstate_locked()
                if self._viewer is not None and self._viewer.is_running():
                    self._viewer.sync()
            if self._realtime:
                rem = tick_wall - (time.monotonic() - t0)
                if rem > 0:
                    self._stop_evt.wait(rem)
            else:
                self._stop_evt.wait(0.001)

    def _step_batch_locked(self, substeps: int, dt: float) -> None:
        batch_dt = substeps * dt
        lowcmd_active = self._lowcmd_active
        posture = self._posture
        vx, vy, vyaw = self._cmd_vel["vx"], self._cmd_vel["vy"], self._cmd_vel["vyaw"]

        q_targets = list(STAND_READY_POSE)
        z_target = self._base_z if posture == "damp" else 0.28
        roll_target = self._euler_roll
        pitch_target = self._euler_pitch
        yaw_offset = self._euler_yaw

        if not lowcmd_active:
            if posture == "stand_down":
                z_target = 0.14
                q_targets = list(STAND_DOWN_POSE)
            elif posture == "sit":
                z_target = 0.21
                pitch_target = -0.25
                q_targets[Go2JointIndex.FR_THIGH] = 0.72
                q_targets[Go2JointIndex.FR_CALF] = -1.45
                q_targets[Go2JointIndex.FL_THIGH] = 0.72
                q_targets[Go2JointIndex.FL_CALF] = -1.45
                q_targets[Go2JointIndex.RR_THIGH] = 1.45
                q_targets[Go2JointIndex.RR_CALF] = -2.65
                q_targets[Go2JointIndex.RL_THIGH] = 1.45
                q_targets[Go2JointIndex.RL_CALF] = -2.65
            elif posture in ("balance_stand", "stand_up", "static_walk", "trot_run"):
                speed_scale = {-1: 0.7, 0: 1.0, 1: 1.35}.get(self._speed_level, 1.0)
                if posture == "trot_run":
                    speed_scale *= 1.25
                svx, svy, svyaw = vx * speed_scale, vy * speed_scale, vyaw * speed_scale
                speed = math.hypot(svx, svy) + abs(svyaw)
                if speed > 1e-4:
                    cy, sy = math.cos(self._base_yaw), math.sin(self._base_yaw)
                    self._base_x += (cy * svx - sy * svy) * batch_dt
                    self._base_y += (sy * svx + cy * svy) * batch_dt
                    self._base_yaw += svyaw * batch_dt
                    freq = 6.5 if posture == "trot_run" else 5.0
                    self._gait_phase += batch_dt * (freq + 3.0 * min(speed, 1.5))
                    amp = min(0.32, 0.28 * speed)
                    s = math.sin(self._gait_phase)
                    # Diagonal-pair trot gait: FR + RL in phase, FL + RR opposite phase
                    q_targets[Go2JointIndex.FR_THIGH] = 0.9 - amp * s
                    q_targets[Go2JointIndex.FR_CALF] = -1.8 - max(0.0, amp * 1.1 * s)
                    q_targets[Go2JointIndex.RL_THIGH] = 0.9 - amp * s
                    q_targets[Go2JointIndex.RL_CALF] = -1.8 - max(0.0, amp * 1.1 * s)
                    q_targets[Go2JointIndex.FL_THIGH] = 0.9 + amp * s
                    q_targets[Go2JointIndex.FL_CALF] = -1.8 - max(0.0, amp * 1.1 * (-s))
                    q_targets[Go2JointIndex.RR_THIGH] = 0.9 + amp * s
                    q_targets[Go2JointIndex.RR_CALF] = -1.8 - max(0.0, amp * 1.1 * (-s))

                if self._gesture is not None:
                    if time.monotonic() > self._gesture_until:
                        self._gesture = None
                    elif self._gesture == "hello":
                        self._gesture_phase += batch_dt * 6.5
                        pitch_target = -0.18
                        q_targets[Go2JointIndex.FR_HIP] = -0.15
                        q_targets[Go2JointIndex.FR_THIGH] = 0.15 - 0.15 * math.sin(self._gesture_phase)
                        q_targets[Go2JointIndex.FR_CALF] = -0.95 + 0.25 * math.cos(self._gesture_phase)
                        q_targets[Go2JointIndex.RR_THIGH] = 1.15
                        q_targets[Go2JointIndex.RL_THIGH] = 1.15
                    elif self._gesture == "stretch":
                        self._gesture_phase += batch_dt * 2.5
                        z_target = 0.24
                        pitch_target = 0.22
                        q_targets[Go2JointIndex.FR_THIGH] = 0.35
                        q_targets[Go2JointIndex.FR_CALF] = -1.05
                        q_targets[Go2JointIndex.FL_THIGH] = 0.35
                        q_targets[Go2JointIndex.FL_CALF] = -1.05
                        q_targets[Go2JointIndex.RR_THIGH] = 0.85
                        q_targets[Go2JointIndex.RR_CALF] = -1.65
                        q_targets[Go2JointIndex.RL_THIGH] = 0.85
                        q_targets[Go2JointIndex.RL_CALF] = -1.65

        self._base_z = z_target
        root_quat = _rpy_to_quat(roll_target, pitch_target, self._base_yaw + yaw_offset)

        for _ in range(substeps):
            if lowcmd_active:
                for aid, qadr, dadr, _kp, _kd, lo, hi in self._actuators:
                    mode, q_des, dq_des, kp, kd, tau_ff = self._lowcmd_targets[aid]
                    if mode == 0:
                        self.data.ctrl[aid] = 0.0
                    else:
                        q_cur = float(self.data.qpos[qadr])
                        qd_cur = float(self.data.qvel[dadr])
                        tau = tau_ff + kp * (q_des - q_cur) + kd * (dq_des - qd_cur)
                        self.data.ctrl[aid] = max(lo, min(hi, tau))
            elif posture == "damp":
                for aid, _qadr, dadr, _kp, kd, lo, hi in self._actuators:
                    tau = -(kd * 4.0) * float(self.data.qvel[dadr])
                    self.data.ctrl[aid] = max(lo, min(hi, tau))
            else:
                for aid, qadr, dadr, kp, kd, lo, hi in self._actuators:
                    q_cur = float(self.data.qpos[qadr])
                    qd_cur = float(self.data.qvel[dadr])
                    tau = kp * (q_targets[aid] - q_cur) - kd * qd_cur
                    self.data.ctrl[aid] = max(lo, min(hi, tau))

            if self._has_free_root:
                self._pin_root_locked(root_quat)
            self._mj.mj_step(self.model, self.data)
            if self._has_free_root:
                self._pin_root_locked(root_quat)
            self._step_count += 1

        self._battery_soc = max(5.0, round(self._battery_soc - 0.00005, 4))

    def _pin_root_locked(self, quat: Tuple[float, float, float, float]) -> None:
        self.data.qpos[0] = self._base_x
        self.data.qpos[1] = self._base_y
        self.data.qpos[2] = self._base_z
        self.data.qpos[3] = quat[0]
        self.data.qpos[4] = quat[1]
        self.data.qpos[5] = quat[2]
        self.data.qpos[6] = quat[3]
        self.data.qvel[0:6] = 0.0

    def _refresh_lowstate_locked(self) -> None:
        yaw_total = self._base_yaw + self._euler_yaw
        qw, qx, qy, qz = _rpy_to_quat(self._euler_roll, self._euler_pitch, yaw_total)
        motors: list[_SimMotorState] = []
        for aid, qadr, dadr, _kp, _kd, _lo, _hi in self._actuators:
            motors.append(
                _SimMotorState(
                    q=round(float(self.data.qpos[qadr]), 5),
                    dq=round(float(self.data.qvel[dadr]), 5),
                    tau_est=round(float(self.data.ctrl[aid]), 4),
                    temperature=32,
                    mode=0 if self._posture == "damp" else 1,
                    lost=False,
                )
            )
        self._latest_state = _SimLowState(
            tick=self._step_count,
            imu_state=_SimImuState(
                accelerometer=[0.0, 0.0, 9.81],
                gyroscope=[0.0, 0.0, round(self._cmd_vel["vyaw"], 4)],
                quaternion=[round(qw, 5), round(qx, 5), round(qy, 5), round(qz, 5)],
                rpy=[round(self._euler_roll, 5), round(self._euler_pitch, 5), round(yaw_total, 5)],
                temperature=30,
            ),
            motor_state=motors,
            bms_state={
                "soc": self._battery_soc,
                "voltage": 29.4,
                "sim_step_count": self._step_count,
                "sim_base_pose": {
                    "x": round(self._base_x, 5),
                    "y": round(self._base_y, 5),
                    "z": round(self._base_z, 5),
                    "yaw": round(self._base_yaw, 5),
                },
            },
        )

    def _latest_lowstate(self) -> Optional[_SimLowState]:
        with self._lock:
            return self._latest_state

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "step_count": self._step_count,
                "sim_time_s": round(float(self.data.time), 4),
                "posture": self._posture,
                "speed_level": self._speed_level,
                "lowcmd_active": self._lowcmd_active,
                "base_pose": {
                    "x": round(self._base_x, 5),
                    "y": round(self._base_y, 5),
                    "z": round(self._base_z, 5),
                    "yaw": round(self._base_yaw, 5),
                },
                "cmd_vel": dict(self._cmd_vel),
            }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_evt.set()
        self._thread.join(timeout=2.0)
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:  # noqa: BLE001
                pass
            self._viewer = None
