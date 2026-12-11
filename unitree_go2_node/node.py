"""UnitreeGo2Node — Dora 1.0/1.1 vendor adapter for Unitree Go2 quadruped.

Conforms to SPEC-VENDOR-NODE-V1 (`vendor-spec/1`) with 4 common verbs plus
28 Go2 verbs across sport, vui, obstacles_avoid, motion_switcher, and lowcmd
families. Supports three backends:
  - Real hardware via `unitree_sdk2_python` (CycloneDDS)
  - 12-DOF MuJoCo simulation (`UNITREE_GO2_MUJOCO_SIM=1`, `GO2_MUJOCO_SCENE`)
  - Offline fakes (`UNITREE_GO2_DISABLE_DDS=1`)
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Optional

import pyarrow as pa

from unitree_go2_node._lowcmd import GO2_NUM_MOTOR, HoldPose, Off, STAND_READY_POSE
from unitree_go2_node._watchdog import HeartbeatWatchdog
from unitree_go2_node.client.types import Go2MotionMode, Go2SpeedLevel

logger = logging.getLogger(__name__)

NODE_VERSION = "0.1.0"
VENDOR = "unitree"
MODEL = "go2"
SUPPORTED_SPEC_MAJOR = 1
SDK_VERSION = "unitree_sdk2 v2.x"

_ADVERTISED_VERBS = (
    # Common (4)
    "robot.get_capabilities",
    "robot.heartbeat",
    "robot.estop",
    "robot.release_control",
    # Sport high-level locomotion & posture (15)
    "vendor.unitree.go2.sport.balance_stand",
    "vendor.unitree.go2.sport.stand_up",
    "vendor.unitree.go2.sport.stand_down",
    "vendor.unitree.go2.sport.recovery_stand",
    "vendor.unitree.go2.sport.stop_move",
    "vendor.unitree.go2.sport.damp",
    "vendor.unitree.go2.sport.move",
    "vendor.unitree.go2.sport.euler",
    "vendor.unitree.go2.sport.sit",
    "vendor.unitree.go2.sport.rise_sit",
    "vendor.unitree.go2.sport.speed_level",
    "vendor.unitree.go2.sport.hello",
    "vendor.unitree.go2.sport.stretch",
    "vendor.unitree.go2.sport.static_walk",
    "vendor.unitree.go2.sport.trot_run",
    # VUI (4)
    "vendor.unitree.go2.vui.get_volume",
    "vendor.unitree.go2.vui.set_volume",
    "vendor.unitree.go2.vui.get_brightness",
    "vendor.unitree.go2.vui.set_brightness",
    # ObstaclesAvoid (2)
    "vendor.unitree.go2.obstacles_avoid.get",
    "vendor.unitree.go2.obstacles_avoid.set",
    # MotionSwitcher (3)
    "vendor.unitree.go2.motion_switcher.check",
    "vendor.unitree.go2.motion_switcher.select",
    "vendor.unitree.go2.motion_switcher.release",
    # LowCmd direct 12-DOF actuator control (4)
    "vendor.unitree.go2.lowcmd.disable",
    "vendor.unitree.go2.lowcmd.hold_zero",
    "vendor.unitree.go2.lowcmd.stand_ready",
    "vendor.unitree.go2.lowcmd.set_pose",
)

_VERB_SAFETY_TIER: dict[str, str] = {
    "robot.get_capabilities": "observe",
    "robot.heartbeat": "observe",
    "robot.estop": "emergency_override",
    "robot.release_control": "emergency_override",
    # Sport
    "vendor.unitree.go2.sport.damp": "safe_motion",
    "vendor.unitree.go2.sport.balance_stand": "safe_motion",
    "vendor.unitree.go2.sport.stand_up": "safe_motion",
    "vendor.unitree.go2.sport.stand_down": "safe_motion",
    "vendor.unitree.go2.sport.recovery_stand": "safe_motion",
    "vendor.unitree.go2.sport.stop_move": "safe_motion",
    "vendor.unitree.go2.sport.move": "safe_motion",
    "vendor.unitree.go2.sport.euler": "safe_motion",
    "vendor.unitree.go2.sport.sit": "safe_motion",
    "vendor.unitree.go2.sport.rise_sit": "safe_motion",
    "vendor.unitree.go2.sport.speed_level": "safe_motion",
    "vendor.unitree.go2.sport.hello": "safe_motion",
    "vendor.unitree.go2.sport.stretch": "safe_motion",
    "vendor.unitree.go2.sport.static_walk": "safe_motion",
    "vendor.unitree.go2.sport.trot_run": "full_actuation",
    # VUI
    "vendor.unitree.go2.vui.get_volume": "observe",
    "vendor.unitree.go2.vui.set_volume": "observe",
    "vendor.unitree.go2.vui.get_brightness": "observe",
    "vendor.unitree.go2.vui.set_brightness": "observe",
    # ObstaclesAvoid
    "vendor.unitree.go2.obstacles_avoid.get": "observe",
    "vendor.unitree.go2.obstacles_avoid.set": "safe_motion",
    # MotionSwitcher
    "vendor.unitree.go2.motion_switcher.check": "observe",
    "vendor.unitree.go2.motion_switcher.select": "safe_motion",
    "vendor.unitree.go2.motion_switcher.release": "safe_motion",
    # LowCmd
    "vendor.unitree.go2.lowcmd.disable": "full_actuation",
    "vendor.unitree.go2.lowcmd.hold_zero": "full_actuation",
    "vendor.unitree.go2.lowcmd.stand_ready": "full_actuation",
    "vendor.unitree.go2.lowcmd.set_pose": "full_actuation",
}


class _InvalidParamsError(ValueError):
    pass


class _ControllerBusyError(RuntimeError):
    pass


class _VendorUnreachableError(RuntimeError):
    pass


class _VendorError(RuntimeError):
    def __init__(self, code: int, msg: str, details: Optional[dict] = None) -> None:
        super().__init__(msg)
        self.code = code
        self.msg = msg
        self.details = details or {}


def _now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _spec_major_compatible(spec_version: str, supported_major: int) -> bool:
    try:
        return int(str(spec_version).split(".", 1)[0]) == supported_major
    except (ValueError, AttributeError):
        return False


def _caller_id(envelope: dict) -> str:
    principal = envelope.get("principal")
    if isinstance(principal, str) and principal.strip():
        return principal.strip()
    auth = envelope.get("auth") or {}
    if isinstance(auth, dict) and auth.get("cmd_token"):
        return str(auth["cmd_token"])
    return "anonymous"


def _finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise _InvalidParamsError(f"params.{name} must be a finite number")
    f = float(val)
    if not math.isfinite(f):
        raise _InvalidParamsError(f"params.{name} must be finite")
    return f


def _positive_duration(params: dict, default: float = 2.0) -> float:
    raw = params.get("duration_s", default)
    val = _finite_float(raw, "duration_s")
    if val <= 0:
        raise _InvalidParamsError("params.duration_s must be positive")
    return val


def _stream_envelope(*, source: str, stream: str, schema: str, seq: int, payload: dict) -> dict:
    return {
        "envelope_version": "1.0",
        "spec_version": "1.0.0",
        "source": source,
        "stream": stream,
        "schema": schema,
        "seq": seq,
        "ts": _now_iso(),
        "payload": payload,
    }


def _unwrap_sdk_result(res: Any) -> Any:
    if isinstance(res, tuple) and len(res) == 2:
        code, val = res
        if isinstance(code, int) and code != 0:
            raise _VendorError(code, f"unitree_sdk2 returned error code {code}")
        return val
    if isinstance(res, int) and res != 0:
        raise _VendorError(res, f"unitree_sdk2 returned error code {res}")
    return res


class UnitreeGo2Node:
    """Dora 1.0/1.1 node implementing SPEC-VENDOR-NODE-V1 for Unitree Go2."""

    def __init__(
        self,
        *,
        sport_client: Any = None,
        vui_client: Any = None,
        obstacles_client: Any = None,
        motion_switcher: Any = None,
        lowstate_sub: Any = None,
        controller_guard: Any = None,
        lowcmd_controller: Any = None,
    ) -> None:
        self._robot_id = os.environ["ROBOT_ID"]
        heartbeat_timeout_ms = int(os.environ.get("HEARTBEAT_TIMEOUT_MS", "500"))
        self._heartbeat_timeout_ms = heartbeat_timeout_ms
        self._state_downsample_hz = float(os.environ.get("STATE_DOWNSAMPLE_HZ", "50"))

        self._sport = sport_client
        self._vui = vui_client
        self._obstacles = obstacles_client
        self._switcher = motion_switcher
        self._lowstate_sub = lowstate_sub
        self._guard = controller_guard
        self._lowcmd = lowcmd_controller

        self._slot_lock = threading.Lock()
        self._slot_holder: Optional[str] = None

        if heartbeat_timeout_ms > 0:
            self._watchdog: Optional[HeartbeatWatchdog] = HeartbeatWatchdog(
                timeout_s=heartbeat_timeout_ms / 1000.0,
                on_timeout=self._on_deadman,
            )
        else:
            self._watchdog = None

        self._dedup_cache: dict[str, tuple[float, dict]] = {}
        self._dedup_lock = threading.Lock()
        self._dedup_window_s = 300.0

        self._state_seq = 0
        self._safety_seq = 0
        self._seq_lock = threading.Lock()
        self._started = False
        self._stop_event = threading.Event()
        self._workers: list[threading.Thread] = []
        self._vendor_unreachable_published = False

        self._handlers: dict[str, Callable[[dict, dict, Any], dict]] = {
            "robot.get_capabilities": self._h_get_capabilities,
            "robot.heartbeat": self._h_heartbeat,
            "robot.estop": self._h_estop,
            "robot.release_control": self._h_release_control,
            # Sport
            "vendor.unitree.go2.sport.damp": self._h_sport_damp,
            "vendor.unitree.go2.sport.balance_stand": self._h_sport_simple("BalanceStand"),
            "vendor.unitree.go2.sport.stand_up": self._h_sport_simple("StandUp"),
            "vendor.unitree.go2.sport.stand_down": self._h_sport_simple("StandDown"),
            "vendor.unitree.go2.sport.recovery_stand": self._h_sport_simple("RecoveryStand"),
            "vendor.unitree.go2.sport.stop_move": self._h_sport_simple("StopMove"),
            "vendor.unitree.go2.sport.move": self._h_sport_move,
            "vendor.unitree.go2.sport.euler": self._h_sport_euler,
            "vendor.unitree.go2.sport.sit": self._h_sport_simple("Sit"),
            "vendor.unitree.go2.sport.rise_sit": self._h_sport_simple("RiseSit"),
            "vendor.unitree.go2.sport.speed_level": self._h_sport_speed_level,
            "vendor.unitree.go2.sport.hello": self._h_sport_simple("Hello"),
            "vendor.unitree.go2.sport.stretch": self._h_sport_simple("Stretch"),
            "vendor.unitree.go2.sport.static_walk": self._h_sport_simple("StaticWalk"),
            "vendor.unitree.go2.sport.trot_run": self._h_sport_simple("TrotRun"),
            # VUI
            "vendor.unitree.go2.vui.get_volume": self._h_vui_get_volume,
            "vendor.unitree.go2.vui.set_volume": self._h_vui_set_volume,
            "vendor.unitree.go2.vui.get_brightness": self._h_vui_get_brightness,
            "vendor.unitree.go2.vui.set_brightness": self._h_vui_set_brightness,
            # ObstaclesAvoid
            "vendor.unitree.go2.obstacles_avoid.get": self._h_obs_get,
            "vendor.unitree.go2.obstacles_avoid.set": self._h_obs_set,
            # MotionSwitcher
            "vendor.unitree.go2.motion_switcher.check": self._h_ms_check,
            "vendor.unitree.go2.motion_switcher.select": self._h_ms_select,
            "vendor.unitree.go2.motion_switcher.release": self._h_ms_release,
            # LowCmd
            "vendor.unitree.go2.lowcmd.disable": self._h_lowcmd_disable,
            "vendor.unitree.go2.lowcmd.hold_zero": self._h_lowcmd_hold_zero,
            "vendor.unitree.go2.lowcmd.stand_ready": self._h_lowcmd_stand_ready,
            "vendor.unitree.go2.lowcmd.set_pose": self._h_lowcmd_set_pose,
        }

    # ---- Dora event loop ----

    def on_event(self, event: dict[str, Any], node: Any) -> None:
        if event.get("type") != "INPUT" or event.get("id") != "cmd_request":
            return
        value = event.get("value")
        if value is None:
            return
        try:
            decoded = value.to_pylist() if hasattr(value, "to_pylist") else list(value)
            if not decoded:
                return
            envelope = json.loads(decoded[0]) if isinstance(decoded[0], str) else decoded[0]
        except (json.JSONDecodeError, TypeError, IndexError):
            logger.exception("failed to decode cmd_request value")
            return

        if not isinstance(envelope, dict):
            logger.warning("ignoring non-object cmd_request envelope: %r", type(envelope).__name__)
            return

        if envelope.get("target") != self._robot_id:
            return

        spec_version = envelope.get("spec_version", "1.0.0")
        if not _spec_major_compatible(spec_version, SUPPORTED_SPEC_MAJOR):
            self._send_response(
                node,
                self._error_response(
                    envelope,
                    "SPEC_MAJOR_MISMATCH",
                    f"spec_version {spec_version!r} not compatible with 1.x.x",
                ),
            )
            return

        raw_req_id = envelope.get("request_id", "")
        if raw_req_id is None:
            req_id = ""
        elif isinstance(raw_req_id, str):
            req_id = raw_req_id
        else:
            self._send_response(
                node,
                self._error_response(envelope, "INVALID_PARAMS", "envelope.request_id must be a string"),
            )
            return
        if req_id:
            with self._dedup_lock:
                now = time.monotonic()
                self._dedup_cache = {
                    k: (ts, resp)
                    for k, (ts, resp) in self._dedup_cache.items()
                    if now - ts < self._dedup_window_s
                }
                cached = self._dedup_cache.get(req_id)
                if cached is not None:
                    self._send_response(node, cached[1])
                    return

        verb = envelope.get("verb", "")
        raw_params = envelope.get("params")
        handler = self._handlers.get(verb) if isinstance(verb, str) else None
        if handler is None:
            response = self._error_response(envelope, "VERB_UNSUPPORTED", f"no handler for verb {verb!r}")
        elif raw_params is not None and not isinstance(raw_params, dict):
            response = self._error_response(envelope, "INVALID_PARAMS", "envelope.params must be an object")
        else:
            try:
                data = handler(raw_params or {}, envelope, node)
                response = self._ok_response(envelope, data)
            except _InvalidParamsError as exc:
                response = self._error_response(envelope, "INVALID_PARAMS", str(exc))
            except _ControllerBusyError as exc:
                response = self._error_response(envelope, "CONTROLLER_BUSY", str(exc))
            except _VendorUnreachableError as exc:
                response = self._error_response(envelope, "VENDOR_UNREACHABLE", str(exc))
            except _VendorError as exc:
                response = self._error_response(
                    envelope, "VENDOR_ERROR", exc.msg, {"vendor_code": exc.code, **exc.details}
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("handler for %s raised", verb)
                response = self._error_response(envelope, "INTERNAL", f"{type(exc).__name__}: {exc}")

        if req_id:
            with self._dedup_lock:
                self._dedup_cache[req_id] = (time.monotonic(), response)

        self._send_response(node, response)

    # ---- slot / safe-stop helpers ----

    def _claim_motion_slot(self, caller: str) -> None:
        with self._slot_lock:
            held = self._slot_holder
            if held is None:
                self._slot_holder = caller
            elif held != caller:
                raise _ControllerBusyError(
                    f"controller slot held by {held!r}; caller {caller!r} must wait"
                )
            newly_claimed = held is None
        if self._watchdog is not None:
            if newly_claimed:
                self._watchdog.set_motion_active(True)
            self._watchdog.beat()

    def _disarm_lowcmd(self) -> None:
        if self._lowcmd is not None:
            try:
                if hasattr(self._lowcmd, "disarm"):
                    self._lowcmd.disarm()
                else:
                    self._lowcmd.set_routine(Off())
            except Exception:  # noqa: BLE001
                logger.exception("failed to disarm lowcmd")

    def _safe_stop_via_damp(self) -> None:
        self._disarm_lowcmd()
        if self._sport is not None:
            try:
                self._sport.Damp()
            except Exception:  # noqa: BLE001
                logger.exception("SportClient.Damp() failed during safe-stop")

    def _on_deadman(self) -> None:
        with self._slot_lock:
            self._slot_holder = None
        self._safe_stop_via_damp()

    def _require_sport(self) -> Any:
        if self._sport is None:
            raise _VendorUnreachableError("SportClient not wired")
        return self._sport

    def _require_vui(self) -> Any:
        if self._vui is None:
            raise _VendorUnreachableError("VuiClient not wired")
        return self._vui

    def _require_obstacles(self) -> Any:
        if self._obstacles is None:
            raise _VendorUnreachableError("ObstaclesAvoidClient not wired")
        return self._obstacles

    def _require_switcher(self) -> Any:
        if self._switcher is None:
            raise _VendorUnreachableError("MotionSwitcherClient not wired")
        return self._switcher

    def _require_lowcmd(self) -> Any:
        if self._lowcmd is None:
            raise _VendorUnreachableError("LowCmdController not wired")
        return self._lowcmd

    # ---- common verbs ----

    def _h_get_capabilities(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        del params, envelope, dora_node
        return self._build_capabilities_advert()

    def _h_heartbeat(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        del params, envelope, dora_node
        if self._watchdog is not None:
            self._watchdog.beat()
        return {"ok": True, "deadline_ms": int(self._heartbeat_timeout_ms)}

    def _h_estop(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        del envelope
        reason = str((params or {}).get("reason", "estop"))
        if self._watchdog is not None:
            self._watchdog.set_motion_active(False)
        with self._slot_lock:
            self._slot_holder = None
        self._safe_stop_via_damp()
        self._publish_safety_event(dora_node, {"event": "estop_triggered", "details": {"reason": reason}})
        return {"applied": True, "action": "SportClient.Damp()"}

    def _h_release_control(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        del params
        caller = _caller_id(envelope)
        with self._slot_lock:
            if self._slot_holder is None:
                return {"applied": True}
            if self._slot_holder != caller:
                return {"applied": False, "reason": "caller does not hold motion slot"}
            self._slot_holder = None
        if self._watchdog is not None:
            self._watchdog.set_motion_active(False)
        self._safe_stop_via_damp()
        self._publish_safety_event(dora_node, {"event": "controller_lost", "details": {"caller": caller}})
        return {"applied": True}

    # ---- sport verbs ----

    def _h_sport_damp(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        del params, envelope, dora_node
        if self._watchdog is not None:
            self._watchdog.set_motion_active(False)
        with self._slot_lock:
            self._slot_holder = None
        self._disarm_lowcmd()
        if self._sport is not None:
            _unwrap_sdk_result(self._sport.Damp())
        return {"applied": True}

    def _h_sport_simple(self, method_name: str) -> Callable[[dict, dict, Any], dict]:
        def _handler(params: dict, envelope: dict, dora_node: Any) -> dict:
            del params, dora_node
            sport = self._require_sport()
            self._claim_motion_slot(_caller_id(envelope))
            self._disarm_lowcmd()
            _unwrap_sdk_result(getattr(sport, method_name)())
            return {"applied": True, "method": method_name}

        return _handler

    def _h_sport_move(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        del dora_node
        if not all(k in params for k in ("vx", "vy", "vyaw")):
            raise _InvalidParamsError("params.vx, params.vy, and params.vyaw are required")
        vx = _finite_float(params["vx"], "vx")
        vy = _finite_float(params["vy"], "vy")
        vyaw = _finite_float(params["vyaw"], "vyaw")
        sport = self._require_sport()
        self._claim_motion_slot(_caller_id(envelope))
        self._disarm_lowcmd()
        _unwrap_sdk_result(sport.Move(vx, vy, vyaw))
        return {"applied": True, "vx": vx, "vy": vy, "vyaw": vyaw}

    def _h_sport_euler(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        del dora_node
        if not all(k in params for k in ("roll", "pitch", "yaw")):
            raise _InvalidParamsError("params.roll, params.pitch, and params.yaw are required")
        roll = _finite_float(params["roll"], "roll")
        pitch = _finite_float(params["pitch"], "pitch")
        yaw = _finite_float(params["yaw"], "yaw")
        sport = self._require_sport()
        self._claim_motion_slot(_caller_id(envelope))
        self._disarm_lowcmd()
        _unwrap_sdk_result(sport.Euler(roll, pitch, yaw))
        return {"applied": True, "roll": roll, "pitch": pitch, "yaw": yaw}

    def _h_sport_speed_level(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        del dora_node
        raw = params.get("level")
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise _InvalidParamsError("params.level must be an integer (-1, 0, or 1)")
        allowed = {lvl.value for lvl in Go2SpeedLevel}
        if raw not in allowed:
            raise _InvalidParamsError(f"params.level must be one of {sorted(allowed)}")
        sport = self._require_sport()
        self._claim_motion_slot(_caller_id(envelope))
        self._disarm_lowcmd()
        _unwrap_sdk_result(sport.SpeedLevel(raw))
        return {"applied": True, "level": raw}

    # ---- VUI verbs ----

    def _h_vui_get_volume(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        del params, envelope, dora_node
        val = _unwrap_sdk_result(self._require_vui().GetVolume())
        return {"level": int(val)}

    def _h_vui_set_volume(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        del envelope, dora_node
        raw = params.get("level")
        if isinstance(raw, bool) or not isinstance(raw, int) or not (0 <= raw <= 10):
            raise _InvalidParamsError("params.level must be an integer in [0, 10]")
        _unwrap_sdk_result(self._require_vui().SetVolume(raw))
        return {"applied": True, "level": raw}

    def _h_vui_get_brightness(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        del params, envelope, dora_node
        val = _unwrap_sdk_result(self._require_vui().GetBrightness())
        return {"level": int(val)}

    def _h_vui_set_brightness(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        del envelope, dora_node
        raw = params.get("level")
        if isinstance(raw, bool) or not isinstance(raw, int) or not (0 <= raw <= 10):
            raise _InvalidParamsError("params.level must be an integer in [0, 10]")
        _unwrap_sdk_result(self._require_vui().SetBrightness(raw))
        return {"applied": True, "level": raw}

    # ---- ObstaclesAvoid verbs ----

    def _h_obs_get(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        del params, envelope, dora_node
        val = _unwrap_sdk_result(self._require_obstacles().SwitchGet())
        return {"enabled": bool(val)}

    def _h_obs_set(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        del envelope, dora_node
        raw = params.get("enabled")
        if not isinstance(raw, bool):
            raise _InvalidParamsError("params.enabled must be a boolean")
        _unwrap_sdk_result(self._require_obstacles().SwitchSet(raw))
        return {"applied": True, "enabled": raw}

    # ---- MotionSwitcher verbs ----

    def _h_ms_check(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        del params, envelope, dora_node
        raw = self._require_switcher().CheckMode()
        mode = _unwrap_sdk_result(raw) if isinstance(raw, tuple) else raw
        if isinstance(mode, dict):
            mode = mode.get("name", "")
        return {"mode": "" if mode is None else str(mode)}

    def _h_ms_select(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        del envelope, dora_node
        raw = params.get("mode")
        allowed = {m.value for m in Go2MotionMode}
        if not isinstance(raw, str) or raw not in allowed:
            raise _InvalidParamsError(f"params.mode must be one of {sorted(allowed)}")
        _unwrap_sdk_result(self._require_switcher().SelectMode(raw))
        return {"applied": True, "mode": raw}

    def _h_ms_release(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        del params, envelope, dora_node
        _unwrap_sdk_result(self._require_switcher().ReleaseMode())
        return {"applied": True}

    # ---- LowCmd 12-DOF verbs ----

    def _h_lowcmd_disable(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        del params, dora_node
        ctrl = self._require_lowcmd()
        self._claim_motion_slot(_caller_id(envelope))
        if hasattr(ctrl, "disarm"):
            ctrl.disarm()
        else:
            ctrl.set_routine(Off())
        return {"applied": True, "routine": "off"}

    def _h_lowcmd_hold_zero(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        del dora_node
        dur = _positive_duration(params, 2.0)
        ctrl = self._require_lowcmd()
        self._claim_motion_slot(_caller_id(envelope))
        ctrl.set_routine(HoldPose(target_q=[0.0] * GO2_NUM_MOTOR, duration_s=dur))
        return {"applied": True, "routine": "hold_zero", "duration_s": dur}

    def _h_lowcmd_stand_ready(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        del dora_node
        dur = _positive_duration(params, 2.0)
        ctrl = self._require_lowcmd()
        self._claim_motion_slot(_caller_id(envelope))
        ctrl.set_routine(HoldPose(target_q=list(STAND_READY_POSE), duration_s=dur))
        return {"applied": True, "routine": "stand_ready", "duration_s": dur}

    def _h_lowcmd_set_pose(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        del dora_node
        q = params.get("q")
        if not isinstance(q, list) or len(q) != GO2_NUM_MOTOR:
            raise _InvalidParamsError(f"params.q must be a list of {GO2_NUM_MOTOR} finite floats")
        target = [_finite_float(v, f"q[{i}]") for i, v in enumerate(q)]
        dur = _positive_duration(params, 2.0)
        ctrl = self._require_lowcmd()
        self._claim_motion_slot(_caller_id(envelope))
        ctrl.set_routine(HoldPose(target_q=target, duration_s=dur))
        return {"applied": True, "routine": "set_pose", "duration_s": dur}

    # ---- capabilities & streams ----

    def _build_capabilities_advert(self) -> dict:
        return {
            "envelope_version": "1.0",
            "spec_version": "1.0.0",
            "robot_id": self._robot_id,
            "vendor": VENDOR,
            "model": MODEL,
            "sdk_version": SDK_VERSION,
            "node_version": NODE_VERSION,
            "ts": _now_iso(),
            "dof": {"legs": 12},
            "commands": [
                {"verb": v, "safety_tier": _VERB_SAFETY_TIER.get(v, "safe_motion")}
                for v in _ADVERTISED_VERBS
            ],
            "streams": [
                {
                    "name": "robot.state",
                    "schema": "vendor.unitree.go2.lowstate.v1",
                    "rate_hz": self._state_downsample_hz,
                },
                {
                    "name": "robot.safety_event",
                    "schema": "robot.safety_event.v1",
                    "rate_hz": "on-event",
                },
            ],
            "safety": {
                "heartbeat_timeout_ms": self._heartbeat_timeout_ms,
                "estop_action": "SportClient.Damp() + LowCmd Off()",
                "release_action": "SportClient.Damp() + LowCmd Off()",
            },
        }

    def _publish_safety_event(self, dora_node: Any, payload: dict) -> None:
        with self._seq_lock:
            self._safety_seq += 1
            seq = self._safety_seq
        env = _stream_envelope(
            source=self._robot_id,
            stream="robot.safety_event",
            schema="robot.safety_event.v1",
            seq=seq,
            payload=payload,
        )
        if dora_node is not None:
            dora_node.send_output("safety_event", pa.array([json.dumps(env)]))

    @staticmethod
    def _serialize_bms(raw_bms: Any) -> Optional[dict[str, Any]]:
        if raw_bms is None:
            return None
        if isinstance(raw_bms, dict):
            return raw_bms
        out: dict[str, Any] = {}
        for attr in ("version_high", "version_low", "status", "soc", "current", "cycle"):
            val = getattr(raw_bms, attr, None)
            if val is not None:
                out[attr] = int(val)
        for attr in ("bq_ntc", "mcu_ntc", "cell_vol"):
            val = getattr(raw_bms, attr, None)
            if val is not None:
                out[attr] = [int(x) for x in val]
        return out or None

    def _build_lowstate_payload(self, lowstate: Any) -> dict:
        imu = getattr(lowstate, "imu_state", None)
        if imu is None:
            imu = getattr(lowstate, "imu", None)
        imu_dict: dict[str, Any] = {}
        if imu is not None:
            imu_dict = {
                "accelerometer": list(getattr(imu, "accelerometer", []) or []),
                "gyroscope": list(getattr(imu, "gyroscope", []) or []),
                "quaternion": list(getattr(imu, "quaternion", []) or []),
                "rpy": list(getattr(imu, "rpy", []) or []),
                "temperature": int(getattr(imu, "temperature", 0)),
            }
        motors_raw = getattr(lowstate, "motor_state", None)
        if motors_raw is None:
            motors_raw = getattr(lowstate, "motors", None) or []
        motors: list[dict[str, Any]] = []
        for i in range(min(len(motors_raw), GO2_NUM_MOTOR)):
            m = motors_raw[i]
            temp = getattr(m, "temperature", 0)
            if isinstance(temp, (list, tuple)):
                temp = max(temp) if temp else 0
            motors.append({
                "q": float(getattr(m, "q", 0.0)),
                "dq": float(getattr(m, "dq", 0.0)),
                "tau_est": float(getattr(m, "tau_est", 0.0)),
                "temperature": int(temp),
                "mode": int(getattr(m, "mode", 0)),
                "lost": bool(getattr(m, "lost", False)),
            })
        return {
            "tick": int(getattr(lowstate, "tick", 0)),
            "imu": imu_dict,
            "motors": motors,
            "bms_state": self._serialize_bms(getattr(lowstate, "bms_state", None)),
        }

    def publish_state_once(self, dora_node: Any) -> None:
        if self._lowstate_sub is None:
            if not self._vendor_unreachable_published:
                self._publish_safety_event(
                    dora_node,
                    {"event": "vendor_unreachable", "details": {"reason": "lowstate_sub not configured"}},
                )
                self._vendor_unreachable_published = True
            return
        try:
            lowstate = self._lowstate_sub.latest()
        except Exception as exc:  # noqa: BLE001
            self._publish_safety_event(
                dora_node, {"event": "state_read_failed", "details": {"error": str(exc)}}
            )
            return
        if lowstate is None:
            return
        self._vendor_unreachable_published = False
        payload = self._build_lowstate_payload(lowstate)
        with self._seq_lock:
            self._state_seq += 1
            seq = self._state_seq
        env = _stream_envelope(
            source=self._robot_id,
            stream="robot.state",
            schema="vendor.unitree.go2.lowstate.v1",
            seq=seq,
            payload=payload,
        )
        dora_node.send_output("state", pa.array([json.dumps(env)]))

    def tick_watchdog_once(self, dora_node: Any) -> bool:
        if self._watchdog is None:
            return False
        with self._slot_lock:
            holder = self._slot_holder
        fired = self._watchdog.tick()
        if fired:
            self._publish_safety_event(
                dora_node,
                {
                    "event": "deadman_timeout",
                    "details": {
                        "timeout_ms": self._heartbeat_timeout_ms,
                        "controller": holder,
                    },
                },
            )
        return fired

    def start(self, dora_node: Any) -> None:
        if self._started:
            return
        if self._guard is not None:
            self._guard.check()
        advert = self._build_capabilities_advert()
        dora_node.send_output("capabilities", pa.array([json.dumps(advert)]))
        self._stop_event.clear()
        self._workers = [
            threading.Thread(target=self._state_loop, args=(dora_node,), name="unitree-go2-state", daemon=True),
            threading.Thread(target=self._watchdog_loop, args=(dora_node,), name="unitree-go2-wd", daemon=True),
        ]
        for t in self._workers:
            t.start()
        self._started = True

    def stop(self) -> None:
        if self._watchdog is not None:
            self._watchdog.set_motion_active(False)
        with self._slot_lock:
            self._slot_holder = None
        self._safe_stop_via_damp()
        self._stop_event.set()
        for t in self._workers:
            t.join(timeout=2.0)
        self._workers = []
        self._started = False

    def _state_loop(self, dora_node: Any) -> None:
        period = 1.0 / max(self._state_downsample_hz, 1.0)
        while not self._stop_event.wait(period):
            try:
                self.publish_state_once(dora_node)
            except Exception:  # noqa: BLE001
                logger.exception("state loop failed")

    def _watchdog_loop(self, dora_node: Any) -> None:
        while not self._stop_event.wait(0.1):
            try:
                self.tick_watchdog_once(dora_node)
            except Exception:  # noqa: BLE001
                logger.exception("watchdog loop failed")

    # ---- response helpers ----

    def _ok_response(self, request: dict, data: dict) -> dict:
        resp: dict[str, Any] = {
            "envelope_version": "1.0",
            "spec_version": request.get("spec_version", "1.0.0"),
            "request_id": request.get("request_id", ""),
            "ok": True,
            "code": "0",
            "msg": "",
            "ts": _now_iso(),
            "data": data,
        }
        if request.get("trace_id") is not None:
            resp["trace_id"] = request["trace_id"]
        return resp

    def _error_response(self, request: dict, code: str, msg: str, data: Optional[dict] = None) -> dict:
        resp: dict[str, Any] = {
            "envelope_version": "1.0",
            "spec_version": request.get("spec_version", "1.0.0"),
            "request_id": request.get("request_id", ""),
            "ok": False,
            "code": code,
            "msg": msg,
            "ts": _now_iso(),
            "data": data or {},
        }
        if request.get("trace_id") is not None:
            resp["trace_id"] = request["trace_id"]
        return resp

    def _send_response(self, dora_node: Any, response: dict) -> None:
        dora_node.send_output("cmd_response", pa.array([json.dumps(response)]))


def main() -> None:
    """Dora 1.0/1.1 entry point with MuJoCo sim, offline fake, or real CycloneDDS backend."""
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
    sport = vui = obs = switcher = lowstate_sub = lowcmd_controller = None
    mujoco_sim = None

    if os.environ.get("UNITREE_GO2_MUJOCO_SIM", "0") == "1":
        from unitree_go2_node._lowcmd import LowCmdController  # noqa: PLC0415
        from unitree_go2_node._offline_sdk import FakeLowCmd  # noqa: PLC0415
        from unitree_go2_node.client.mujoco_sim import MujocoGo2Sim  # noqa: PLC0415

        mujoco_sim = MujocoGo2Sim(
            scene_path=os.environ.get("GO2_MUJOCO_SCENE", ""),
            viewer=os.environ.get("GO2_MUJOCO_VIEWER", "0") == "1",
            realtime=os.environ.get("GO2_MUJOCO_REALTIME", "1") != "0",
        )
        sport = mujoco_sim.sport_client
        vui = mujoco_sim.vui_client
        obs = mujoco_sim.obstacles_client
        switcher = mujoco_sim.motion_switcher
        lowstate_sub = mujoco_sim.lowstate_sub
        lowcmd_controller = LowCmdController(
            publisher=mujoco_sim.lowcmd_publisher,
            lowstate_provider=lowstate_sub,
            low_cmd_factory=lambda: FakeLowCmd(),
            crc_fn=lambda _lc: 0,
            control_dt_s=0.005,
        )
        lowcmd_controller.start()
        logger.info("UNITREE_GO2_MUJOCO_SIM=1 — wired 12-DOF MuJoCo sim backend")
    elif os.environ.get("UNITREE_GO2_DISABLE_DDS", "0") == "1":
        from unitree_go2_node._lowcmd import LowCmdController  # noqa: PLC0415
        from unitree_go2_node._offline_sdk import (  # noqa: PLC0415
            FakeLowCmd,
            FakeLowCmdPublisher,
            FakeLowStateSub,
            FakeMotionSwitcherClient,
            FakeObstaclesAvoidClient,
            FakeSportClient,
            FakeVuiClient,
        )

        sport = FakeSportClient()
        vui = FakeVuiClient()
        obs = FakeObstaclesAvoidClient()
        switcher = FakeMotionSwitcherClient()
        lowstate_sub = FakeLowStateSub()
        lowcmd_controller = LowCmdController(
            publisher=FakeLowCmdPublisher(),
            lowstate_provider=lowstate_sub,
            low_cmd_factory=lambda: FakeLowCmd(),
            crc_fn=lambda _lc: 0,
        )
        logger.info("UNITREE_GO2_DISABLE_DDS=1 — using offline SDK fakes")
    else:
        try:
            from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import (  # noqa: PLC0415
                MotionSwitcherClient,
            )
            from unitree_sdk2py.core.channel import (  # noqa: PLC0415
                ChannelFactoryInitialize,
                ChannelPublisher,
            )
            from unitree_sdk2py.go2.obstacles_avoid.obstacles_avoid_client import (  # noqa: PLC0415
                ObstaclesAvoidClient,
            )
            from unitree_sdk2py.go2.sport.sport_client import SportClient  # noqa: PLC0415
            from unitree_sdk2py.go2.vui.vui_client import VuiClient  # noqa: PLC0415
            from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_  # noqa: PLC0415
            from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_  # noqa: PLC0415
            from unitree_sdk2py.utils.crc import CRC  # noqa: PLC0415
            from unitree_go2_node._lowcmd import LowCmdController  # noqa: PLC0415
            from unitree_go2_node._lowstate_sub import make_lowstate_subscriber  # noqa: PLC0415

            domain = int(os.environ.get("DDS_DOMAIN_ID", "0"))
            iface = os.environ.get("DDS_NETWORK_INTERFACE", "")
            if iface:
                ChannelFactoryInitialize(domain, iface)
            else:
                ChannelFactoryInitialize(domain)

            sport = SportClient()
            sport.SetTimeout(10.0)
            sport.Init()

            vui = VuiClient()
            vui.SetTimeout(3.0)
            vui.Init()

            obs = ObstaclesAvoidClient()
            obs.SetTimeout(3.0)
            obs.Init()

            switcher = MotionSwitcherClient()
            switcher.SetTimeout(5.0)
            switcher.Init()

            lowstate_sub = make_lowstate_subscriber()
            lowcmd_pub = ChannelPublisher("rt/lowcmd", LowCmd_)
            lowcmd_pub.Init()
            crc = CRC()
            lowcmd_controller = LowCmdController(
                publisher=lowcmd_pub,
                lowstate_provider=lowstate_sub,
                low_cmd_factory=unitree_go_msg_dds__LowCmd_,
                crc_fn=crc.Crc,
            )
            lowcmd_controller.start()
            logger.info("Go2 DDS wired (domain=%d iface=%r)", domain, iface or "(auto)")
        except ImportError as exc:
            logger.warning(
                "unitree_sdk2_python unavailable (%s); set UNITREE_GO2_MUJOCO_SIM=1 or UNITREE_GO2_DISABLE_DDS=1",
                exc,
            )

    node_impl = UnitreeGo2Node(
        sport_client=sport,
        vui_client=vui,
        obstacles_client=obs,
        motion_switcher=switcher,
        lowstate_sub=lowstate_sub,
        lowcmd_controller=lowcmd_controller,
    )
    from dora import Node  # noqa: PLC0415

    dora_node = Node()
    try:
        node_impl.start(dora_node)
        for event in dora_node:
            node_impl.on_event(event, dora_node)
    finally:
        node_impl.stop()
        if lowcmd_controller is not None:
            try:
                lowcmd_controller.stop()
            except Exception:  # noqa: BLE001
                pass
        if mujoco_sim is not None:
            mujoco_sim.close()
