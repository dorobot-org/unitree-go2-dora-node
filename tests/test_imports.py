"""Mode-C import safety, types, watchdog, controller guard, and offline fakes tests."""

from __future__ import annotations

import importlib
import sys
from dataclasses import asdict

import pytest


def test_client_imports_without_dora_or_sdk_or_mujoco():
    for mod in [
        m
        for m in list(sys.modules)
        if m.startswith("unitree_go2_node.client") or m in ("dora", "unitree_sdk2py", "mujoco")
    ]:
        del sys.modules[mod]
    importlib.import_module("unitree_go2_node.client")
    assert "dora" not in sys.modules
    assert "unitree_sdk2py" not in sys.modules
    assert "mujoco" not in sys.modules


def test_lowstate_dataclass_serializable():
    from unitree_go2_node.client import Go2LowState, Go2MotorState

    state = Go2LowState(motors=[Go2MotorState() for _ in range(12)])
    data = asdict(state)
    assert len(data["motors"]) == 12
    assert "imu" in data and "bms_state" in data


def test_speed_level_and_motion_mode_enums():
    from unitree_go2_node.client import Go2MotionMode, Go2SpeedLevel

    assert Go2SpeedLevel.SLOW.value == -1
    assert Go2SpeedLevel.NORMAL.value == 0
    assert Go2SpeedLevel.FAST.value == 1
    assert Go2MotionMode.NORMAL.value == "normal"
    assert Go2MotionMode.AI.value == "ai"


def test_controller_guard_checks_switcher():
    from unitree_go2_node._offline_sdk import FakeMotionSwitcherClient
    from unitree_go2_node.controller_guard import ControllerGuard, ControllerGuardError

    ControllerGuard().check()
    ControllerGuard(motion_switcher=FakeMotionSwitcherClient(current_mode="")).check()
    ControllerGuard(
        motion_switcher=FakeMotionSwitcherClient(current_mode="normal"),
        allowed_modes=("", "normal"),
    ).check()
    with pytest.raises(ControllerGuardError):
        ControllerGuard(motion_switcher=FakeMotionSwitcherClient(current_mode="normal")).check()


def test_watchdog_fires_once_after_timeout():
    from unitree_go2_node._watchdog import HeartbeatWatchdog

    now = [10.0]
    fired: list[int] = []
    wd = HeartbeatWatchdog(timeout_s=0.5, clock=lambda: now[0], on_timeout=lambda: fired.append(1))
    assert wd.tick() is False  # unarmed
    wd.beat()
    wd.set_motion_active(True)
    now[0] = 10.3
    assert wd.tick() is False
    now[0] = 10.6
    assert wd.tick() is True
    assert fired == [1]
    assert wd.tick() is False  # fires once until re-beat
