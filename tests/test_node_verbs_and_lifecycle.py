"""Comprehensive unit tests for UnitreeGo2Node verbs, safety tiers, dedup, watchdog, and lifecycle."""

from __future__ import annotations

import json
import uuid
from collections import defaultdict

import pyarrow as pa
import pytest

from tests.fakes import (
    FakeLowCmd,
    FakeLowCmdPublisher,
    FakeLowState,
    FakeLowStateSub,
    FakeMotionSwitcherClient,
    FakeObstaclesAvoidClient,
    FakeSportClient,
    FakeVuiClient,
)
from unitree_go2_node._lowcmd import HoldPose, LowCmdController, Off, STAND_READY_POSE
from unitree_go2_node.node import UnitreeGo2Node


class _RecordingDora:
    def __init__(self) -> None:
        self.outputs: dict[str, list[dict]] = defaultdict(list)

    def send_output(self, name: str, pa_array, metadata=None) -> None:
        del metadata
        for raw in pa_array.to_pylist():
            self.outputs[name].append(json.loads(raw))


def _req(
    verb: str,
    params: dict | None = None,
    *,
    target: str = "unitree-go2-001",
    request_id: str | None = None,
    spec_version: str = "1.0.0",
    cmd_token: str | None = "caller-a",
) -> dict:
    return {
        "type": "INPUT",
        "id": "cmd_request",
        "value": pa.array([
            json.dumps({
                "envelope_version": "1.0",
                "spec_version": spec_version,
                "verb": verb,
                "target": target,
                "request_id": request_id if request_id is not None else f"req-{uuid.uuid4()}",
                "ts": "2026-12-10T00:00:00.000Z",
                "auth": {"cmd_token": cmd_token} if cmd_token else {},
                "params": params or {},
            })
        ]),
    }


def _last(dora: _RecordingDora) -> dict:
    assert dora.outputs["cmd_response"]
    return dora.outputs["cmd_response"][-1]


@pytest.fixture
def harness(monkeypatch):
    monkeypatch.setenv("ROBOT_ID", "unitree-go2-001")
    monkeypatch.setenv("HEARTBEAT_TIMEOUT_MS", "500")
    sport = FakeSportClient()
    vui = FakeVuiClient()
    obs = FakeObstaclesAvoidClient()
    ms = FakeMotionSwitcherClient()
    ls = FakeLowStateSub()
    ls.inject(FakeLowState(tick=1))
    pub = FakeLowCmdPublisher()
    lowcmd = LowCmdController(
        publisher=pub,
        lowstate_provider=ls,
        low_cmd_factory=lambda: FakeLowCmd(),
        crc_fn=lambda _lc: 0,
    )
    node = UnitreeGo2Node(
        sport_client=sport,
        vui_client=vui,
        obstacles_client=obs,
        motion_switcher=ms,
        lowstate_sub=ls,
        lowcmd_controller=lowcmd,
    )
    dora = _RecordingDora()
    return node, dora, sport, vui, obs, ms, ls, lowcmd


def test_capabilities_advert_parity_and_safety_tiers(harness):
    node, dora, *_ = harness
    node.on_event(_req("robot.get_capabilities"), dora)
    r = _last(dora)
    assert r["ok"] is True
    data = r["data"]
    assert data["vendor"] == "unitree" and data["model"] == "go2"
    cmds = data["commands"]
    assert len(cmds) == 32
    verbs = {c["verb"] for c in cmds}
    assert verbs == set(node._handlers.keys())
    tiers = {c["verb"]: c["safety_tier"] for c in cmds}
    assert tiers["robot.get_capabilities"] == "observe"
    assert tiers["robot.heartbeat"] == "observe"
    assert tiers["robot.estop"] == "emergency_override"
    assert tiers["robot.release_control"] == "emergency_override"
    assert tiers["vendor.unitree.go2.sport.move"] == "safe_motion"
    assert tiers["vendor.unitree.go2.sport.trot_run"] == "full_actuation"
    assert tiers["vendor.unitree.go2.vui.set_volume"] == "observe"
    assert tiers["vendor.unitree.go2.obstacles_avoid.get"] == "observe"
    assert tiers["vendor.unitree.go2.obstacles_avoid.set"] == "safe_motion"
    assert tiers["vendor.unitree.go2.lowcmd.stand_ready"] == "full_actuation"
    assert tiers["vendor.unitree.go2.lowcmd.set_pose"] == "full_actuation"


def test_envelope_dedup_foreign_drop_and_major_mismatch(harness):
    node, dora, sport, *_ = harness
    node.on_event(_req("vendor.unitree.go2.sport.hello", request_id="dup-1"), dora)
    r1 = _last(dora)
    node.on_event(_req("vendor.unitree.go2.sport.hello", request_id="dup-1"), dora)
    r2 = _last(dora)
    assert r1 == r2
    assert len([c for c in sport.calls if c[0] == "Hello"]) == 1

    before = len(dora.outputs["cmd_response"])
    node.on_event(_req("robot.heartbeat", target="other-robot"), dora)
    assert len(dora.outputs["cmd_response"]) == before

    node.on_event(_req("robot.heartbeat", spec_version="2.0.0"), dora)
    assert _last(dora)["ok"] is False
    assert _last(dora)["code"] == "SPEC_MAJOR_MISMATCH"


def test_sport_verbs_validation_and_slot_contention(harness):
    node, dora, sport, *_ = harness
    # Non-finite rejected before slot claim
    node.on_event(_req("vendor.unitree.go2.sport.move", {"vx": float("nan"), "vy": 0.0, "vyaw": 0.0}), dora)
    assert _last(dora)["ok"] is False and _last(dora)["code"] == "INVALID_PARAMS"

    node.on_event(_req("vendor.unitree.go2.sport.euler", {"roll": 0.0, "pitch": float("inf"), "yaw": 0.0}), dora)
    assert _last(dora)["ok"] is False and _last(dora)["code"] == "INVALID_PARAMS"

    # Valid move claims slot for caller-a
    node.on_event(_req("vendor.unitree.go2.sport.move", {"vx": 0.3, "vy": 0.0, "vyaw": 0.1}, cmd_token="caller-a"), dora)
    assert _last(dora)["ok"] is True

    # Different caller blocked with CONTROLLER_BUSY
    node.on_event(_req("vendor.unitree.go2.sport.hello", cmd_token="caller-b"), dora)
    assert _last(dora)["ok"] is False and _last(dora)["code"] == "CONTROLLER_BUSY"

    # Speed level validation (-1, 0, 1)
    node.on_event(_req("vendor.unitree.go2.sport.speed_level", {"level": 5}, cmd_token="caller-a"), dora)
    assert _last(dora)["code"] == "INVALID_PARAMS"
    node.on_event(_req("vendor.unitree.go2.sport.speed_level", {"level": 1}, cmd_token="caller-a"), dora)
    assert _last(dora)["ok"] is True and sport.speed_level == 1


def test_vui_obstacles_and_motion_switcher_verbs(harness):
    node, dora, _sport, vui, obs, ms, *_ = harness
    node.on_event(_req("vendor.unitree.go2.vui.set_volume", {"level": 7}), dora)
    assert _last(dora)["ok"] is True and vui.volume == 7
    node.on_event(_req("vendor.unitree.go2.vui.get_volume"), dora)
    assert _last(dora)["data"]["level"] == 7

    node.on_event(_req("vendor.unitree.go2.vui.set_brightness", {"level": 8}), dora)
    assert _last(dora)["ok"] is True and vui.brightness == 8
    node.on_event(_req("vendor.unitree.go2.vui.get_brightness"), dora)
    assert _last(dora)["data"]["level"] == 8

    node.on_event(_req("vendor.unitree.go2.obstacles_avoid.set", {"enabled": True}), dora)
    assert _last(dora)["ok"] is True and obs.enabled is True
    node.on_event(_req("vendor.unitree.go2.obstacles_avoid.get"), dora)
    assert _last(dora)["data"]["enabled"] is True

    node.on_event(_req("vendor.unitree.go2.motion_switcher.select", {"mode": "ai"}), dora)
    assert _last(dora)["ok"] is True and ms.current_mode == "ai"
    node.on_event(_req("vendor.unitree.go2.motion_switcher.check"), dora)
    assert _last(dora)["data"]["mode"] == "ai"
    node.on_event(_req("vendor.unitree.go2.motion_switcher.release"), dora)
    assert _last(dora)["ok"] is True and ms.current_mode == ""


def test_estop_disarms_lowcmd_damps_sport_and_emits_safety_event(harness):
    node, dora, sport, _vui, _obs, _ms, _ls, lowcmd = harness
    # Activate lowcmd pose (12 joints)
    node.on_event(
        _req("vendor.unitree.go2.lowcmd.set_pose", {"q": list(STAND_READY_POSE), "duration_s": 0.5}),
        dora,
    )
    assert _last(dora)["ok"] is True
    assert isinstance(lowcmd.routine, HoldPose)

    # Reject non-finite or wrong-length set_pose
    node.on_event(_req("vendor.unitree.go2.lowcmd.set_pose", {"q": [0.0] * 11}), dora)
    assert _last(dora)["code"] == "INVALID_PARAMS"
    node.on_event(_req("vendor.unitree.go2.lowcmd.set_pose", {"q": [float("nan")] + [0.0] * 11}), dora)
    assert _last(dora)["code"] == "INVALID_PARAMS"

    # E-stop MUST disarm lowcmd to Off(), call SportClient.Damp(), clear slot, and emit safety_event
    node.on_event(_req("robot.estop", {"reason": "test_estop"}), dora)
    assert _last(dora)["ok"] is True
    assert isinstance(lowcmd.routine, Off)
    assert sport.damped is True
    assert dora.outputs["safety_event"][-1]["payload"]["event"] == "estop_triggered"


def test_lifecycle_state_publish_and_deadman_watchdog(harness):
    node, dora, sport, *_ = harness
    node.start(dora)
    try:
        assert len(dora.outputs["capabilities"]) == 1
        node.publish_state_once(dora)
        st = dora.outputs["state"][-1]
        assert st["stream"] == "robot.state"
        assert len(st["payload"]["motors"]) == 12

        # Arm watchdog via motion and force lapse
        node.on_event(_req("vendor.unitree.go2.sport.move", {"vx": 0.2, "vy": 0.0, "vyaw": 0.0}, cmd_token="pilot-1"), dora)
        node._watchdog._last_beat -= 10.0
        assert node.tick_watchdog_once(dora) is True
        assert sport.damped is True
        ev = dora.outputs["safety_event"][-1]["payload"]
        assert ev["event"] == "deadman_timeout"
        assert ev["details"]["controller"] == "pilot-1"
    finally:
        node.stop()


def test_review_fixes_sport_damp_tier_bms_serialization_and_safety_guards(harness):
    """Regression tests for whole-branch review Critical #1-#3 and Important #1-#5."""
    from dataclasses import dataclass, field
    from unitree_go2_node.controller_guard import ControllerGuard, ControllerGuardError

    node, dora, sport, _vui, _obs, ms, ls, lowcmd = harness

    # Critical #1: sport.damp MUST be safe_motion so ARP VendorSpecRpc.invoke() allows it
    node.on_event(_req("robot.get_capabilities"), dora)
    tiers = {c["verb"]: c["safety_tier"] for c in _last(dora)["data"]["commands"]}
    assert tiers["vendor.unitree.go2.sport.damp"] == "safe_motion"

    # Critical #2: CycloneDDS-like BmsState_ dataclass in LowState.bms_state must JSON-serialize
    @dataclass
    class _FakeIdlBmsState:
        version_high: int = 1
        version_low: int = 2
        status: int = 0
        soc: int = 88
        current: int = -1200
        cycle: int = 12
        bq_ntc: list[int] = field(default_factory=lambda: [30, 31])
        mcu_ntc: list[int] = field(default_factory=lambda: [29, 30])
        cell_vol: list[int] = field(default_factory=lambda: [3900] * 8)

    st_obj = FakeLowState()
    st_obj.bms_state = _FakeIdlBmsState()
    ls.inject(st_obj)
    node.publish_state_once(dora)
    pub_bms = dora.outputs["state"][-1]["payload"]["bms_state"]
    assert isinstance(pub_bms, dict)
    assert pub_bms["soc"] == 88
    assert pub_bms["cell_vol"] == [3900] * 8

    # Critical #3: sport.* after lowcmd.* MUST disarm LowCmdController to Off
    node.on_event(_req("vendor.unitree.go2.lowcmd.stand_ready", cmd_token="caller-a"), dora)
    assert _last(dora)["ok"] is True
    assert isinstance(lowcmd.routine, HoldPose)
    node.on_event(_req("vendor.unitree.go2.sport.balance_stand", cmd_token="caller-a"), dora)
    assert _last(dora)["ok"] is True
    assert isinstance(lowcmd.routine, Off)

    # Important #4: lowcmd.disable must enforce motion slot exclusivity
    node.on_event(_req("vendor.unitree.go2.lowcmd.disable", cmd_token="caller-b"), dora)
    assert _last(dora)["ok"] is False
    assert _last(dora)["code"] == "CONTROLLER_BUSY"

    # Important #2: stop() must apply safe-stop (Damp + Off + clear slot)
    sport.damped = False
    node.on_event(_req("vendor.unitree.go2.lowcmd.stand_ready", cmd_token="caller-a"), dora)
    node.stop()
    assert sport.damped is True
    assert isinstance(lowcmd.routine, Off)
    assert node._slot_holder is None

    # Important #3: MotionSwitcherClient.CheckMode() returning (3104, None) must error
    ms.CheckMode = lambda: (3104, None)
    node.on_event(_req("vendor.unitree.go2.motion_switcher.check"), dora)
    assert _last(dora)["ok"] is False
    assert _last(dora)["code"] == "VENDOR_ERROR"
    with pytest.raises(ControllerGuardError):
        ControllerGuard(ms).check()

    # Important #5: malformed non-dict JSON, non-dict params, and unhashable request_id never crash
    for raw in ("null", "[]", "123"):
        node.on_event({"type": "INPUT", "id": "cmd_request", "value": pa.array([raw])}, dora)

    bad_params = {
        "envelope_version": "1.0",
        "spec_version": "1.0.0",
        "verb": "vendor.unitree.go2.sport.move",
        "target": "unitree-go2-001",
        "request_id": ["unhashable"],
        "ts": "2026-01-01T00:00:00.000Z",
        "auth": {},
        "params": ["not-a-dict"],
    }
    node.on_event({"type": "INPUT", "id": "cmd_request", "value": pa.array([json.dumps(bad_params)])}, dora)
    assert _last(dora)["ok"] is False
    assert _last(dora)["code"] == "INVALID_PARAMS"
