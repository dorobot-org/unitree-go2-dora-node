"""Physics tests for MujocoGo2Sim against official unitree_mujoco go2/scene.xml.

Tests requiring the external scene file skip cleanly when GO2_MUJOCO_SCENE
is unset so offline CI passes with zero third-party XML/STL assets.
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

import pytest

from unitree_go2_node._lowcmd import GO2_NUM_MOTOR, Go2JointIndex, HoldPose, LowCmdController, STAND_READY_POSE
from unitree_go2_node._offline_sdk import FakeLowCmd


def _scene_path_or_skip() -> Path:
    pytest.importorskip("mujoco")
    raw = os.environ.get("GO2_MUJOCO_SCENE", "").strip()
    if not raw:
        pytest.skip("GO2_MUJOCO_SCENE not set — skipping live MuJoCo Go2 physics test")
    p = Path(raw)
    if not p.is_file():
        pytest.skip(f"GO2_MUJOCO_SCENE does not exist: {p}")
    return p


def test_missing_scene_path_fails_fast(tmp_path: Path) -> None:
    from unitree_go2_node.client.mujoco_sim import MujocoGo2Sim

    with pytest.raises(ValueError):
        MujocoGo2Sim("")

    with pytest.raises(FileNotFoundError):
        MujocoGo2Sim(tmp_path / "does_not_exist.xml")


def test_loads_official_go2_12dof_and_maps_actuator_order_fr_fl_rr_rl() -> None:
    """Review Focus #1: XML joint order is FL/FR/RL/RR while actuators & SDK2 are FR/FL/RR/RL."""
    scene = _scene_path_or_skip()
    import mujoco
    from unitree_go2_node.client.mujoco_sim import MujocoGo2Sim
    sim = MujocoGo2Sim(scene, viewer=False, realtime=False)
    try:
        assert sim.model.nu == GO2_NUM_MOTOR == 12
        # Verify exact actuator -> joint mapping matches SDK2 FR(0..2), FL(3..5), RR(6..8), RL(9..11)
        expected_jnames = [
            "FR_hip_joint",
            "FR_thigh_joint",
            "FR_calf_joint",
            "FL_hip_joint",
            "FL_thigh_joint",
            "FL_calf_joint",
            "RR_hip_joint",
            "RR_thigh_joint",
            "RR_calf_joint",
            "RL_hip_joint",
            "RL_thigh_joint",
            "RL_calf_joint",
        ]
        for aid, expected in enumerate(expected_jnames):
            jid = int(sim.model.actuator_trnid[aid][0])
            actual = mujoco.mj_id2name(sim.model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            assert actual == expected, f"actuator {aid} mapped to {actual!r}, expected {expected!r}"
            # Verify sim._actuators stored the matching qpos_adr for that joint, NOT 7 + aid
            stored_aid, qadr, dadr, *_ = sim._actuators[aid]
            assert stored_aid == aid
            assert qadr == int(sim.model.jnt_qposadr[jid])
            assert dadr == int(sim.model.jnt_dofadr[jid])

        time.sleep(0.05)
        st = sim.lowstate_sub.latest()
        assert st is not None
        assert len(st.motor_state) == 12
        for m in st.motor_state:
            assert math.isfinite(m.q)
            assert math.isfinite(m.dq)
            assert math.isfinite(m.tau_est)
        assert st.bms_state["sim_step_count"] > 0
    finally:
        sim.close()


def test_damp_blocks_walk_and_balance_stand_move_advances_base_with_trot_gait() -> None:
    """Review Focus #3: Damp freezes motion & zeroes velocity; BalanceStand + Move advances base."""
    from unitree_go2_node.client.mujoco_sim import MujocoGo2Sim

    scene = _scene_path_or_skip()
    sim = MujocoGo2Sim(scene, viewer=False, realtime=False)
    try:
        # Damp must block walk
        sim.sport_client.Damp()
        sim.sport_client.Move(0.5, 0.0, 0.3)
        time.sleep(0.12)
        snap_damp = sim.snapshot()
        assert snap_damp["posture"] == "damp"
        assert snap_damp["cmd_vel"] == {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}
        assert abs(snap_damp["base_pose"]["x"]) < 1e-4

        # BalanceStand + Move advances base pose and exercises diagonal-pair trot gait
        sim.sport_client.BalanceStand()
        sim.sport_client.Move(0.5, 0.0, 0.25)
        q_fr_samples = []
        for _ in range(8):
            time.sleep(0.03)
            st = sim.lowstate_sub.latest()
            assert st is not None
            q_fr_samples.append(st.motor_state[Go2JointIndex.FR_THIGH].q)

        snap_walk = sim.snapshot()
        assert snap_walk["base_pose"]["x"] > 0.05
        assert abs(snap_walk["base_pose"]["yaw"]) > 0.02
        assert max(q_fr_samples) - min(q_fr_samples) > 0.02

        # Damp during active walk immediately halts cmd_vel and prevents further displacement
        sim.sport_client.Damp()
        snap_after_damp = sim.snapshot()
        assert snap_after_damp["cmd_vel"] == {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}
        x_at_damp = snap_after_damp["base_pose"]["x"]
        time.sleep(0.08)
        assert abs(sim.snapshot()["base_pose"]["x"] - x_at_damp) < 1e-4
    finally:
        sim.close()


def test_hello_and_stand_down_drive_real_mujoco_leg_joints() -> None:
    from unitree_go2_node.client.mujoco_sim import MujocoGo2Sim

    scene = _scene_path_or_skip()
    sim = MujocoGo2Sim(scene, viewer=False, realtime=False)
    try:
        sim.sport_client.BalanceStand()
        time.sleep(0.08)
        st_stand = sim.lowstate_sub.latest()
        assert st_stand is not None
        z_stand = st_stand.bms_state["sim_base_pose"]["z"]
        fr_thigh_stand = st_stand.motor_state[Go2JointIndex.FR_THIGH].q

        # Hello lifts the front-right paw (FR_thigh decreases below standing ~0.9 rad)
        sim.sport_client.Hello()
        time.sleep(0.15)
        st_hello = sim.lowstate_sub.latest()
        assert st_hello is not None
        assert st_hello.motor_state[Go2JointIndex.FR_THIGH].q < fr_thigh_stand - 0.15

        # StandDown lowers torso height z noticeably
        sim.sport_client.StandDown()
        time.sleep(0.12)
        st_down = sim.lowstate_sub.latest()
        assert st_down is not None
        assert st_down.bms_state["sim_base_pose"]["z"] < z_stand - 0.08
    finally:
        sim.close()


def test_lowcmd_set_pose_drives_real_mujoco_joints_through_controller() -> None:
    from unitree_go2_node.client.mujoco_sim import MujocoGo2Sim

    scene = _scene_path_or_skip()
    sim = MujocoGo2Sim(scene, viewer=False, realtime=False)
    try:
        ctrl = LowCmdController(
            publisher=sim.lowcmd_publisher,
            lowstate_provider=sim.lowstate_sub,
            low_cmd_factory=FakeLowCmd,
            crc_fn=lambda cmd: 0,
        )
        target = list(STAND_READY_POSE)
        target[Go2JointIndex.FR_THIGH] = 0.45
        target[Go2JointIndex.FL_THIGH] = 0.45
        ctrl.set_routine(HoldPose(target_q=target, duration_s=0.05))
        for _ in range(15):
            ctrl.tick_once()
            time.sleep(0.015)

        st = sim.lowstate_sub.latest()
        assert st is not None
        assert sim.snapshot()["lowcmd_active"] is True
        assert abs(st.motor_state[Go2JointIndex.FR_THIGH].q - 0.45) < 0.12
        assert abs(st.motor_state[Go2JointIndex.FL_THIGH].q - 0.45) < 0.12
    finally:
        sim.close()


def test_non_finite_move_and_euler_ignored_without_crashing_sim() -> None:
    """Review Focus #2: NaN/Inf inputs never crash physics loop or corrupt joint state."""
    from unitree_go2_node.client.mujoco_sim import MujocoGo2Sim

    scene = _scene_path_or_skip()
    sim = MujocoGo2Sim(scene, viewer=False, realtime=False)
    try:
        sim.sport_client.BalanceStand()
        sim.sport_client.Move(float("nan"), 0.0, float("inf"))
        sim.sport_client.Euler(float("nan"), float("-inf"), 0.0)
        time.sleep(0.08)
        snap = sim.snapshot()
        assert snap["cmd_vel"] == {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}
        assert snap["step_count"] > 0
        st = sim.lowstate_sub.latest()
        assert st is not None
        for m in st.motor_state:
            assert math.isfinite(m.q)
            assert math.isfinite(m.dq)
    finally:
        sim.close()


def test_concurrent_lowcmd_disarm_and_malformed_inputs_safe() -> None:
    """Critical #3 & Important #6: concurrent LowCmdController disarm + malformed LowCmd/VUI inputs."""
    from types import SimpleNamespace
    from unitree_go2_node._lowcmd import Off
    from unitree_go2_node.client.mujoco_sim import MujocoGo2Sim

    scene = _scene_path_or_skip()
    sim = MujocoGo2Sim(scene, viewer=False, realtime=False)
    ctrl = LowCmdController(
        publisher=sim.lowcmd_publisher,
        lowstate_provider=sim.lowstate_sub,
        low_cmd_factory=FakeLowCmd,
        crc_fn=lambda cmd: 0,
        control_dt_s=0.002,
    )
    try:
        ctrl.start()
        for _ in range(10):
            ctrl.set_routine(HoldPose(target_q=list(STAND_READY_POSE), duration_s=0.1))
            time.sleep(0.01)
            ctrl.disarm()
            sim.sport_client.Damp()
            time.sleep(0.015)
            snap = sim.snapshot()
            assert snap["posture"] == "damp"
            assert snap["lowcmd_active"] is False

        # Malformed LowCmd mode and bool/NaN setters must not crash sim
        bad_cmd = SimpleNamespace(
            motor_cmd=[SimpleNamespace(mode=None, q=0.0, dq=0.0, kp=0.0, kd=0.0, tau=0.0)] * 12
        )
        sim.lowcmd_publisher.Write(bad_cmd)
        bad_bool_cmd = SimpleNamespace(
            motor_cmd=[SimpleNamespace(mode=True, q=0.0, dq=0.0, kp=0.0, kd=0.0, tau=0.0)] * 12
        )
        sim.lowcmd_publisher.Write(bad_bool_cmd)
        assert sim.snapshot()["lowcmd_active"] is False

        with pytest.raises(ValueError):
            sim.sport_client.SpeedLevel(True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            sim.vui_client.SetVolume(float("nan"))  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            sim.vui_client.SetBrightness(False)  # type: ignore[arg-type]
    finally:
        ctrl.stop()
        sim.close()
