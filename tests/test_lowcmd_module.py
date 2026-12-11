"""Unit tests for 12-DOF Go2 LowCmdController, Off, and HoldPose."""

from __future__ import annotations

import pytest

from unitree_go2_node._lowcmd import (
    DEFAULT_KD,
    DEFAULT_KP,
    GO2_NUM_MOTOR,
    Go2JointIndex,
    HoldPose,
    LowCmdController,
    Off,
    STAND_DOWN_POSE,
    STAND_READY_POSE,
)
from unitree_go2_node._offline_sdk import FakeLowCmd, FakeLowCmdPublisher, FakeLowState, FakeLowStateSub


def test_go2_constants_and_joint_indices():
    assert GO2_NUM_MOTOR == 12
    assert len(DEFAULT_KP) == 12
    assert len(DEFAULT_KD) == 12
    assert len(STAND_READY_POSE) == 12
    assert len(STAND_DOWN_POSE) == 12
    assert Go2JointIndex.FR_HIP == 0
    assert Go2JointIndex.FL_HIP == 3
    assert Go2JointIndex.RR_HIP == 6
    assert Go2JointIndex.RL_HIP == 9
    assert Go2JointIndex.RL_CALF == 11


def test_off_disables_all_12_motors_and_sets_go2_header():
    cmd = FakeLowCmd()
    Off().fill(cmd, None, 0.0)
    assert cmd.head == [0xFE, 0xEF]
    assert cmd.level_flag == 0xFF
    assert all(cmd.motor_cmd[i].mode == 0x00 and cmd.motor_cmd[i].kp == 0.0 for i in range(12))


def test_hold_pose_interpolates_and_clamps():
    state = FakeLowState()
    for i in range(12):
        state.motor_state[i].q = 0.0
    routine = HoldPose(target_q=STAND_READY_POSE, duration_s=1.0)
    cmd_mid = FakeLowCmd()
    routine.fill(cmd_mid, state, 0.5)
    assert cmd_mid.head == [0xFE, 0xEF]
    assert cmd_mid.motor_cmd[Go2JointIndex.FR_THIGH].mode == 0x01
    assert cmd_mid.motor_cmd[Go2JointIndex.FR_THIGH].q == pytest.approx(0.45)

    cmd_end = FakeLowCmd()
    routine.fill(cmd_end, state, 2.0)
    assert cmd_end.motor_cmd[Go2JointIndex.FR_THIGH].q == pytest.approx(0.9)
    assert cmd_end.motor_cmd[Go2JointIndex.FR_CALF].q == pytest.approx(-1.8)


def test_hold_pose_falls_back_to_off_without_lowstate():
    cmd = FakeLowCmd()
    HoldPose(target_q=STAND_READY_POSE, duration_s=1.0).fill(cmd, None, 0.1)
    assert all(cmd.motor_cmd[i].mode == 0x00 for i in range(12))


def test_controller_tick_once_publishes_and_signs_crc():
    pub = FakeLowCmdPublisher()
    sub = FakeLowStateSub()
    sub.inject(FakeLowState())
    ctrl = LowCmdController(
        publisher=pub,
        lowstate_provider=sub,
        low_cmd_factory=lambda: FakeLowCmd(),
        crc_fn=lambda _lc: 0x1234,
    )
    ctrl.set_routine(HoldPose(target_q=STAND_READY_POSE, duration_s=0.5))
    ctrl.tick_once()
    assert len(pub.writes) == 1
    assert pub.writes[0].crc == 0x1234
    assert pub.writes[0].motor_cmd[0].mode == 0x01
