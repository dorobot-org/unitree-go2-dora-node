"""Mode-C standalone usage: import Go2 types without Dora, unitree_sdk2py, or MuJoCo."""

from __future__ import annotations

from unitree_go2_node.client import (
    GO2_NUM_MOTOR,
    Go2Imu,
    Go2JointIndex,
    Go2LowState,
    Go2MotionMode,
    Go2MotorState,
    Go2SpeedLevel,
    STAND_READY_POSE,
)


def main() -> None:
    sample = Go2LowState(
        tick=1,
        imu=Go2Imu(),
        motors=[Go2MotorState(q=q) for q in STAND_READY_POSE],
    )
    print(
        f"Go2 Mode-C types ready: {GO2_NUM_MOTOR} motors, "
        f"FR_THIGH idx={Go2JointIndex.FR_THIGH} q={sample.motors[Go2JointIndex.FR_THIGH].q}, "
        f"speed_levels={[lvl.name for lvl in Go2SpeedLevel]}, "
        f"modes={[m.value for m in Go2MotionMode]}"
    )


if __name__ == "__main__":
    main()
