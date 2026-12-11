"""Standalone Dora driver node sending a brief Go2 command sequence."""

from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime, timezone

import pyarrow as pa
from dora import Node


def _env(target: str, verb: str, params: dict | None = None) -> str:
    return json.dumps(
        {
            "envelope_version": "1.0",
            "spec_version": "1.0.0",
            "verb": verb,
            "target": target,
            "request_id": str(uuid.uuid4()),
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "auth": {"cmd_token": "standalone-driver"},
            "params": params or {},
        }
    )


def main() -> None:
    target = os.environ.get("ROBOT_ID", "unitree-go2-001")
    node = Node()
    time.sleep(0.5)
    for verb, params in (
        ("robot.get_capabilities", {}),
        ("vendor.unitree.go2.sport.balance_stand", {}),
        ("vendor.unitree.go2.sport.move", {"vx": 0.25, "vy": 0.0, "vyaw": 0.1}),
        ("vendor.unitree.go2.sport.hello", {}),
        ("robot.estop", {"reason": "demo_complete"}),
    ):
        node.send_output("cmd_request", pa.array([_env(target, verb, params)]))
        time.sleep(0.4)


if __name__ == "__main__":
    main()
