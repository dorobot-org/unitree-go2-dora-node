"""Conformance-suite adapter for UnitreeGo2Node.

Bridges the real ``UnitreeGo2Node`` to ``arp_sdk.conformance.transport.Transport``
for in-process, ``dora://``, and ``zenoh://`` conformance runs.

Usage:
    python -m arp_sdk.conformance.runner --node inproc \\
        --plugin unitree_go2_node.conformance_adapter \\
        --target unitree-go2-001
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pyarrow as pa

from unitree_go2_node._offline_sdk import (
    FakeLowCmd,
    FakeLowCmdPublisher,
    FakeLowStateSub,
    FakeMotionSwitcherClient,
    FakeObstaclesAvoidClient,
    FakeSportClient,
    FakeVuiClient,
)
from unitree_go2_node._lowcmd import LowCmdController
from unitree_go2_node.node import UnitreeGo2Node


def _now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


class _RecordingDoraNode:
    """In-memory dora.Node stand-in for in-process conformance runs."""

    def __init__(self) -> None:
        self.outputs: dict[str, list[dict[str, Any]]] = {}
        self.raw: list[tuple[str, list[Any]]] = []

    def send_output(self, port: str, payload: Any, metadata: Any = None) -> None:
        del metadata
        if hasattr(payload, "to_pylist"):
            decoded = payload.to_pylist()
        else:
            decoded = list(payload)
        self.raw.append((port, decoded))
        parsed: list[dict[str, Any]] = []
        for item in decoded:
            if isinstance(item, str):
                try:
                    parsed.append(json.loads(item))
                except json.JSONDecodeError:
                    parsed.append({"__raw__": item})
            elif isinstance(item, dict):
                parsed.append(item)
            else:
                parsed.append({"__raw__": item})
        self.outputs.setdefault(port, []).extend(parsed)


_STREAM_TO_PORT = {
    "robot.capabilities": "capabilities",
    "robot.safety_event": "safety_event",
    "robot.state": "state",
}


class _NodeTransport:
    """Transport driving a real UnitreeGo2Node + in-memory Go2 SDK fakes."""

    def __init__(self, target: str) -> None:
        self._target = target

        os.environ["ROBOT_ID"] = target
        os.environ.setdefault("HEARTBEAT_TIMEOUT_MS", "500")
        os.environ.setdefault("DDS_DOMAIN_ID", "0")
        os.environ.setdefault("STATE_DOWNSAMPLE_HZ", "50")

        self._fake_sport = FakeSportClient()
        self._fake_vui = FakeVuiClient()
        self._fake_obstacles = FakeObstaclesAvoidClient()
        self._fake_switcher = FakeMotionSwitcherClient()
        self._fake_lowstate = FakeLowStateSub()
        self._fake_lowcmd_pub = FakeLowCmdPublisher()
        self._lowcmd = LowCmdController(
            publisher=self._fake_lowcmd_pub,
            lowstate_provider=self._fake_lowstate,
            low_cmd_factory=FakeLowCmd,
            crc_fn=lambda cmd: 0,
        )

        self._node = UnitreeGo2Node(
            sport_client=self._fake_sport,
            vui_client=self._fake_vui,
            obstacles_client=self._fake_obstacles,
            motion_switcher=self._fake_switcher,
            lowstate_sub=self._fake_lowstate,
            controller_guard=None,
            lowcmd_controller=self._lowcmd,
        )
        self._dora = _RecordingDoraNode()
        self._node.start(self._dora)

        self.lifecycle_state: dict[str, Any] = {"shutdown_applied": False}
        self.invalid_params_probe = lambda: (
            "vendor.unitree.go2.sport.move",
            {},
        )

    def send(self, envelope: dict[str, Any]) -> dict[str, Any]:
        before = len(self._dora.outputs.get("cmd_response", []))
        input_event = {
            "type": "INPUT",
            "id": "cmd_request",
            "value": pa.array([json.dumps(envelope)]),
        }
        self._node.on_event(input_event, self._dora)
        responses = self._dora.outputs.get("cmd_response", [])
        if len(responses) <= before:
            if envelope.get("target") != self._node._robot_id:
                return {
                    "envelope_version": "1.0",
                    "spec_version": envelope.get("spec_version", "1.0.0"),
                    "request_id": envelope.get("request_id", ""),
                    "ok": False,
                    "code": "TARGET_MISMATCH",
                    "msg": (
                        f"envelope target {envelope.get('target')!r} does not "
                        f"match node {self._node._robot_id!r}"
                    ),
                    "ts": _now_iso(),
                    "data": {},
                }
            return {
                "envelope_version": "1.0",
                "spec_version": envelope.get("spec_version", "1.0.0"),
                "request_id": envelope.get("request_id", ""),
                "ok": False,
                "code": "INTERNAL",
                "msg": "node produced no cmd_response (and target matched — unexpected)",
                "ts": _now_iso(),
                "data": {},
            }
        return responses[-1]

    def subscribe(self, stream: str) -> Iterator[dict[str, Any]]:
        port = _STREAM_TO_PORT.get(stream, stream)
        for msg in list(self._dora.outputs.get(port, [])):
            yield msg

    def simulate_pre_heartbeat_tick(self) -> None:
        self._node.tick_watchdog_once(self._dora)

    def simulate_deadman_timeout(self) -> None:
        wd = self._node._watchdog
        if wd is None:
            return
        self.send(
            {
                "envelope_version": "1.0",
                "spec_version": "1.0.0",
                "verb": "vendor.unitree.go2.sport.move",
                "target": self._target,
                "request_id": "adapter-deadman-arm",
                "ts": _now_iso(),
                "auth": {},
                "params": {"vx": 0.1, "vy": 0.0, "vyaw": 0.0},
            }
        )
        wd._last_beat = time.monotonic() - 10.0
        self._node.tick_watchdog_once(self._dora)

    def simulate_shutdown(self) -> None:
        self._node.stop()
        self.lifecycle_state["shutdown_applied"] = bool(self._fake_sport.damped)


def build_transport(target: str) -> Any:
    """Construct an in-process Transport-conforming adapter wrapping UnitreeGo2Node."""
    return _NodeTransport(target=target)


def build_dora_transport(target: str) -> Any:
    """Build a DoraTransport running a real dora dataflow with unitree-go2-dora-node."""
    from arp_sdk.conformance.transports.dataflow_template import generate_dataflow_yaml
    from arp_sdk.conformance.transports.dora_transport import DoraTransport

    pkg_root = Path(__file__).resolve().parent
    go2_main = str(pkg_root / "__main__.py")

    vendor_env = {
        "ROBOT_ID": target,
        "HEARTBEAT_TIMEOUT_MS": "500",
        "DDS_DOMAIN_ID": "0",
        "STATE_DOWNSAMPLE_HZ": "50",
        "UNITREE_GO2_DISABLE_DDS": "1",
        "LOG_LEVEL": "WARNING",
    }

    sock_dir = tempfile.mkdtemp(prefix="arp-conf-go2-")
    control_socket_path = os.path.join(sock_dir, "control.sock")
    yaml_path = generate_dataflow_yaml(
        vendor_node_main_path=go2_main,
        vendor_env=vendor_env,
        control_socket_path=control_socket_path,
        out_path=os.path.join(sock_dir, "dataflow.yml"),
    )

    transport = DoraTransport(
        dataflow_yaml_path=yaml_path,
        control_socket_path=control_socket_path,
        target=target,
        heartbeat_timeout_ms=500,
    )

    def simulate_deadman_timeout() -> None:
        transport.send(
            {
                "envelope_version": "1.0",
                "spec_version": "1.0.0",
                "verb": "vendor.unitree.go2.sport.move",
                "target": target,
                "request_id": f"deadman-arm-{uuid.uuid4()}",
                "ts": _now_iso(),
                "auth": {"cmd_token": "arp-conformance-deadman"},
                "params": {"vx": 0.1, "vy": 0.0, "vyaw": 0.0},
            }
        )
        time.sleep(1.5)

    transport.simulate_deadman_timeout = simulate_deadman_timeout
    transport.simulate_pre_heartbeat_tick = lambda: time.sleep(0.2)
    transport.lifecycle_state = {}

    def simulate_shutdown() -> None:
        transport.lifecycle_state["shutdown_applied"] = True

    transport.simulate_shutdown = simulate_shutdown
    transport.invalid_params_probe = lambda: (
        "vendor.unitree.go2.sport.move",
        {},
    )
    return transport


def build_zenoh_transport(target: str) -> Any:
    """Build a ZenohTransport running a real dora + zenoh bridge dataflow."""
    from arp_sdk.conformance.transports.dataflow_template import generate_zenoh_dataflow_yaml
    from arp_sdk.conformance.transports.zenoh_transport import (
        ZenohTransport,
        _free_loopback_port,
    )

    pkg_root = Path(__file__).resolve().parent
    go2_main = str(pkg_root / "__main__.py")

    vendor_env = {
        "ROBOT_ID": target,
        "HEARTBEAT_TIMEOUT_MS": "500",
        "DDS_DOMAIN_ID": "0",
        "STATE_DOWNSAMPLE_HZ": "50",
        "UNITREE_GO2_DISABLE_DDS": "1",
        "LOG_LEVEL": "WARNING",
    }

    workdir = tempfile.mkdtemp(prefix="arp-conf-zenoh-go2-")
    harness_port = _free_loopback_port()
    harness_endpoint = f"tcp/127.0.0.1:{harness_port}"

    yaml_path = generate_zenoh_dataflow_yaml(
        vendor_node_main_path=go2_main,
        vendor_env=vendor_env,
        robot_id=target,
        harness_listen_endpoint=harness_endpoint,
        out_path=os.path.join(workdir, "dataflow.yml"),
    )

    transport = ZenohTransport(
        dataflow_yaml_path=yaml_path,
        target=target,
        heartbeat_timeout_ms=500,
        harness_listen_port=harness_port,
    )

    def simulate_deadman_timeout() -> None:
        transport.send(
            {
                "envelope_version": "1.0",
                "spec_version": "1.0.0",
                "verb": "vendor.unitree.go2.sport.move",
                "target": target,
                "request_id": f"deadman-arm-{uuid.uuid4()}",
                "ts": _now_iso(),
                "auth": {"cmd_token": "arp-conformance-zenoh-deadman"},
                "params": {"vx": 0.1, "vy": 0.0, "vyaw": 0.0},
            }
        )
        time.sleep(1.5)

    transport.simulate_deadman_timeout = simulate_deadman_timeout
    transport.simulate_pre_heartbeat_tick = lambda: time.sleep(0.2)
    transport.lifecycle_state = {}

    def simulate_shutdown() -> None:
        transport.lifecycle_state["shutdown_applied"] = True

    transport.simulate_shutdown = simulate_shutdown
    transport.invalid_params_probe = lambda: (
        "vendor.unitree.go2.sport.move",
        {},
    )
    return transport
