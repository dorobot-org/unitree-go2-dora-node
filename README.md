# unitree-go2-dora-node

Unitree Go2 quadruped vendor adapter for [Dora 1.0/1.1](https://github.com/dora-rs/dora) and [ARP SDK](https://github.com/dorobot-org/arp-sdk), conforming to `SPEC-VENDOR-NODE-V1` (`vendor-spec/1`).

Exposes 32 verbs (4 common + 15 `sport.*` + 4 `vui.*` + 2 `obstacles_avoid.*` + 3 `motion_switcher.*` + 4 `lowcmd.*`) over the standard JSON wire envelope (`cmd_request`, `cmd_response`, `capabilities`, `state`, `safety_event`) with three backends:

1. **Real hardware (`unitree_sdk2_python` over CycloneDDS)** — official [Unitree SDK2](https://support.unitree.com/home/en/developer/Obtain%20SDK) (`SportClient`, `VuiClient`, `ObstaclesAvoidClient`, `MotionSwitcherClient`, `rt/lowstate`, and 500 Hz 12-DOF `rt/lowcmd`).
2. **MuJoCo 12-DOF physics simulation (`UNITREE_GO2_MUJOCO_SIM=1`)** — drives the official [`unitreerobotics/unitree_mujoco`](https://github.com/unitreerobotics/unitree_mujoco) `unitree_robots/go2/scene.xml` model (loaded externally via `GO2_MUJOCO_SCENE`), mapping actuators in SDK2 `FR, FL, RR, RL` (`0..11`) order and supporting both high-level `sport.*` (diagonal-pair trot gait, `Euler`, `Hello`, `Stretch`, `Sit`, `StandDown`, `Damp`) and low-level 12-DOF `lowcmd.*` verbs.
3. **Offline fake backend (`UNITREE_GO2_DISABLE_DDS=1`)** — zero-dependency unit testing and `arp_sdk.conformance` runs.

## Quick Start: MuJoCo 3D Simulation + ARP MCP Host

```bash
# 1. Sparse-clone the official Unitree Go2 12-DOF MJCF assets (external, read-only)
git clone --depth 1 --filter=blob:none --sparse https://github.com/unitreerobotics/unitree_mujoco.git /tmp/unitree_mujoco
git -C /tmp/unitree_mujoco sparse-checkout set unitree_robots/go2

# 2. Install unitree-go2-dora-node[sim] alongside arp-sdk, robot-gateway, and mcp-adapter
pip install -e ".[sim]"

# 3. Start the Dora 1.1 dataflow (Unitree Go2 MuJoCo node <-> ARP Zenoh bridge)
export GO2_MUJOCO_SCENE=/tmp/unitree_mujoco/unitree_robots/go2/scene.xml
export GO2_MUJOCO_VIEWER=1   # omit for headless simulation
dora run examples/dataflow-mujoco-zenoh.yml

# 4. In a second terminal, start ARP's loopback MCP host
GO2_MCP_TOKEN=dev-token mcp-adapter serve --config examples/host.go2.sim.json
```

The MCP host starts **fail-closed** (`latched=true`) and enforces per-verb `safety_tier` ceilings (`observe` < `safe_motion` < `full_actuation`):

- `vui.*`, `obstacles_avoid.get`, `motion_switcher.check` are `observe` (allowed even while latched).
- `sport.*` locomotion & posture verbs (except `sport.trot_run`) are `safe_motion` (allowed after `robot_vendor_rearm` under `max_safety_tier: "safe_motion"`).
- `sport.trot_run` and `lowcmd.*` direct 12-DOF actuator verbs are `full_actuation` (blocked with `SAFETY_TIER_DENIED` unless a profile explicitly opts into `max_safety_tier: "full_actuation"`).
- `robot_vendor_estop` (`robot.estop`) is `emergency_override`, bypassing latch and rate limits to immediately disarm `LowCmdController` (`Off`) and engage `SportClient.Damp()`.

## Standalone Modes

```bash
# Pure Dora standalone dataflow (offline DDS-disabled mode)
UNITREE_GO2_DISABLE_DDS=1 dora run examples/dataflow-standalone.yml

# Mode C: importable types without Dora, unitree_sdk2py, or MuJoCo
python examples/client_only.py
```

## Configuration

| Env var | Default | Description |
| --- | --- | --- |
| `ROBOT_ID` | *(required)* | Instance ID used for `target` routing per SPEC-V1 §6.1. |
| `HEARTBEAT_TIMEOUT_MS` | `500` | Deadman watchdog timeout in milliseconds (`0` disables). |
| `DDS_DOMAIN_ID` | `0` | CycloneDDS domain ID for real Go2 hardware. |
| `DDS_NETWORK_INTERFACE` | `""` | Optional NIC name (e.g. `eno1`); empty = auto. |
| `STATE_DOWNSAMPLE_HZ` | `50` | Max publish rate for `robot.state` (`lowstate`) stream. |
| `UNITREE_GO2_MUJOCO_SIM` | `0` | Set `1` to enable the in-process 12-DOF `MujocoGo2Sim` backend. |
| `GO2_MUJOCO_SCENE` | *(empty)* | Path to `unitree_mujoco/unitree_robots/go2/scene.xml` when `UNITREE_GO2_MUJOCO_SIM=1`. |
| `GO2_MUJOCO_VIEWER` | `0` | Set `1` to open the interactive 3D MuJoCo viewer. |
| `GO2_MUJOCO_REALTIME` | `1` | Set `0` to step MuJoCo faster than real time in headless tests. |
| `UNITREE_GO2_DISABLE_DDS` | `0` | Set `1` to run with offline in-memory SDK fakes. |

## Testing

```bash
# Offline unit suite (zero hardware or MuJoCo assets required)
pytest tests/

# Full suite including 12-DOF MuJoCo physics + 3-process Dora/Zenoh/MCP E2E
GO2_MUJOCO_SCENE=/tmp/unitree_mujoco/unitree_robots/go2/scene.xml pytest tests/ -v
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).
