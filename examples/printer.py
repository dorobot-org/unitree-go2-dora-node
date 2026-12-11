"""Standalone Dora sink printing cmd_response, capabilities, and safety_event."""

from __future__ import annotations

from dora import Node


def main() -> None:
    node = Node()
    for event in node:
        if event["type"] == "INPUT":
            port = event["id"]
            payload = event["value"].to_pylist()
            print(f"[printer:{port}] {payload}", flush=True)


if __name__ == "__main__":
    main()
