"""Thread-safe rt/lowstate CycloneDDS subscriber wrapper for Unitree Go2."""

from __future__ import annotations

import threading
from typing import Any, Optional


class LowStateSubscriber:
    """Caches the latest unitree_go.msg.dds_.LowState_ message received from DDS."""

    def __init__(self, topic: str = "rt/lowstate") -> None:
        self._topic = topic
        self._lock = threading.Lock()
        self._latest: Optional[Any] = None
        self._sub: Optional[Any] = None

    def Init(self, queue_size: int = 10) -> None:
        from unitree_sdk2py.core.channel import ChannelSubscriber  # noqa: PLC0415
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_  # noqa: PLC0415

        self._sub = ChannelSubscriber(self._topic, LowState_)
        self._sub.Init(self._on_msg, queue_size)

    def _on_msg(self, msg: Any) -> None:
        with self._lock:
            self._latest = msg

    def latest(self) -> Optional[Any]:
        with self._lock:
            return self._latest


def make_lowstate_subscriber(topic: str = "rt/lowstate") -> LowStateSubscriber:
    sub = LowStateSubscriber(topic=topic)
    sub.Init()
    return sub
