"""Pre-flight ControllerGuard using MotionSwitcherClient.CheckMode()."""

from __future__ import annotations

import logging
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)


class ControllerGuardError(RuntimeError):
    """Raised when an unexpected controller already holds MotionSwitcher mode or RPC fails."""


class ControllerGuard:
    def __init__(
        self,
        motion_switcher: Optional[Any] = None,
        allowed_modes: Iterable[str] = ("",),
    ) -> None:
        self._switcher = motion_switcher
        self._allowed = {str(m) for m in allowed_modes}

    def check(self) -> None:
        if self._switcher is None:
            logger.debug("ControllerGuard: motion_switcher=None, skipping pre-flight")
            return
        raw = self._switcher.CheckMode()
        if isinstance(raw, tuple) and len(raw) >= 2:
            code, mode = raw[0], raw[1]
            if isinstance(code, int) and code != 0:
                raise ControllerGuardError(
                    f"MotionSwitcher.CheckMode() RPC failed with code={code}"
                )
        else:
            mode = raw
        mode_str = "" if mode is None else str(mode)
        if isinstance(mode, dict):
            mode_str = str(mode.get("name", ""))
        if mode_str not in self._allowed:
            raise ControllerGuardError(
                f"MotionSwitcher mode held by {mode_str!r}; allowed={sorted(self._allowed)}"
            )
