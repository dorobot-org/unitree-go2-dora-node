"""Ensure repo root and tests/ are on sys.path for bare pytest runs."""
from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
_TESTS = os.path.join(_ROOT, "tests")
for p in (_ROOT, _TESTS):
    if p not in sys.path:
        sys.path.insert(0, p)
