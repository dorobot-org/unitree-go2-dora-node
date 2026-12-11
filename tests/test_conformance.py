"""Run official arp_sdk.conformance suites (Envelope, CommonVerbs, Lifecycle) in-process.

Skips cleanly when arp-sdk is not installed (minimal offline unit-test CI).
"""

from __future__ import annotations

import pytest


def test_arp_sdk_conformance_inproc() -> None:
    runner_mod = pytest.importorskip("arp_sdk.conformance.runner")
    envelope_mod = pytest.importorskip("arp_sdk.conformance.suites.envelope")
    common_mod = pytest.importorskip("arp_sdk.conformance.suites.common_verbs")
    lifecycle_mod = pytest.importorskip("arp_sdk.conformance.suites.lifecycle")

    from unitree_go2_node.conformance_adapter import build_transport

    target = "unitree-go2-001"
    transport = build_transport(target)
    try:
        runner = runner_mod.ConformanceRunner(target, transport=transport)
        runner.register_suite(envelope_mod.EnvelopeSuite())
        runner.register_suite(common_mod.CommonVerbsSuite())
        runner.register_suite(lifecycle_mod.LifecycleSuite())
        report = runner.run_all()
        assert report.total >= 18
        assert report.failed == 0, f"Conformance failures: {report.failures}"
        assert report.passed == report.total
    finally:
        transport.simulate_shutdown()
