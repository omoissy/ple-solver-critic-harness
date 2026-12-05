import asyncio

from ple_harness.demo import run_demo
from ple_harness.server import LISTEN_HOST


def test_serve_binds_all_interfaces():
    assert LISTEN_HOST == "0.0.0.0"


def test_websocket_demo_revises_and_scores():
    outcome = asyncio.run(run_demo("beam-moment"))
    assert outcome["done_type"] == "done"
    assert outcome["score"] == 1
    assert any("critic fail" in line for line in outcome["logs"])
    assert any("critic pass" in line for line in outcome["logs"])
    assert "kN*m" in outcome["deliverable"]
