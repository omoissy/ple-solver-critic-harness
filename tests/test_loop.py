import asyncio
import tempfile
import time

from ple_harness.backend import build_backend
from ple_harness.critic.engine import review
from ple_harness.dataset import load_sample_tasks
from ple_harness.loop import run_loop
from ple_harness.router import route
from ple_harness.scoring import score_deliverable
from ple_harness.session import LocalSession


def test_router_reads_explicit_fields():
    parsed = route(load_sample_tasks()[0].instruction)
    assert parsed.task_id
    assert parsed.deliverable_path
    assert parsed.illustrative
    assert parsed.givens


def test_scripted_fixtures_fail_then_pass():
    for task in load_sample_tasks():
        first = review(task.scripted_first, task.scripted_first.deliverable_text)
        revised = review(task.scripted_revised, task.scripted_revised.deliverable_text)
        assert not first.passed, task.id
        assert revised.passed, (task.id, revised.issues)
        score_first, _ = score_deliverable(task.scripted_first.deliverable_text, task.reference)
        score_revised, _ = score_deliverable(task.scripted_revised.deliverable_text, task.reference)
        assert score_first == 0
        assert score_revised == 1


def test_critic_on_revises_beam():
    async def check():
        tasks = {task.id: task for task in load_sample_tasks()}
        task = tasks["beam-moment"]
        with tempfile.TemporaryDirectory() as tmp:
            session = LocalSession(task.instruction, tmp, {"agent_timeout_sec": 600})
            return await run_loop(session, build_backend("scripted", tasks), critic_enabled=True), task

    result, task = asyncio.run(check())
    assert result.retries == 1
    assert result.verdicts[0].passed is False
    assert result.verdicts[-1].passed is True
    assert "revise" in result.phases
    score, notes = score_deliverable(result.deliverable_text, task.reference)
    assert score == 1, notes
    assert result.wrote_file
    assert result.cost_usd == 0.0
    assert result.input_tokens == 0


def test_critic_off_keeps_the_first_answer():
    async def check():
        tasks = {task.id: task for task in load_sample_tasks()}
        task = tasks["beam-moment"]
        with tempfile.TemporaryDirectory() as tmp:
            session = LocalSession(task.instruction, tmp, {"agent_timeout_sec": 600})
            return await run_loop(session, build_backend("scripted", tasks), critic_enabled=False), task

    result, task = asyncio.run(check())
    assert result.retries == 0
    assert result.verdicts == []
    assert "criticize" not in result.phases
    score, _notes = score_deliverable(result.deliverable_text, task.reference)
    assert score == 0


def test_expired_budget_skips_revision():
    async def check():
        tasks = {task.id: task for task in load_sample_tasks()}
        task = tasks["pipe-continuity"]
        with tempfile.TemporaryDirectory() as tmp:
            session = LocalSession(task.instruction, tmp, {"agent_timeout_sec": 600})
            session.deadline = time.monotonic() - 5
            return (
                await run_loop(
                    session,
                    build_backend("scripted", tasks),
                    critic_enabled=True,
                    wrap_up_sec=60,
                ),
                task,
            )

    result, task = asyncio.run(check())
    assert result.retries == 0
    assert result.verdicts
    assert result.verdicts[-1].passed is False
    score, _notes = score_deliverable(result.deliverable_text, task.reference)
    assert score == 0
