import asyncio
import tempfile

from ple_harness.dataset import load_sample_tasks
from ple_harness.loop import run_loop
from ple_harness.models import ModelResponse
from ple_harness.reflection import CriticMemory, issue_key
from ple_harness.session import LocalSession
from ple_harness.solver import revision_message


class ReplayBackend:
    """Replays a fixed list of solutions and keeps every prompt it was sent."""

    name = "replay"

    def __init__(self, solutions):
        self.solutions = list(solutions)
        self.prompts: list[str] = []

    async def complete(self, messages, tools):
        del tools
        self.prompts.append(messages[-1].content)
        solution = self.solutions.pop(0) if len(self.solutions) > 1 else self.solutions[0]
        return ModelResponse(content=solution.model_dump_json(), model=self.name)


def _beam():
    return {task.id: task for task in load_sample_tasks()}["beam-moment"]


def _dropped_factor(task):
    """Right unit in the file, but the derivation claims a tenth of the real moment."""
    wrong = task.scripted_revised.model_copy(deep=True)
    wrong.derivations[0].result.value = 9.6
    return wrong


def _run(task, backend, max_revisions=2):
    async def go():
        with tempfile.TemporaryDirectory() as tmp:
            session = LocalSession(task.instruction, tmp, {"agent_timeout_sec": 600})
            return await run_loop(session, backend, critic_enabled=True, max_revisions=max_revisions)

    return asyncio.run(go())


def test_issue_key_groups_by_checker_and_quantity():
    assert issue_key("rederive: moment: expression evaluates to 96.0 kN*m, result says 96.0 N*m") == "rederive: moment"
    assert issue_key("format: solver did not return a solution") == "format: solver did not return a solution"


def test_memory_tracks_open_and_fixed_issues():
    memory = CriticMemory()
    assert memory.render() == []
    memory.record(["format: moment: unit 'N*m'", "rederive: moment: 96 vs 96000"])
    assert memory.render() == []
    memory.record(["rederive: moment: 9.6 vs 96", "bounds: L: negative"])
    assert memory.still_failing() == ["rederive: moment"]
    assert memory.fixed_earlier() == ["format: moment"]
    lines = memory.render()
    assert lines[1].startswith("Attempt 1: format: moment")
    assert any("Keep these fixed: format: moment" in line for line in lines)
    assert any("Change the approach for: rederive: moment" in line for line in lines)


def test_revision_prompt_without_memory_is_unchanged():
    message = revision_message(["format: x: y"], None)
    assert "Critic memory" not in message.content
    assert message.content.startswith("Critic rejected the solution.")


def test_second_revision_sees_what_the_first_one_fixed():
    task = _beam()
    backend = ReplayBackend([task.scripted_first, _dropped_factor(task), task.scripted_revised])
    result = _run(task, backend)
    assert result.retries == 2
    assert result.verdicts[-1].passed
    first_revision, second_revision = backend.prompts[1], backend.prompts[2]
    assert "Critic memory" not in first_revision
    assert "Critic memory for this task:" in second_revision
    assert "Keep these fixed: format: moment" in second_revision
    assert "Change the approach for: rederive: moment" in second_revision


def test_an_unchanged_revision_stops_the_retry_loop():
    task = _beam()
    backend = ReplayBackend([task.scripted_first])
    result = _run(task, backend, max_revisions=2)
    assert result.retries == 1
    assert len(result.verdicts) == 2
    assert not result.verdicts[-1].passed
    assert any("revision made no change" in line for line in result.logs)
    assert len(backend.prompts) == 2


def test_the_scripted_eval_path_is_unchanged():
    task = _beam()
    tasks = {t.id: t for t in load_sample_tasks()}
    from ple_harness.backend import build_backend

    result = _run(task, build_backend("scripted", tasks))
    assert result.retries == 1
    assert result.verdicts[-1].passed
