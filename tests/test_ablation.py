import asyncio

from ple_harness.eval_runner import ablate, ablation_configs


def test_configs_cover_all_leave_one_out_and_single_checkers():
    labels = [label for label, _ in ablation_configs()]
    assert labels[0] == "all five"
    assert len(labels) == 11
    assert all(len(checkers) == 4 for label, checkers in ablation_configs() if label.startswith("without"))
    assert all(len(checkers) == 1 for label, checkers in ablation_configs() if label.startswith("only"))


def test_every_planted_error_has_a_second_checker(tmp_path):
    summary = asyncio.run(ablate(tmp_path, "scripted", None))
    rows = {row["config"]: row for row in summary["ablation"]}
    # No single checker is a single point of failure on the illustrative set.
    for label, row in rows.items():
        if label.startswith("without") or label == "all five":
            assert row["caught_count"] == 4, label
            assert row["mean_score"] == 1.0, label
    assert rows["only rederive"]["caught_count"] == 4
    assert rows["only dimensions"]["caught"] == ["column-stress"]
    assert rows["only bounds"]["caught"] == ["pump-efficiency"]
    assert rows["only conservation"]["caught"] == ["pipe-continuity"]
    assert rows["only format"]["caught"] == ["beam-moment", "column-stress"]
    assert (tmp_path / "ablation.json").exists()
