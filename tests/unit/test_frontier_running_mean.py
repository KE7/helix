"""Frontier scores average a parent's fresh re-scores on shared ids.

With no validation set, validation uses the training set and each parent pick re-scores the
parent on ids the frontier ranks on.  HELIX folds those fresh scores into a
running mean per (candidate, id); see ``evolution._fold_parent_rescores``.
These tests drive the real ``run_evolution`` loop with a scripted evaluator
and mutator.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from helix.cli import cli
from helix.config import (
    DatasetConfig,
    EvaluatorConfig,
    EvolutionConfig,
    HelixConfig,
    SeedlessConfig,
    WorktreeConfig,
)
from helix.evolution import _validation_is_training_set, run_evolution
from helix.display import format_sample_counts
from helix.population import Candidate, EvalResult
from helix.state import load_state


SEED = "g0-s0"


def _cand(cid: str, root: Path) -> Candidate:
    return Candidate(
        id=cid,
        worktree_path=str(root / ".helix" / "worktrees" / cid),
        branch_name=f"helix/{cid}",
        generation=0,
        parent_id=None,
        parent_ids=[],
        operation="seed",
    )


def _write_jsonl(path: Path, n: int) -> Path:
    with open(path, "w") as f:
        for i in range(n):
            f.write(json.dumps({"idx": i}) + "\n")
    return path


def _config(
    tmp_path: Path,
    *,
    max_generations: int,
    seedless: SeedlessConfig | None = None,
    dataset: DatasetConfig | None = None,
    n_ids: int = 2,
) -> HelixConfig:
    return HelixConfig(
        objective="running mean test",
        evaluator=EvaluatorConfig(command="pytest -q"),
        dataset=dataset or DatasetConfig(),
        seedless=seedless
        or SeedlessConfig(train_path=_write_jsonl(tmp_path / "train.jsonl", n_ids)),
        evolution=EvolutionConfig(
            max_generations=max_generations,
            max_evaluations=10_000,
            perfect_score_threshold=None,
            minibatch_size=2,
            num_parallel_proposals=1,
            cache_evaluation=False,
            frontier_type="instance",
        ),
        worktree=WorktreeConfig(),
    )


class _Scripted:
    """Evaluator whose scores come from per-(candidate, HELIX_SPLIT) queues.

    Keyed on the split the evaluator actually receives, as a real evaluator
    that loads data by ``HELIX_SPLIT`` would be.  With no validation set,
    validation calls receive ``train`` too, so they draw from the same queue
    as parent re-scores.  ``scores[(cid, split)]`` is a list of per-call
    scores; each call takes the next one and gives it to every requested id.
    The last value repeats.  ``log`` records ``(cid, split, ids)`` per call.
    """

    def __init__(self, scores: dict[tuple[str, str], list[float]]) -> None:
        self.scores = scores
        self.calls: dict[tuple[str, str], int] = defaultdict(int)
        self.log: list[tuple[str, str, list[str]]] = []

    def __call__(
        self,
        candidate: Candidate,
        config: HelixConfig,
        split: str = "val",
        instance_ids: list[str] | None = None,
        **kwargs: Any,
    ) -> EvalResult:
        split = kwargs.get("helix_split") or split  # the HELIX_SPLIT it gets
        key = (candidate.id if candidate.id == SEED else "child", split)
        queue = self.scores[key]
        value = queue[min(self.calls[key], len(queue) - 1)]
        self.calls[key] += 1
        ids = instance_ids if instance_ids is not None else ["0"]
        self.log.append((candidate.id, split, list(ids)))
        return EvalResult(
            candidate_id=candidate.id,
            scores={"success": value},
            asi={},
            instance_scores={i: value for i in ids},
        )


@pytest.fixture
def mocks(mocker: Any, tmp_path: Path) -> dict[str, Any]:
    """Mock git, the agent and the evaluator; keep state and evaluations real."""
    seed = _cand(SEED, tmp_path)
    Path(seed.worktree_path).mkdir(parents=True)
    return {
        "create_seed_worktree": mocker.patch(
            "helix.evolution.create_seed_worktree", return_value=seed
        ),
        "run_evaluator": mocker.patch("helix.evolution.run_evaluator"),
        "mutate": mocker.patch(
            "helix.evolution.mutate",
            side_effect=lambda **kw: _cand(kw["new_id"], tmp_path),
        ),
        "merge": mocker.patch("helix.evolution.merge", return_value=None),
        "remove_worktree": mocker.patch("helix.evolution.remove_worktree"),
        "init_base_dir": mocker.patch("helix.evolution.init_base_dir"),
        "load_lineage": mocker.patch("helix.evolution.load_lineage", return_value={}),
        "find_merge_triplet": mocker.patch(
            "helix.evolution.find_merge_triplet", return_value=None
        ),
        "snapshot_candidate": mocker.patch("helix.evolution.snapshot_candidate"),
        "check": mocker.patch("helix.evolution._check_evaluator_script_exists"),
        "render_generation": mocker.patch("helix.evolution.render_generation"),
    }


def _saved_eval(tmp_path: Path, cid: str) -> dict[str, float]:
    data = json.loads((tmp_path / ".helix" / "evaluations" / f"{cid}.json").read_text())
    scores: dict[str, float] = data["instance_scores"]
    return scores


def test_parent_picked_twice_averages_its_rescored_ids(
    tmp_path: Path, mocks: dict[str, Any]
) -> None:
    """Validation 0.7, then fresh re-scores 0.3 and 0.5: the mean is 0.5 over 3."""
    # Every child scores 0 on its minibatch, so it is rejected and the seed
    # stays the only frontier candidate: it is the parent in both generations.
    # Validation and re-scores all receive HELIX_SPLIT=train, in that order.
    mocks["run_evaluator"].side_effect = _Scripted(
        {
            (SEED, "train"): [0.7, 0.3, 0.5],
            ("child", "train"): [0.0],
        }
    )
    result = run_evolution(_config(tmp_path, max_generations=2), tmp_path, tmp_path / ".helix")

    state = load_state(tmp_path)
    assert state is not None
    assert state.score_counts == {SEED: {"0": 3, "1": 3}}
    assert state.score_sums[SEED] == pytest.approx({"0": 1.5, "1": 1.5})
    assert result.instance_scores[SEED] == pytest.approx({"0": 0.5, "1": 0.5})
    assert state.instance_scores[SEED] == pytest.approx({"0": 0.5, "1": 0.5})
    # evaluations/ holds what the frontier ranks on.
    assert _saved_eval(tmp_path, SEED) == pytest.approx({"0": 0.5, "1": 0.5})
    saved = json.loads((tmp_path / ".helix" / "evaluations" / f"{SEED}.json").read_text())
    assert saved["scores"]["success"] == pytest.approx(0.5)

    # Both read-only views show how many samples each score averages, and
    # take the scores from state.json's sums, as resume does: imitate a crash
    # that left evaluations/ one fold behind.
    eval_path = tmp_path / ".helix" / "evaluations" / f"{SEED}.json"
    saved["instance_scores"] = {"0": 0.7, "1": 0.7}
    eval_path.write_text(json.dumps(saved))
    runner = CliRunner()
    frontier_out = runner.invoke(cli, ["frontier", "--dir", str(tmp_path)])
    assert frontier_out.exit_code == 0, frontier_out.output
    assert "Samples/id" in frontier_out.output
    assert "agg=0.5000" in frontier_out.output
    log_out = runner.invoke(cli, ["log", "--dir", str(tmp_path)], terminal_width=200)
    assert log_out.exit_code == 0, log_out.output
    assert "samples/id 3" in log_out.output
    assert "0.500" in log_out.output and "0.700" not in log_out.output


def test_format_sample_counts() -> None:
    assert format_sample_counts(["a", "b"], None) == "1"
    assert format_sample_counts(["a", "b"], {"a": 3, "b": 3}) == "3"
    assert format_sample_counts(["a", "b", "c"], {"a": 3}) == "1-3"


@pytest.mark.parametrize(
    "layout",
    ["separate_val_file", "same_val_path", "dataset_sizes_differ", "dataset_sizes_equal"],
)
def test_a_given_validation_set_never_changes_frontier_scores(
    tmp_path: Path, mocks: dict[str, Any], layout: str
) -> None:
    """With any validation set, nothing is averaged, even when ids coincide.

    Train and validation ids are both "0", "1" in every layout; an evaluator
    may still load different examples for them by ``HELIX_SPLIT``.
    """
    train = _write_jsonl(tmp_path / "train.jsonl", 2)
    if layout == "separate_val_file":
        seedless = SeedlessConfig(
            train_path=train, val_path=_write_jsonl(tmp_path / "val.jsonl", 2)
        )
        dataset = DatasetConfig()
    elif layout == "same_val_path":
        seedless, dataset = SeedlessConfig(train_path=train, val_path=train), DatasetConfig()
    else:
        train_size = 2 if layout == "dataset_sizes_equal" else 4
        seedless = SeedlessConfig()
        dataset = DatasetConfig(train_size=train_size, val_size=2)
    config = _config(tmp_path, max_generations=2, seedless=seedless, dataset=dataset)
    assert not _validation_is_training_set(config)
    mocks["run_evaluator"].side_effect = _Scripted(
        {
            (SEED, "val"): [0.7],
            (SEED, "train"): [0.3, 0.5],
            ("child", "train"): [0.0],
        }
    )
    result = run_evolution(config, tmp_path, tmp_path / ".helix")

    state = load_state(tmp_path)
    assert state is not None
    assert state.score_counts == {} and state.score_sums == {}
    assert result.instance_scores[SEED] == {"0": 0.7, "1": 0.7}
    assert _saved_eval(tmp_path, SEED) == {"0": 0.7, "1": 0.7}


def test_dataset_train_size_alone_averages(tmp_path: Path, mocks: dict[str, Any]) -> None:
    """``[dataset] train_size`` with no ``val_size`` validates on the training
    ids, so its re-scores are averaged like seedless with no ``val_path``."""
    config = _config(
        tmp_path, max_generations=2, seedless=SeedlessConfig(),
        dataset=DatasetConfig(train_size=2),
    )
    assert _validation_is_training_set(config)
    mocks["run_evaluator"].side_effect = _Scripted(
        {
            (SEED, "train"): [0.7, 0.3, 0.5],
            ("child", "train"): [0.0],
        }
    )
    result = run_evolution(config, tmp_path, tmp_path / ".helix")
    state = load_state(tmp_path)
    assert state is not None
    assert state.score_counts == {SEED: {"0": 3, "1": 3}}
    assert result.instance_scores[SEED] == pytest.approx({"0": 0.5, "1": 0.5})


def test_gate_compares_child_with_fresh_parent_scores(
    tmp_path: Path, mocks: dict[str, Any]
) -> None:
    """Fresh parent 0.3, mean (0.9 + 0.3) / 2 = 0.6, child 0.5: accepted.

    Gating on the mean would reject the child (0.5 < 0.6); gating on the
    fresh paired scores accepts it (0.5 > 0.3).
    """
    mocks["run_evaluator"].side_effect = _Scripted(
        {
            (SEED, "train"): [0.9, 0.3],
            ("child", "train"): [0.5],
        }
    )
    result = run_evolution(_config(tmp_path, max_generations=1), tmp_path, tmp_path / ".helix")

    assert "g1-s1" in result.instance_scores, "child should clear the gate"
    assert result.instance_scores[SEED] == pytest.approx({"0": 0.6, "1": 0.6})
    state = load_state(tmp_path)
    assert state is not None
    # The child's own scores are a single validation measurement.
    assert state.score_counts == {SEED: {"0": 2, "1": 2}}


def test_counts_survive_save_load_and_resume(
    tmp_path: Path, mocks: dict[str, Any]
) -> None:
    """A resumed run keeps folding on top of the saved sums and counts."""
    scripted = _Scripted(
        {
            (SEED, "train"): [0.7, 0.3, 0.5],
            ("child", "train"): [0.0],
        }
    )
    mocks["run_evaluator"].side_effect = scripted
    run_evolution(_config(tmp_path, max_generations=1), tmp_path, tmp_path / ".helix")

    state = load_state(tmp_path)
    assert state is not None
    assert state.score_counts == {SEED: {"0": 2, "1": 2}}
    assert state.score_sums[SEED] == pytest.approx({"0": 1.0, "1": 1.0})

    # Simulate a crash between the state.json save and the evaluations/
    # write: the stale single measurement on disk must not win on resume.
    eval_path = tmp_path / ".helix" / "evaluations" / f"{SEED}.json"
    stale = json.loads(eval_path.read_text())
    stale["instance_scores"] = {"0": 0.7, "1": 0.7}
    eval_path.write_text(json.dumps(stale))

    result = run_evolution(_config(tmp_path, max_generations=2), tmp_path, tmp_path / ".helix")

    assert mocks["create_seed_worktree"].call_count == 1, "second run must resume"
    state = load_state(tmp_path)
    assert state is not None
    assert state.score_counts == {SEED: {"0": 3, "1": 3}}
    assert state.score_sums[SEED] == pytest.approx({"0": 1.5, "1": 1.5})
    assert result.instance_scores[SEED] == pytest.approx({"0": 0.5, "1": 0.5})
    assert _saved_eval(tmp_path, SEED) == pytest.approx({"0": 0.5, "1": 0.5})


@pytest.mark.parametrize("validation_set", [False, True])
def test_validation_calls_get_the_split_of_the_data_they_score(
    tmp_path: Path, mocks: dict[str, Any], validation_set: bool
) -> None:
    """With no validation set, validation runs on training ids, so the
    evaluator must get ``HELIX_SPLIT=train`` for it; with one, ``val``.

    4 ids and minibatches of 2: a 4-id call is a validation call (the seed's
    and the accepted child's), a 2-id call a minibatch.
    """
    train = _write_jsonl(tmp_path / "train.jsonl", 4)
    seedless = (
        SeedlessConfig(train_path=train, val_path=_write_jsonl(tmp_path / "val.jsonl", 4))
        if validation_set
        else SeedlessConfig(train_path=train)
    )
    config = _config(tmp_path, max_generations=1, seedless=seedless)
    scripted = _Scripted(
        {
            (SEED, "train"): [0.3],
            (SEED, "val"): [0.3],
            ("child", "train"): [0.9],
            ("child", "val"): [0.9],
        }
    )
    mocks["run_evaluator"].side_effect = scripted
    result = run_evolution(config, tmp_path, tmp_path / ".helix")

    assert "g1-s1" in result.instance_scores, "child should clear the gate"
    validation = [(cid, split) for cid, split, ids in scripted.log if len(ids) == 4]
    minibatch = {split for _, split, ids in scripted.log if len(ids) == 2}
    expected = "val" if validation_set else "train"
    assert validation == [(SEED, expected), ("g1-s1", expected)]
    assert minibatch == {"train"}


def test_run_evaluator_sends_helix_split_and_keeps_the_internal_label(
    mocker: Any, tmp_path: Path
) -> None:
    """The evaluator gets ``helix_split``; ``split`` stays the label that
    timing spans and traces record (``helix ui`` tells validation time from
    gate time by it)."""
    from helix import executor

    received: list[str] = []

    def _eval(candidate: Candidate, split: str, ids: list[str] | None) -> EvalResult:
        received.append(split)
        return EvalResult(candidate_id=candidate.id, scores={}, asi={}, instance_scores={})

    mocker.patch.object(executor, "_EVALUATOR_OVERRIDE", _eval)
    traced = mocker.patch.object(executor.TRACE, "emit")
    config = _config(tmp_path, max_generations=1)
    executor.run_evaluator(
        _cand(SEED, tmp_path), config, split="val", instance_ids=["0"], helix_split="train"
    )
    assert received == ["train"]
    assert {c.kwargs.get("split") for c in traced.call_args_list} == {"val"}
