"""With no validation set, validation uses the training ids (GEPA parity).

GEPA's ``optimize_anything`` (``gepa/api.py``) does
``val_loader = ensure_loader(valset) if valset is not None else train_loader``.
``[dataset] train_size`` with no ``val_size`` used to give no validation ids,
so HELIX fell back to a single no-example validation call.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from helix.config import (
    DatasetConfig,
    EvaluatorConfig,
    EvolutionConfig,
    HelixConfig,
    WorktreeConfig,
)
from helix.evolution import run_evolution
from helix.population import Candidate, EvalResult


def _config(dataset: DatasetConfig) -> HelixConfig:
    return HelixConfig(
        objective="val defaults test",
        evaluator=EvaluatorConfig(command="pytest -q"),
        dataset=dataset,
        evolution=EvolutionConfig(
            max_generations=1,
            max_evaluations=10_000,
            perfect_score_threshold=None,
            minibatch_size=2,
            cache_evaluation=False,
        ),
        worktree=WorktreeConfig(),
    )


def _val_calls(mocker: Any, tmp_path: Path, dataset: DatasetConfig) -> list[list[str] | None]:
    seed = Candidate(
        id="g0-s0",
        worktree_path=str(tmp_path / "wt"),
        branch_name="helix/g0-s0",
        generation=0,
        parent_id=None,
        parent_ids=[],
        operation="seed",
    )
    calls: list[list[str] | None] = []

    def run_eval(
        candidate: Candidate,
        config: HelixConfig,
        split: str = "val",
        instance_ids: list[str] | None = None,
        **kwargs: Any,
    ) -> EvalResult:
        if split == "val":
            calls.append(instance_ids)
        ids = instance_ids if instance_ids is not None else ["0"]
        return EvalResult(
            candidate_id=candidate.id, scores={}, asi={},
            instance_scores={i: 0.5 for i in ids},
        )

    mocker.patch("helix.evolution.create_seed_worktree", return_value=seed)
    mocker.patch("helix.evolution.run_evaluator", side_effect=run_eval)
    mocker.patch("helix.evolution.mutate", return_value=None)
    mocker.patch("helix.evolution.init_base_dir")
    mocker.patch("helix.evolution.record_entry")
    mocker.patch("helix.evolution.load_lineage", return_value={})
    mocker.patch("helix.evolution.snapshot_candidate")
    mocker.patch("helix.evolution._check_evaluator_script_exists")
    mocker.patch("helix.evolution.render_generation")
    run_evolution(_config(dataset), tmp_path, tmp_path / ".helix")
    return calls


def test_train_size_without_val_size_validates_on_the_training_ids(
    mocker: Any, tmp_path: Path
) -> None:
    calls = _val_calls(mocker, tmp_path, DatasetConfig(train_size=3))
    assert calls == [["0", "1", "2"]]


@pytest.mark.parametrize("val_size", [2, 5])
def test_an_explicit_val_size_still_wins(
    mocker: Any, tmp_path: Path, val_size: int
) -> None:
    calls = _val_calls(mocker, tmp_path, DatasetConfig(train_size=3, val_size=val_size))
    assert calls == [[str(i) for i in range(val_size)]]


def test_resume_of_an_old_train_size_only_run_is_rejected() -> None:
    """A train_size-only state saved before this change holds one no-example
    score per candidate; mixing it with per-id scores would be silent."""
    from helix.exceptions import ResumeIncompatibleError
    from helix.evolution import _resume_semantics, _validate_resume_semantics
    from helix.state import BudgetState, EvolutionState

    config = _config(DatasetConfig(train_size=3))
    state = EvolutionState(
        generation=1, frontier=[], instance_scores={}, budget=BudgetState(),
        config_hash="x", frontier_type=config.evolution.frontier_type,
        resume_semantics=_resume_semantics(config),
    )
    _validate_resume_semantics(state, config)  # a run saved by this version resumes

    del state.resume_semantics["validation"]  # as saved by HELIX 0.4.0
    with pytest.raises(ResumeIncompatibleError) as exc_info:
        _validate_resume_semantics(state, config)
    assert "helix clean" in (exc_info.value.suggestion or "")

    # Configs with a validation set never get the pin, so their old states resume.
    both = _config(DatasetConfig(train_size=3, val_size=2))
    assert "validation" not in _resume_semantics(both)
