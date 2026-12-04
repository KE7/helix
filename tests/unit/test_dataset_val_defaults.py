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


def _seed_validation(
    mocker: Any, tmp_path: Path, dataset: DatasetConfig
) -> tuple[str, list[str] | None]:
    """The seed's validation call, the run's first evaluator call: (split, ids)."""
    seed = Candidate(
        id="g0-s0",
        worktree_path=str(tmp_path / "wt"),
        branch_name="helix/g0-s0",
        generation=0,
        parent_id=None,
        parent_ids=[],
        operation="seed",
    )
    calls: list[tuple[str, list[str] | None]] = []

    def run_eval(
        candidate: Candidate,
        config: HelixConfig,
        split: str = "val",
        instance_ids: list[str] | None = None,
        **kwargs: Any,
    ) -> EvalResult:
        calls.append((kwargs.get("helix_split") or split, instance_ids))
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
    return calls[0]


def test_train_size_without_val_size_validates_on_the_training_ids(
    mocker: Any, tmp_path: Path
) -> None:
    # On the training ids, so the evaluator gets HELIX_SPLIT=train.
    assert _seed_validation(mocker, tmp_path, DatasetConfig(train_size=3)) == (
        "train", ["0", "1", "2"],
    )


@pytest.mark.parametrize("val_size", [2, 5])
def test_an_explicit_val_size_still_wins(
    mocker: Any, tmp_path: Path, val_size: int
) -> None:
    assert _seed_validation(
        mocker, tmp_path, DatasetConfig(train_size=3, val_size=val_size)
    ) == ("val", [str(i) for i in range(val_size)])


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


def _state_for(config: HelixConfig, semantics: dict[str, Any]) -> Any:
    from helix.state import BudgetState, EvolutionState

    return EvolutionState(
        generation=1, frontier=[], instance_scores={}, budget=BudgetState(),
        config_hash="x", frontier_type=config.evolution.frontier_type,
        resume_semantics=semantics,
    )


def test_a_legacy_train_size_only_state_is_rejected_too() -> None:
    """A state from before resume_semantics existed (empty dict) must not
    skip the check and resume with mixed scores."""
    from helix.exceptions import ResumeIncompatibleError
    from helix.evolution import _validate_resume_semantics

    config = _config(DatasetConfig(train_size=3))
    with pytest.raises(ResumeIncompatibleError, match="single no-example call"):
        _validate_resume_semantics(_state_for(config, {}), config)


def _seedless_config(tmp_path: Path, *, val: bool) -> HelixConfig:
    from helix.config import SeedlessConfig

    train = tmp_path / "train.json"
    train.write_text("[1, 2, 3]")
    val_path = tmp_path / "val.json"
    val_path.write_text("[1, 2]")
    return _config(DatasetConfig()).model_copy(
        update={
            "seedless": SeedlessConfig(
                train_path=train, val_path=val_path if val else None
            )
        }
    )


def test_seedless_runs_are_pinned_and_old_seedless_states_still_resume(
    tmp_path: Path,
) -> None:
    """Seedless with no val_path validated on the training ids before the pin
    existed, so an old state without it resumes.  Adding a validation set to
    a pinned run is rejected."""
    from helix.exceptions import ResumeIncompatibleError
    from helix.evolution import _resume_semantics, _validate_resume_semantics

    config = _seedless_config(tmp_path, val=False)
    pinned = _resume_semantics(config)
    assert pinned["validation"] == "train_ids"

    old = {k: v for k, v in pinned.items() if k != "validation"}
    _validate_resume_semantics(_state_for(config, old), config)  # resumes
    _validate_resume_semantics(_state_for(config, {}), config)  # legacy too

    with_val = _seedless_config(tmp_path, val=True)
    assert "validation" not in _resume_semantics(with_val)
    with pytest.raises(ResumeIncompatibleError, match="validation"):
        _validate_resume_semantics(_state_for(with_val, pinned), with_val)


def test_val_size_zero_counts_as_a_given_validation_set() -> None:
    """Zero sizes are the explicit no-example marker: ``val_size = 0`` keeps
    its single no-example validation call, so nothing is averaged or pinned."""
    from helix.evolution import _resume_semantics, _validation_is_training_set

    config = _config(DatasetConfig(train_size=3, val_size=0))
    assert not _validation_is_training_set(config)
    assert "validation" not in _resume_semantics(config)


def test_val_size_zero_validates_with_one_no_example_call(
    mocker: Any, tmp_path: Path
) -> None:
    assert _seed_validation(
        mocker, tmp_path, DatasetConfig(train_size=3, val_size=0)
    ) == ("val", None)
