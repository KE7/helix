"""Unit tests for crash recovery and resume functionality.

Covers:
- test_state_saved_before_crash: state.json is written when an exception occurs mid-generation
- test_resume_skips_missing_worktrees: missing worktrees are dropped from frontier with a warning
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from helix.exceptions import ResumeIncompatibleError
from helix.state import BudgetState, EvolutionState, load_state, save_state


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_state(
    generation: int = 2,
    frontier: list[str] | None = None,
) -> EvolutionState:
    return EvolutionState(
        generation=generation,
        frontier=frontier if frontier is not None else ["g0-s0", "g1-m1"],
        instance_scores={},
        budget=BudgetState(evaluations=5),
        config_hash="abc123",
    )


# ---------------------------------------------------------------------------
# test_state_saved_before_crash
# ---------------------------------------------------------------------------


def test_state_saved_before_crash(tmp_path: Path) -> None:
    """State.json must be written before an exception propagates out of run_evolution."""
    from helix.config import (
        AgentConfig,
        DatasetConfig,
        EvolutionConfig,
        EvaluatorConfig,
        HelixConfig,
        WorktreeConfig,
    )
    from helix.evolution import run_evolution
    from helix.population import Candidate, EvalResult

    project_root = tmp_path / "proj"
    project_root.mkdir()
    base_dir = project_root / ".helix"

    # Minimal config with 3 generations max
    config = HelixConfig(
        objective="test",
        evaluator=EvaluatorConfig(command="echo 1"),
        evolution=EvolutionConfig(max_generations=3, frontier_type="instance"),
        agent=AgentConfig(),
        dataset=DatasetConfig(),
        worktree=WorktreeConfig(),
    )

    seed_candidate = Candidate(
        id="g0-s0",
        worktree_path=str(tmp_path / "wt" / "g0-s0"),
        branch_name="helix/g0-s0",
        generation=0,
        parent_id=None,
        parent_ids=[],
        operation="seed",
    )
    seed_result = EvalResult(
        candidate_id="g0-s0",
        scores={"score": 0.5},
        instance_scores={},
        asi={},
    )

    boom_error = RuntimeError("simulated crash mid-generation")

    # Patch create_seed_worktree and run_evaluator so we control when to crash.
    call_count = [0]

    def fake_run_evaluator(candidate, cfg, split=None, instances=None, **kwargs):
        call_count[0] += 1
        if call_count[0] == 1:
            # First call = seed evaluation — succeed
            return seed_result
        # Second call (gen 1 train eval) — crash
        raise boom_error

    # Make HelixProgress a no-op context manager
    mock_ctx = MagicMock()
    mock_ctx.__enter__ = MagicMock(return_value=mock_ctx)
    mock_ctx.__exit__ = MagicMock(return_value=False)

    with (
        patch("helix.evolution.create_seed_worktree", return_value=seed_candidate),
        patch("helix.evolution.run_evaluator", side_effect=fake_run_evaluator),
        patch("helix.evolution.HelixLiveDisplay", return_value=mock_ctx),
    ):

        with pytest.raises(RuntimeError, match="simulated crash"):
            run_evolution(config, project_root, base_dir)

    # State file must have been written even though an exception propagated
    state_file = project_root / ".helix" / "state.json"
    assert state_file.exists(), "state.json was not written before crash propagated"

    loaded = load_state(project_root)
    assert loaded is not None, "Could not load state after crash"
    # The seed was evaluated successfully so it should be in the frontier
    assert "g0-s0" in loaded.frontier, "Seed should be in frontier after successful seed eval"


@pytest.mark.parametrize(
    ("interrupt_at", "mismatch"),
    [
        ("tail", None),
        ("publication", None),
        ("tail", "context"),
        ("tail", "parent"),
        ("tail", "sample"),
        ("tail", "passthrough"),
        ("mutation", None),
        ("gate", None),
    ],
)
def test_restart_committed_mutation(tmp_path, monkeypatch, interrupt_at, mismatch):
    """Run the actual proposal and resume paths using committed git worktrees."""
    from helix import evolution
    from helix.config import DatasetConfig, EvolutionConfig, EvaluatorConfig, HelixConfig
    from helix.population import EvalResult
    from helix.worktree import clone_candidate, helix_git_env

    def git(worktree, *args):
        return subprocess.check_output(["git", "-C", str(worktree), *args], text=True).strip()

    for key, value in helix_git_env().items():
        monkeypatch.setenv(key, value)
    git(tmp_path, "init", "-q")
    (tmp_path / "solver.txt").write_text("parent\n")
    git(tmp_path, "add", "solver.txt")
    git(tmp_path, "commit", "-qm", "seed")
    base_dir = tmp_path / ".helix"
    child_id = "g1-s1"
    child_tree = base_dir / "worktrees" / child_id
    monkeypatch.setenv("GPU_ID", "0")
    config = HelixConfig(
        objective="Improve score",
        evaluator=EvaluatorConfig(command="echo score"),
        dataset=DatasetConfig(train_size=14, val_size=210),
        evolution=EvolutionConfig(
            max_generations=1, minibatch_size=14, val_stage_size=45, cache_evaluation=False,
        ),
        env={"LIBRARY_SNAPSHOT": "library-a"},
        passthrough_env=["GPU_ID"],
    )

    mutations = []
    evaluations = []
    interrupted = False

    def mutate(parent, new_id, base_dir, **kwargs):
        child = clone_candidate(parent, new_id, base_dir)
        mutations.append(new_id)
        (Path(child.worktree_path) / "solver.txt").write_text(f"child {len(mutations)}\n")
        if not interrupted and interrupt_at == "mutation":
            raise KeyboardInterrupt("restart")
        return child

    def evaluate(candidate, config, *, split, instance_ids, evaluation_phase):
        evaluations.append((candidate.id, split, len(instance_ids)))
        if not interrupted and interrupt_at == "tail" and evaluations[-1] == (child_id, "val", 165):
            raise KeyboardInterrupt("restart")
        score = 0.1 if candidate.id == "g0-s0" else 0.2
        # A lower tail score proves the staged gate alone decides admission.
        if len(instance_ids) == 165:
            score = 0.0
        return EvalResult(
            candidate_id=candidate.id, scores={}, asi={},
            instance_scores={eid: score for eid in instance_ids},
        )

    save_evaluation = evolution._save_evaluation
    snapshot = evolution.snapshot_candidate

    def snapshot_child(candidate, message):
        if not interrupted and interrupt_at == "gate" and candidate.id == child_id:
            raise KeyboardInterrupt("restart")
        return snapshot(candidate, message)

    def publish(base_dir, result):
        if not interrupted and interrupt_at == "publication" and result.candidate_id == child_id:
            raise KeyboardInterrupt("restart")
        save_evaluation(base_dir, result)

    monkeypatch.setattr(evolution, "mutate", mutate)
    monkeypatch.setattr(evolution, "run_evaluator", evaluate)
    monkeypatch.setattr(evolution, "_save_evaluation", publish)
    monkeypatch.setattr(evolution, "snapshot_candidate", snapshot_child)
    with pytest.raises(KeyboardInterrupt, match="restart"):
        evolution.run_evolution(config, tmp_path, base_dir)

    state = load_state(tmp_path)
    assert state is not None
    assert state.completed_generation == 0
    assert state.frontier == ["g0-s0"]
    assert child_tree.is_dir()
    child_sha = git(child_tree, "rev-parse", "HEAD")
    if interrupt_at == "gate":
        # Seed validation plus the parent and child minibatches, saved before gating.
        assert state.budget.evaluations == 210 + 2 * 14
    if interrupt_at in ("mutation", "gate"):
        assert state.pending_validation == {}
    else:
        assert state.generation == 1
        checkpoint = state.pending_validation[child_id]
        receipt = checkpoint["receipt"]
        assert receipt["child_sha"] == child_sha
        assert receipt["parent_id"] == "g0-s0"
        assert set(receipt["sample"]["ids"]) == {str(i) for i in range(14)}
        assert receipt["sample"]["parent_scores"] == [0.1] * 14
        assert receipt["sample"]["child_scores"] == [0.2] * 14
        assert set(checkpoint["results"]) == (
            {"stage", "tail"} if interrupt_at == "publication" else {"stage"}
        )
    if mismatch == "context":
        config = config.model_copy(update={"env": {"LIBRARY_SNAPSHOT": "library-b"}})
    elif mismatch == "passthrough":
        monkeypatch.setenv("GPU_ID", "1")
    elif mismatch == "parent":
        parent_eval = base_dir / "evaluations" / "g0-s0.json"
        payload = json.loads(parent_eval.read_text())
        payload["instance_scores"]["0"] = 0.15
        parent_eval.write_text(json.dumps(payload))
    elif mismatch == "sample":
        state.pending_validation[child_id]["receipt"]["sample"]["ids"][0] = "unknown"
        save_state(state, tmp_path)

    interrupted = True
    evaluations.clear()
    with patch.object(evolution, "remove_worktree", wraps=evolution.remove_worktree) as remove:
        evolution.run_evolution(config, tmp_path, base_dir)

    final = load_state(tmp_path)
    assert final is not None
    assert final.generation == final.completed_generation == 1
    assert final.frontier == ["g0-s0", child_id]
    assert final.pending_validation == {}
    assert len(final.instance_scores[child_id]) == 210
    if mismatch in ("context", "parent", "sample") or interrupt_at in ("mutation", "gate"):
        remove.assert_called_once()
        assert mutations == [child_id, child_id]
        assert evaluations == [
            ("g0-s0", "train", 14), (child_id, "train", 14),
            (child_id, "val", 45), (child_id, "val", 165),
        ]
    else:
        remove.assert_not_called()
        assert mutations == [child_id]
        assert git(child_tree, "rev-parse", "HEAD") == child_sha
        assert evaluations == ([(child_id, "val", 165)] if interrupt_at == "tail" else [])
        assert final.budget.evaluations == 210 + 2 * 14 + 45 + 165


def test_restart_pxn_batch_mid_validation(tmp_path, monkeypatch):
    """A P*N batch interrupted in its second child's tail resumes like an uninterrupted run.

    Two parents times two mutations give four children, all gated and
    receipted before the first is validated.  The interrupt leaves one child
    on the frontier, one with its stage saved and two untouched.  Resume must
    keep the first, run only the second's tail, validate the last two in full
    in sampled order, and run no agent, reaching the reference run's state.
    """
    from helix import evolution
    from helix.config import DatasetConfig, EvolutionConfig, EvaluatorConfig, HelixConfig
    from helix.population import EvalResult
    from helix.worktree import clone_candidate, helix_git_env

    def git(worktree, *args):
        return subprocess.check_output(["git", "-C", str(worktree), *args], text=True).strip()

    for key, value in helix_git_env().items():
        monkeypatch.setenv(key, value)
    config = HelixConfig(
        objective="Improve score",
        evaluator=EvaluatorConfig(command="echo score"),
        dataset=DatasetConfig(train_size=14, val_size=210),
        evolution=EvolutionConfig(
            max_generations=1, minibatch_size=14, val_stage_size=45, cache_evaluation=False,
            num_parallel_proposals=2, mutations_per_parent=2,
        ),
    )
    mutations: list[str] = []
    evaluations: list[tuple[str, str, int]] = []
    interrupt = {"armed": False, "tails": 0}

    def mutate(parent, new_id, base_dir, **kwargs):
        child = clone_candidate(parent, new_id, base_dir)
        mutations.append(new_id)
        (Path(child.worktree_path) / "solver.txt").write_text(f"{new_id}\n")
        return child

    def evaluate(candidate, config, *, split, instance_ids, evaluation_phase):
        evaluations.append((candidate.id, split, len(instance_ids)))
        if interrupt["armed"] and split == "val" and len(instance_ids) == 165:
            interrupt["tails"] += 1
            if interrupt["tails"] == 2:
                raise KeyboardInterrupt("restart")
        # Each child scores differently, so frontier order and dominance
        # depend on the order the children are validated in.
        slot = 0 if candidate.id == "g0-s0" else int(candidate.id.rsplit("-s", 1)[1])
        score = 0.0 if len(instance_ids) == 165 else 0.1 + 0.05 * slot
        return EvalResult(
            candidate_id=candidate.id, scores={}, asi={},
            instance_scores={eid: score for eid in instance_ids},
        )

    monkeypatch.setattr(evolution, "mutate", mutate)
    monkeypatch.setattr(evolution, "run_evaluator", evaluate)

    def init(root):
        root.mkdir()
        git(root, "init", "-q")
        (root / "solver.txt").write_text("parent\n")
        git(root, "add", "solver.txt")
        git(root, "commit", "-qm", "seed")
        return root / ".helix"

    reference_root = tmp_path / "reference"
    evolution.run_evolution(config, reference_root, init(reference_root))
    reference = load_state(reference_root)
    assert reference is not None
    children = [cid for cid in reference.instance_scores if cid != "g0-s0"]
    assert len(children) == 4

    root = tmp_path / "run"
    base_dir = init(root)
    mutations.clear()
    interrupt["armed"] = True
    with pytest.raises(KeyboardInterrupt, match="restart"):
        evolution.run_evolution(config, root, base_dir)

    state = load_state(root)
    assert state is not None
    assert state.completed_generation == 0
    assert sorted(mutations) == sorted(children)
    # Every selected child was receipted before validation, in sampled order.
    pending = list(state.pending_validation)
    first = next(cid for cid in state.frontier if cid != "g0-s0")
    order = [first, *pending]
    assert sorted(order) == sorted(children)
    assert [set(state.pending_validation[cid]["results"]) for cid in pending] == [
        {"stage"}, set(), set(),
    ]
    shas = {cid: git(base_dir / "worktrees" / cid, "rev-parse", "HEAD") for cid in order}

    interrupt["armed"] = False
    mutations.clear()
    evaluations.clear()
    with patch.object(evolution, "remove_worktree", wraps=evolution.remove_worktree) as remove:
        evolution.run_evolution(config, root, base_dir)

    remove.assert_not_called()
    assert mutations == []
    assert evaluations == [
        (order[1], "val", 165),
        (order[2], "val", 45), (order[2], "val", 165),
        (order[3], "val", 45), (order[3], "val", 165),
    ]
    assert {cid: git(base_dir / "worktrees" / cid, "rev-parse", "HEAD") for cid in order} == shas
    final = load_state(root)
    assert final is not None
    assert final.generation == final.completed_generation == 1
    assert final.pending_validation == {}
    assert final.frontier == reference.frontier
    assert final.instance_scores == reference.instance_scores
    assert final.budget.evaluations == reference.budget.evaluations


# ---------------------------------------------------------------------------
# test_resume_skips_missing_worktrees
# ---------------------------------------------------------------------------


def test_resume_skips_missing_worktrees(tmp_path: Path, capsys) -> None:
    """The resume command drops frontier candidates whose worktrees no longer exist."""
    from click.testing import CliRunner
    from helix.cli import cli

    project_root = tmp_path / "proj"
    project_root.mkdir()
    helix_dir = project_root / ".helix"
    helix_dir.mkdir()
    (helix_dir / "worktrees").mkdir()

    # Create a helix.toml so the CLI can load config
    (project_root / "helix.toml").write_text(
        'objective = "test"\n\n[evaluator]\ncommand = "echo 1"\n'
    )

    # Create state with two candidates: g0-s0 (worktree present) and g1-m1 (worktree missing)
    existing_id = "g0-s0"
    missing_id = "g1-m1"
    wt_existing = helix_dir / "worktrees" / existing_id
    wt_existing.mkdir(parents=True)

    state = make_state(generation=1, frontier=[existing_id, missing_id])
    save_state(state, project_root)

    # Patch run_evolution so we don't actually try to evolve
    # (imported locally in the resume() function, so patch it at the source module)
    with patch("helix.evolution.run_evolution"):
        runner = CliRunner()
        result = runner.invoke(cli, ["resume", "--dir", str(project_root)])

    # The missing worktree warning should appear
    assert missing_id in result.output, (
        f"Expected warning about missing worktree {missing_id!r} in output:\n{result.output}"
    )

    # State should have been updated to drop the missing candidate
    updated_state = load_state(project_root)
    assert updated_state is not None
    assert missing_id not in updated_state.frontier, (
        f"Missing candidate {missing_id!r} should have been removed from frontier"
    )
    assert existing_id in updated_state.frontier, (
        f"Existing candidate {existing_id!r} should still be in frontier"
    )


def test_resume_keyboard_interrupt_preserves_state_and_prints_clean_hint(tmp_path: Path) -> None:
    """CLI resume should exit cleanly on Ctrl+C and guide the user toward resume/clean."""
    from click.testing import CliRunner
    from helix.cli import cli

    project_root = tmp_path / "proj"
    project_root.mkdir()
    helix_dir = project_root / ".helix"
    helix_dir.mkdir()
    (helix_dir / "worktrees").mkdir()
    (project_root / "helix.toml").write_text(
        'objective = "test"\n\n[evaluator]\ncommand = "echo 1"\n'
    )
    save_state(make_state(generation=1, frontier=[]), project_root)

    with patch("helix.evolution.run_evolution", side_effect=KeyboardInterrupt):
        runner = CliRunner()
        result = runner.invoke(cli, ["resume", "--dir", str(project_root)])

    assert result.exit_code == 130, result.output
    assert "helix resume" in result.output.lower(), result.output
    assert "helix clean" in result.output.lower(), result.output


def test_resume_rejects_frontier_type_change() -> None:
    """A persisted frontier cannot be resumed under a different dimensionality."""
    from helix.config import EvolutionConfig, EvaluatorConfig, HelixConfig
    from helix.evolution import _resume_semantics, _validate_resume_semantics

    config = HelixConfig(
        objective="test",
        evaluator=EvaluatorConfig(command="echo 1"),
        evolution=EvolutionConfig(frontier_type="hybrid"),
    )
    state = make_state(frontier=[])
    state.frontier_type = "instance"
    state.resume_semantics = _resume_semantics(config)
    state.resume_semantics["evolution"]["frontier_type"] = "instance"

    with pytest.raises(ResumeIncompatibleError, match="frontier_type"):
        _validate_resume_semantics(state, config)


def test_resume_rejects_semantic_config_change() -> None:
    """Config edits that change optimization semantics must hard-fail resume."""
    from helix.config import EvolutionConfig, EvaluatorConfig, HelixConfig
    from helix.evolution import _resume_semantics, _validate_resume_semantics

    saved_config = HelixConfig(
        objective="test",
        evaluator=EvaluatorConfig(command="echo 1"),
        evolution=EvolutionConfig(frontier_type="hybrid", minibatch_size=3),
    )
    current_config = HelixConfig(
        objective="test",
        evaluator=EvaluatorConfig(command="echo 1"),
        evolution=EvolutionConfig(frontier_type="hybrid", minibatch_size=7),
    )
    state = make_state(frontier=[])
    state.frontier_type = "hybrid"
    state.resume_semantics = _resume_semantics(saved_config)

    with pytest.raises(ResumeIncompatibleError, match="minibatch_size"):
        _validate_resume_semantics(state, current_config)


def test_resume_of_a_pre_0_3_state_says_it_cannot_be_resumed() -> None:
    """A 0.2.x state pins evaluator.score_parser, which 0.3.0 removed: no
    config can match it, so the error must not say to restore the config."""
    from helix.config import EvaluatorConfig, HelixConfig
    from helix.evolution import _resume_semantics, _validate_resume_semantics

    config = HelixConfig(objective="test", evaluator=EvaluatorConfig(command="echo 1"))
    state = make_state(frontier=[])
    state.frontier_type = config.evolution.frontier_type
    state.resume_semantics = _resume_semantics(config)
    state.resume_semantics["evaluator"]["score_parser"] = "helix_result"

    with pytest.raises(ResumeIncompatibleError) as exc_info:
        _validate_resume_semantics(state, config)

    assert "before 0.3.0" in str(exc_info.value)
    assert "Restore the original config" not in (exc_info.value.suggestion or "")
    assert "helix clean" in (exc_info.value.suggestion or "")


def test_resume_allows_cache_toggle_without_semantic_rejection() -> None:
    """Cache toggles are handled by cache persistence, not semantic rejection."""
    from helix.config import EvolutionConfig, EvaluatorConfig, HelixConfig
    from helix.evolution import _resume_semantics, _validate_resume_semantics

    saved_config = HelixConfig(
        objective="test",
        evaluator=EvaluatorConfig(command="echo 1"),
        evolution=EvolutionConfig(frontier_type="hybrid", cache_evaluation=True),
    )
    current_config = HelixConfig(
        objective="test",
        evaluator=EvaluatorConfig(command="echo 1"),
        evolution=EvolutionConfig(frontier_type="hybrid", cache_evaluation=False),
    )
    state = make_state(frontier=[])
    state.frontier_type = "hybrid"
    state.resume_semantics = _resume_semantics(saved_config)

    _validate_resume_semantics(state, current_config)


def test_resume_rejects_evaluator_stdout_capture_change() -> None:
    """Toggling ``evaluator.include_stdout`` reinterprets parser input.

    GEPA Optimize Anything parity: any field that changes which bytes
    the score parser sees is hard-rejected on resume.  Saved scores
    were computed against one capture policy; a different policy can
    silently flip results without the user knowing.
    """
    from helix.config import EvaluatorConfig, EvolutionConfig, HelixConfig
    from helix.evolution import _resume_semantics, _validate_resume_semantics

    saved_config = HelixConfig(
        objective="test",
        evaluator=EvaluatorConfig(command="echo 1", include_stdout=True),
        evolution=EvolutionConfig(frontier_type="instance"),
    )
    current_config = HelixConfig(
        objective="test",
        evaluator=EvaluatorConfig(command="echo 1", include_stdout=False),
        evolution=EvolutionConfig(frontier_type="instance"),
    )
    state = make_state(frontier=[])
    state.frontier_type = "instance"
    state.resume_semantics = _resume_semantics(saved_config)

    with pytest.raises(ResumeIncompatibleError, match="include_stdout"):
        _validate_resume_semantics(state, current_config)


def test_resume_rejects_evaluator_sidecar_change() -> None:
    """Sidecar swap implies a different evaluator runtime entirely.

    Resuming under a different sidecar would compare scores produced
    by different evaluator binaries — the strict-equality stance GEPA
    gets implicitly by pickling its full config alongside state.
    """
    from helix.config import (
        EvaluatorConfig,
        EvaluatorSidecarConfig,
        EvolutionConfig,
        HelixConfig,
    )
    from helix.evolution import _resume_semantics, _validate_resume_semantics

    saved_config = HelixConfig(
        objective="test",
        evaluator=EvaluatorConfig(
            command="python /runner/eval.py",
            sidecar=EvaluatorSidecarConfig(
                image="my-eval:v1",
                command="python -m bench",
                endpoint="http://eval:8080/run",
            ),
        ),
        evolution=EvolutionConfig(frontier_type="instance"),
    )
    current_config = HelixConfig(
        objective="test",
        evaluator=EvaluatorConfig(
            command="python /runner/eval.py",
            sidecar=EvaluatorSidecarConfig(
                image="my-eval:v2",  # bumped image version
                command="python -m bench",
                endpoint="http://eval:8080/run",
            ),
        ),
        evolution=EvolutionConfig(frontier_type="instance"),
    )
    state = make_state(frontier=[])
    state.frontier_type = "instance"
    state.resume_semantics = _resume_semantics(saved_config)

    with pytest.raises(ResumeIncompatibleError, match="sidecar"):
        _validate_resume_semantics(state, current_config)


def test_resume_allows_agent_backend_change() -> None:
    """Mutation-backend swaps are intentionally NOT in resume_semantics.

    Changing ``agent.backend`` / ``model`` / ``effort`` affects only
    future proposals — saved frontier scores stay valid.  GEPA likewise
    treats the LM client as out-of-band of the persisted state.
    """
    from helix.config import (
        AgentConfig,
        EvaluatorConfig,
        EvolutionConfig,
        HelixConfig,
    )
    from helix.evolution import _resume_semantics, _validate_resume_semantics

    saved_config = HelixConfig(
        objective="test",
        evaluator=EvaluatorConfig(command="echo 1"),
        evolution=EvolutionConfig(frontier_type="instance"),
        agent=AgentConfig(backend="claude", model="sonnet"),
    )
    current_config = HelixConfig(
        objective="test",
        evaluator=EvaluatorConfig(command="echo 1"),
        evolution=EvolutionConfig(frontier_type="instance"),
        agent=AgentConfig(backend="codex", model="gpt-5"),
    )
    state = make_state(frontier=[])
    state.frontier_type = "instance"
    state.resume_semantics = _resume_semantics(saved_config)

    # Should not raise — agent.* lives outside the resume contract.
    _validate_resume_semantics(state, current_config)


def test_resume_legacy_state_with_empty_resume_semantics_does_not_raise() -> None:
    """Legacy states predating the resume_semantics guard short-circuit cleanly.

    The frontier_type attribute IS still checked (it has been persisted
    since v1) — only the broader semantic comparison short-circuits when
    ``resume_semantics`` is empty.
    """
    from helix.config import EvolutionConfig, EvaluatorConfig, HelixConfig
    from helix.evolution import _validate_resume_semantics

    config = HelixConfig(
        objective="test",
        evaluator=EvaluatorConfig(command="echo 1"),
        evolution=EvolutionConfig(frontier_type="instance", minibatch_size=11),
    )
    state = make_state(frontier=[])
    state.frontier_type = "instance"
    state.resume_semantics = {}  # legacy: no semantics persisted yet

    # Should not raise — the early-return path is the documented migration
    # behaviour for v0/v1 state.json payloads.
    _validate_resume_semantics(state, config)


def test_resume_rejection_preserves_persisted_eval_cache(tmp_path: Path) -> None:
    """A rejected resume must NOT delete the on-disk eval cache pickle.

    Regression guard: the ordering bug previously cleared
    ``.helix/eval_cache.pkl`` at startup whenever ``cache_evaluation`` was
    disabled, even if the run was about to be rejected by
    ``_validate_resume_semantics``.  After the fix, the pickle survives a
    rejected resume so the user can correct the config and resume with
    cache state intact.
    """
    from helix.config import (
        AgentConfig,
        DatasetConfig,
        EvolutionConfig,
        EvaluatorConfig,
        HelixConfig,
        WorktreeConfig,
    )
    from helix.eval_cache import EvaluationCache as MinibatchEvalCache
    from helix.evolution import _resume_semantics, run_evolution
    from helix.state import (
        BudgetState,
        EvolutionState,
        load_eval_cache,
        save_eval_cache,
        save_state,
    )

    project_root = tmp_path / "proj"
    project_root.mkdir()
    base_dir = project_root / ".helix"
    base_dir.mkdir()

    # Saved run: cache_evaluation was True, frontier_type=instance.
    saved_config = HelixConfig(
        objective="test",
        evaluator=EvaluatorConfig(command="echo 1"),
        evolution=EvolutionConfig(
            frontier_type="instance",
            cache_evaluation=True,
            max_generations=1,
        ),
        agent=AgentConfig(),
        dataset=DatasetConfig(),
        worktree=WorktreeConfig(),
    )
    state = EvolutionState(
        generation=0,
        frontier=[],
        instance_scores={},
        budget=BudgetState(),
        config_hash="cafef00d",
        frontier_type="instance",
        resume_semantics=_resume_semantics(saved_config),
    )
    save_state(state, project_root)

    # Persist a non-trivial eval cache.
    cache: MinibatchEvalCache[object, str] = MinibatchEvalCache[object, str]()
    cache.put({"prompt.md": "v1"}, "task_a", output="out-a", score=0.7)
    save_eval_cache(cache._cache, project_root)
    assert load_eval_cache(project_root) is not None

    # Resume with frontier_type=hybrid AND cache_evaluation=False — under the
    # old code the cache would be wiped at startup before the rejection.
    current_config = saved_config.model_copy(
        update={
            "evolution": saved_config.evolution.model_copy(
                update={"frontier_type": "hybrid", "cache_evaluation": False}
            )
        }
    )

    with pytest.raises(ResumeIncompatibleError, match="frontier_type"):
        run_evolution(current_config, project_root, base_dir)

    # The persisted cache MUST still be on disk so the user can correct
    # the config and resume without losing cache state.
    assert load_eval_cache(project_root) is not None, (
        "eval_cache.pkl must survive a rejected resume; the destructive "
        "clear_eval_cache() call should not run before validation."
    )


def test_resume_cli_emits_friendly_error_on_incompatible_config(tmp_path: Path) -> None:
    """`helix resume` should never surface a raw Python traceback.

    When ``_validate_resume_semantics`` raises ``ResumeIncompatibleError``
    the CLI catches it and routes through ``print_helix_error`` for a
    Rich-formatted panel + ``SystemExit(2)``.
    """
    from click.testing import CliRunner
    from helix.cli import cli
    from helix.exceptions import ResumeIncompatibleError

    project_root = tmp_path / "proj"
    project_root.mkdir()
    (project_root / "helix.toml").write_text(
        'objective = "test"\n\n[evaluator]\ncommand = "echo 1"\n'
    )

    incompat = ResumeIncompatibleError(
        "Cannot resume with a different evolution.frontier_type: "
        "saved='instance', current='hybrid'.",
        operation="resume",
        phase="validate_resume_semantics",
        suggestion="Restore the original config or run `helix clean`.",
    )

    with patch("helix.evolution.run_evolution", side_effect=incompat):
        runner = CliRunner()
        result = runner.invoke(cli, ["resume", "--dir", str(project_root)])

    assert result.exit_code == 2, (result.exit_code, result.output)
    # No traceback from a bare ValueError; the friendly panel is rendered
    # via ``print_helix_error``.
    assert "Traceback" not in result.output, result.output
    assert "frontier_type" in result.output, result.output


def test_evolve_success_prints_clean_hint(tmp_path: Path) -> None:
    """CLI evolve should remind the user that HELIX state/worktrees remain on disk."""
    from click.testing import CliRunner
    from helix.cli import cli

    project_root = tmp_path / "proj"
    project_root.mkdir()
    (project_root / "helix.toml").write_text(
        'objective = "test"\n\n[evaluator]\ncommand = "echo 1"\n'
    )

    with patch("helix.evolution.run_evolution", return_value=MagicMock()) as mock_evolve:
        runner = CliRunner()
        result = runner.invoke(cli, ["evolve", "--dir", str(project_root)])

    assert result.exit_code == 0, result.output
    assert "helix clean" in result.output.lower(), result.output

    # run_evolution should still have been called
    assert mock_evolve.called, "run_evolution should be called even after dropping worktrees"
