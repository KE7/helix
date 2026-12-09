"""HELIX evolution state persistence."""

from __future__ import annotations

import json
import os
import pickle
import tempfile
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TypedDict

from helix.population import FrontierType
from helix.sibling_history import normalize_history


# GEPA parity (rng-state-persist audit D1):
# GEPA declares ``_VALIDATION_SCHEMA_VERSION: ClassVar[int] = 6`` on
# ``GEPAState`` (``core/state.py``) and migrates older state dicts on load
# in ``GEPAState.load``.  HELIX previously had no schema version on
# ``state.json``; subsequent bumps mark explicit JSON-native schema
# additions (the unversioned predecessor is treated as v0; ``load_state``
# migrates by default-filling missing fields).
SCHEMA_VERSION: int = 4


class ValidationReceipt(TypedDict):
    """Immutable inputs to validation for one selected, committed mutation."""

    child_sha: str
    parent_id: str
    parent_hash: str
    sample: dict[str, Any]
    sample_hash: str
    context_hash: str
    summary: str | None
    train_score: float


class ValidationCheckpoint(TypedDict):
    """A receipt and the validation results completed since admission."""

    receipt: ValidationReceipt
    results: dict[str, dict[str, Any]]


@dataclass
class BudgetState:
    """Tracks resource consumption during evolution.

    Counts metric calls. Dataset/minibatch paths add the number of uncached
    examples evaluated; single-task/no-example paths add 0/1
    (cached=0, uncached evaluator call=1 because no per-example ids exist).
    """
    evaluations: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0


class EvaluationCache:
    """Simple evaluation cache keyed by (candidate_content_key, split).

    GEPA parity: avoids re-evaluating identical candidate content.  GEPA uses
    ``(candidate_hash, example_id)``; HELIX's no-example/single-task path has
    no example ids, so it uses the content key plus split.
    """

    def __init__(self) -> None:
        self._cache: dict[tuple[str, str], dict[str, Any]] = {}

    def get(self, candidate_key: str, split: str) -> dict[str, Any] | None:
        """Return cached result dict or None."""
        return self._cache.get((candidate_key, split))

    def put(self, candidate_key: str, split: str, result_dict: dict[str, Any]) -> None:
        """Store a result in the cache."""
        self._cache[(candidate_key, split)] = result_dict

    def __len__(self) -> int:
        return len(self._cache)


@dataclass
class EvolutionState:
    """Persistent state for the HELIX evolution run.

    Tracks current generation, Pareto frontier, scores, budgets, and
    operation counters. Serialized to .helix/state.json for resumption.
    """
    generation: int
    frontier: list[str]
    instance_scores: dict[str, Any]  # dict[str, dict[str, float]] — candidate_id -> instance -> score
    budget: BudgetState
    config_hash: str
    mutation_counter: int = 0
    merge_counter: int = 0
    # Total merge invocations across the entire run (GEPA: lifetime cap).
    total_merge_invocations: int = 0
    # GEPA parity (Fix 12): track attempted merge pairs to avoid re-attempting.
    # Each entry is [cid_i, cid_j] sorted lexicographically.  Kept for
    # backward-compat with existing state files; the within-propose retry
    # filter in ``lineage.find_merge_triplet`` reads this set to short-
    # circuit already-seen pairs (merge-pairing audit B2).
    merge_attempted_pairs: list[list[str]] = field(default_factory=list)
    # GEPA parity (merge-pairing audit C1):
    # mirrors GEPA ``merges_performed[1]`` at
    # gepa/proposer/merge.py::sample_and_attempt_merge_programs_by_common_predictors.
    # Each entry is [cid_i, cid_j, desc_hash] with cid_i <= cid_j
    # lexicographically and desc_hash = post-snapshot git SHA of the
    # merged worktree.  Blocks only the *same* (pair, output) triplet,
    # so the same pair can retry if a different ancestor/ordering yields
    # a different merged output.
    merge_description_triplets: list[list[str]] = field(default_factory=list)
    # GEPA parity (§5.1 minibatch integration): monotonic proposal counter.
    # Starts at -1 and is bumped to 0 before the first minibatch sample.
    # Mirrors GEPA ``state.i`` in core/state.py.
    i: int = -1
    # GEPA parity (rng-state-persist audit C/§3): per-program discovery budget.
    # GEPA tracks ``num_metric_calls_by_discovery: list[int]`` indexed by
    # program_idx, appended to in ``GEPAState.update_state_with_new_program``
    # (``core/state.py``).  HELIX uses candidate_id strings, so the dict
    # keys by id and stores the value of ``state.budget.evaluations`` at the
    # moment the candidate was added to the frontier.  Empty by default;
    # populated at every accept site (seed, mutation, merge) in evolution.py.
    num_metric_calls_by_discovery: dict[str, int] = field(default_factory=dict)
    # Active Pareto-front snapshot for the selected ``frontier_type``.
    # ``frontier`` remains HELIX's append-only candidate id list; this
    # separate JSON-native field makes the retained fronts visible without
    # conflating them with all evaluated candidates.
    active_frontier: dict[str, list[str]] = field(default_factory=dict)
    # Persisted ``evolution.frontier_type`` (GEPA ``FrontierType`` parity
    # — ``gepa/core/state.py``).  Captured at evolve-time so
    # read-only CLI commands (``helix frontier``, ``helix best``,
    # ``helix log``) display the frontier with the SAME dimensionality
    # the evolution run actually used — regardless of what
    # ``helix.toml`` currently says.  Legacy states without the field
    # fall back to ``"instance"`` (HELIX's historical single-axis
    # default) in ``load_state``.
    frontier_type: FrontierType = "instance"
    # Resume compatibility metadata for settings that affect optimization
    # semantics.  This is intentionally a small JSON-native dict rather than
    # a GEPA-style single pickled artifact: HELIX still persists worktrees,
    # evaluations, lineage, and state as separate artifacts.
    resume_semantics: dict[str, Any] = field(default_factory=dict)
    # Children already proposed from each parent, keyed by parent candidate id
    # — what the mutating agent is shown when that parent is sampled again.
    # Written only when ``evolution.sibling_history`` is on; every child a
    # parent produces is kept, with no cap.  See ``helix.sibling_history``
    # for the entry shape.
    sibling_history: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    # GEPA parity (rng-state-persist audit D1): persisted schema version.
    # Mirrors GEPA's ``validation_schema_version`` field, stamped from the
    # ``GEPAState._VALIDATION_SCHEMA_VERSION`` class-var (``core/state.py``).
    # Bumped when the serialized schema changes; ``load_state`` migrates
    # older payloads by supplying defaults for any missing fields.
    schema_version: int = SCHEMA_VERSION
    # While validation is pending, generation is the active generation.
    completed_generation: int | None = None
    pending_validation: dict[str, ValidationCheckpoint] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.completed_generation is None:
            self.completed_generation = self.generation


_STATE_FILENAME = "state.json"
_STATE_DIR = ".helix"
# GEPA parity (rng-state-persist audit C1): companion pickle for the
# per-(candidate_hash, example_id) eval cache.  ``GEPAState.save`` pickles
# the whole state object, which round-trips its tuple-keyed
# ``EvaluationCache._cache`` for free (``core/state.py``).  HELIX persists
# state as JSON, which cannot encode tuple keys, so the cache lives in a
# sibling pickle alongside ``state.json``.  Loaded conditionally on
# ``config.evolution.cache_evaluation``.
_EVAL_CACHE_FILENAME = "eval_cache.pkl"


def _state_path(base_dir: Path) -> Path:
    return base_dir / _STATE_DIR / _STATE_FILENAME


def _eval_cache_path(base_dir: Path) -> Path:
    return base_dir / _STATE_DIR / _EVAL_CACHE_FILENAME


def save_state(state: EvolutionState, base_dir: Path) -> None:
    """Atomically write the evolution state to .helix/state.json."""
    target = _state_path(base_dir)
    target.parent.mkdir(parents=True, exist_ok=True)

    data = {
        # GEPA parity (rng-state-persist audit D1): schema_version is written
        # FIRST so a stripped/legacy state.json without it loads as v0 and
        # triggers the migration branch in ``load_state``.
        "schema_version": SCHEMA_VERSION,
        "generation": state.generation,
        "completed_generation": state.completed_generation,
        "pending_validation": state.pending_validation,
        "frontier": state.frontier,
        "instance_scores": state.instance_scores,
        "budget": asdict(state.budget),
        "config_hash": state.config_hash,
        "mutation_counter": state.mutation_counter,
        "merge_counter": state.merge_counter,
        "total_merge_invocations": state.total_merge_invocations,
        "merge_attempted_pairs": state.merge_attempted_pairs,
        "merge_description_triplets": state.merge_description_triplets,
        "i": state.i,
        "num_metric_calls_by_discovery": state.num_metric_calls_by_discovery,
        "active_frontier": state.active_frontier,
        "frontier_type": state.frontier_type,
        "resume_semantics": state.resume_semantics,
        "sibling_history": state.sibling_history,
    }

    # Atomic write: write to tmp file in same directory, then rename
    fd, tmp_path = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_path, target)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def load_state(base_dir: Path) -> EvolutionState | None:
    """Load evolution state from .helix/state.json, or return None if absent."""
    target = _state_path(base_dir)
    if not target.exists():
        return None

    with open(target) as f:
        data = json.load(f)

    # GEPA parity (rng-state-persist audit D1): migrate older payloads.
    # GEPA's analogue is ``GEPAState._upgrade_state_dict`` (``core/state.py``):
    # supply defaults for any missing fields, then bump the version stamp.
    # HELIX treats a missing ``schema_version`` as v0 (the unversioned
    # predecessor) and falls through into the same default-fill path.
    version = data.get("schema_version", 0)
    if version > SCHEMA_VERSION:
        raise ValueError(
            f"state.json schema_version {version} is newer than supported "
            f"version {SCHEMA_VERSION}; upgrade HELIX or use a different run dir."
        )

    budget_data = data.get("budget", {})
    budget = BudgetState(
        evaluations=budget_data.get("evaluations", 0),
        input_tokens=budget_data.get("input_tokens", 0),
        output_tokens=budget_data.get("output_tokens", 0),
        cached_input_tokens=budget_data.get("cached_input_tokens", 0),
        cache_creation_input_tokens=budget_data.get("cache_creation_input_tokens", 0),
        cache_read_input_tokens=budget_data.get("cache_read_input_tokens", 0),
        reasoning_tokens=budget_data.get("reasoning_tokens", 0),
        cost_usd=budget_data.get("cost_usd", 0.0),
    )

    # Migrate legacy frontier_type: default to "instance" (HELIX's
    # historical single-axis behaviour) for states written before the
    # field existed.  Narrow the str → FrontierType via a whitelist so
    # a corrupted state.json can't produce an invalid literal.
    raw_frontier_type = data.get("frontier_type", "instance")
    frontier_type: FrontierType = (
        raw_frontier_type
        if raw_frontier_type in ("instance", "objective", "hybrid", "cartesian")
        else "instance"
    )

    return EvolutionState(
        generation=data["generation"],
        frontier=data["frontier"],
        instance_scores=data.get("instance_scores", {}),
        budget=budget,
        config_hash=data["config_hash"],
        mutation_counter=data.get("mutation_counter", 0),
        merge_counter=data.get("merge_counter", 0),
        total_merge_invocations=data.get("total_merge_invocations", 0),
        merge_attempted_pairs=data.get("merge_attempted_pairs", []),
        merge_description_triplets=data.get("merge_description_triplets", []),
        i=data.get("i", -1),
        num_metric_calls_by_discovery=data.get("num_metric_calls_by_discovery", {}),
        active_frontier=data.get("active_frontier", {}),
        frontier_type=frontier_type,
        resume_semantics=data.get("resume_semantics", {}),
        # Absent before v3, and hand-editable like the rest of state.json, so
        # the shape is re-derived rather than trusted.
        sibling_history=normalize_history(data.get("sibling_history")),
        schema_version=SCHEMA_VERSION,
        completed_generation=data.get("completed_generation"),
        pending_validation=data.get("pending_validation", {}),
    )


def save_eval_cache(cache_dict: dict[Any, Any], base_dir: Path) -> None:
    """Atomically pickle the per-(candidate, example) eval cache.

    GEPA parity (rng-state-persist audit C1): mirrors the cache-survival
    behaviour of ``GEPAState.save`` (``core/state.py``).  HELIX uses JSON
    for ``state.json`` (which cannot round-trip tuple keys), so the
    cache is written to a sibling pickle.  Caller should pass
    ``MinibatchEvalCache._cache`` directly.  No-op semantics for an empty
    cache: the file is still written so that resume can reliably distinguish
    "cache disabled in last run" from "cache enabled but empty".
    """
    target = _eval_cache_path(base_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            pickle.dump(cache_dict, f)
        os.replace(tmp_path, target)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def load_eval_cache(base_dir: Path) -> dict[Any, Any] | None:
    """Load the per-(candidate, example) eval cache, or None if absent.

    GEPA parity (rng-state-persist audit C1): mirrors the cache-restore
    behaviour of ``GEPAState.load`` (``core/state.py``).  Returns the raw
    dict so the caller can install it on a freshly constructed cache
    instance (the caller decides whether caching is enabled — see
    ``initialize_gepa_state`` (``core/state.py``) for the equivalent gating).
    """
    target = _eval_cache_path(base_dir)
    if not target.exists():
        return None
    try:
        with open(target, "rb") as f:
            loaded = pickle.load(f)
    except Exception as exc:
        _quarantine_corrupt_cache(target, reason="unreadable")
        warnings.warn(
            f"Ignoring unreadable eval cache: {type(exc).__name__}: {exc}. "
            f"A diagnostic copy was retained alongside it.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    if not isinstance(loaded, dict):
        _quarantine_corrupt_cache(target, reason="non-dict")
        warnings.warn(
            f"Ignoring eval cache: expected dict, got "
            f"{type(loaded).__name__}. A diagnostic copy was retained "
            f"alongside it.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    return loaded


def _quarantine_corrupt_cache(target: Path, *, reason: str) -> Path:
    """Move a corrupt eval cache file aside so the next save doesn't overwrite it.

    Returns the destination path (or the original if rename failed — in which
    case the file is left in place; the caller's warning will still surface
    the underlying error).  We use a unique timestamped suffix so repeated
    failed loads don't collide.
    """
    suffix = f".corrupt-{reason}-{int(time.time() * 1000)}"
    dest = target.with_name(target.name + suffix)
    try:
        os.replace(target, dest)
        return dest
    except OSError:
        # Best-effort: if we can't rename (e.g. cross-device, perms), leave
        # the file in place.  The save path uses ``os.replace`` to overwrite
        # atomically, so a future successful save still wins.
        return target


def clear_eval_cache(base_dir: Path) -> None:
    """Remove the persisted per-example eval cache if present.

    Used by ``run_evolution`` when ``cache_evaluation`` is disabled to make
    sure a stale pickle from a prior cache-enabled run does not get
    revived later.  Idempotent: a missing target is a no-op.
    """
    target = _eval_cache_path(base_dir)
    try:
        target.unlink()
    except FileNotFoundError:
        return
