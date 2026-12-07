"""HELIX configuration models using Pydantic v2."""

from __future__ import annotations

import json
import math
import os
import re
import sys
import tomllib
import warnings
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from helix.backends import (
    BackendName,
    EFFORT_AWARE_BACKENDS,
    EFFORT_VALID_VALUES,
    NO_WEB_BACKENDS,
    backend_display_name,
)
from helix.lines import split_lf_lines
from helix.sibling_history import MAX_SUMMARY_WORDS


def _load_dotenv_file(path: Path) -> None:
    """Load simple KEY=VALUE dotenv entries into os.environ if unset."""
    if not path.exists() or not path.is_file():
        return
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        if "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        if not key or key in os.environ:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            # Quoted value: keep contents verbatim (preserve embedded ``#``,
            # whitespace, ``=`` etc.) and only strip the surrounding quotes.
            value = value[1:-1]
        else:
            # Unquoted value: strip a trailing inline comment introduced by
            # ``#`` preceded by whitespace (matches POSIX-shell semantics for
            # ``.env`` files used by foreman, dotenv, docker-compose, etc.).
            for i, ch in enumerate(value):
                if ch == "#" and (i == 0 or value[i - 1].isspace()):
                    value = value[:i].rstrip()
                    break
        os.environ[key] = value


# Docker object names (networks, volumes): an alphanumeric first character,
# then alphanumerics, ``_``, ``.`` or ``-``.  Anything else would reach the
# ``docker run`` argv as a malformed or option-like token.
_DOCKER_OBJECT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def _require_docker_object_name(field: str, value: str) -> None:
    if not _DOCKER_OBJECT_NAME_RE.fullmatch(value):
        raise ValueError(
            f"{field} must be a Docker object name (letters, digits, '_', '.', "
            f"'-', starting with a letter or digit); got {value!r}"
        )


class EvaluatorSidecarConfig(BaseModel):
    """Warm private evaluator service for Docker-sandboxed runs."""

    model_config = ConfigDict(extra="forbid")

    image: str
    command: str
    endpoint: str
    runner_image: str | None = None
    healthcheck_command: str | None = None
    startup_timeout_seconds: int = 60
    internal_network: bool = True

    @property
    def resolved_runner_image(self) -> str:
        return self.runner_image or self.image


class EvaluatorConfig(BaseModel):
    """Configuration for candidate evaluation.

    Defines how candidates are evaluated via shell commands and how
    their results are parsed into scores.

    HELIX reads a list of per-example ``[score, side_info]`` pairs from
    evaluator output (GEPA ``optimize_anything`` evaluator parity).  For
    the minibatch-gate at :func:`helix.evolution._minibatch_gate_accept` the
    **per-id keys** in ``instance_scores`` matter: the gate looks up
    ``instance_scores[eid]`` where ``eid`` is whatever HELIX wrote to
    ``helix_batch.json`` pre-invocation.  HELIX owns the id-keying so the
    evaluator never types a HELIX-internal id.

    ``helix_result`` is the only parser that populates the new
    :attr:`helix.population.EvalResult.per_example_side_info` and
    :attr:`~helix.population.EvalResult.objective_scores` fields: the
    former from ``side_info_i`` verbatim (reflection), the latter from
    the reserved ``side_info_i["scores"]`` sub-dict (multi-axis Pareto
    frontier — see :attr:`EvolutionConfig.frontier_type`).

    The ``helix_result`` parser is the only supported parser. Evaluators emit one
    ``[score, side_info]`` pair per id in ``helix_batch.json``; HELIX owns
    id-keying, aggregate scores, per-example diagnostics, and objective-score
    harvesting from ``side_info["scores"]``.
    """

    model_config = ConfigDict(extra="forbid")

    command: str
    include_stdout: bool = True
    include_stderr: bool = True
    extra_commands: list[str] = Field(default_factory=list)
    sidecar: EvaluatorSidecarConfig | None = None
    protected_files: list[str] = Field(
        default_factory=list,
        description=(
            "Additional repo-relative files that must remain immutable across "
            "mutations/merges (e.g. evaluator helpers, goldens)."
        ),
    )

    def model_post_init(self, __context: object) -> None:
        # Rejected here, not only at run_evolution's preflight, so an empty
        # helix.toml value or `--evaluator ""` fails before .helix/ is created.
        if not self.command.strip():
            raise ValueError("evaluator.command must be non-empty")


class DatasetConfig(BaseModel):
    """Dataset cardinality for HELIX's minibatch sampler.

    HELIX evaluates candidates via shell commands (evaluator.command),
    not per-example function calls like GEPA.  This section therefore
    only carries the *cardinality* of the train and val splits; the
    evaluator owns the actual dataset.  Architecture A (example-id
    handoff): HELIX samples example ids — the stringified indices
    ``range(train_size)`` — and writes them to
    ``{worktree}/helix_batch.json``; the evaluator reads that file (from
    its cwd) and filters its own loaded dataset by those ids.  Ids are
    opaque at the HELIX/evaluator boundary: evaluators are responsible for
    any interpretation (e.g. casting ``"7"`` back to ``int`` for
    positional indexing).

    Named ids such as ``"group_alpha__case_3"``, which the stratified
    sampler groups on ``evolution.group_key_separator``, come only from
    :class:`SeedlessConfig` ``train_path`` / ``val_path`` directories (file
    stems), which HELIX reads for ids even with seedless mode off.  A
    configured ``train_path`` wins over ``train_size``; ``val_size`` wins
    over ``val_path`` (see ``helix.evolution._full_val_example_ids``).
    """

    model_config = ConfigDict(extra="forbid")

    train_size: int | None = Field(
        default=None,
        description=(
            "If set, HELIX will use an EpochShuffledBatchSampler over "
            "range(train_size) for the minibatch acceptance test. "
            "Use this when the evaluator loads its own dataset and HELIX "
            "only needs to know the cardinality."
        ),
    )
    val_size: int | None = Field(
        default=None,
        description=(
            "Cardinality of the validation split.  If set, the full "
            "valset evaluation writes range(val_size) to "
            "{worktree}/helix_batch.json.  If unset (and seedless.val_path "
            "is unset too), validation uses the training ids, as GEPA does "
            "when no valset is given."
        ),
    )

    def model_post_init(self, __context: object) -> None:  # noqa: D401
        if self.train_size is not None and self.train_size < 0:
            raise ValueError(f"dataset.train_size must be >= 0 (got {self.train_size})")
        if self.val_size is not None and self.val_size < 0:
            raise ValueError(f"dataset.val_size must be >= 0 (got {self.val_size})")


class SeedlessConfig(BaseModel):
    """Seedless-mode configuration for HELIX.

    Seedless mode generates the initial candidate from the objective via
    a single LLM call instead of starting from the current working tree.

    ``train_path`` / ``val_path`` do two jobs.  Whatever ``enabled`` is,
    ``run_evolution`` reads the train and val instance ids from them
    (``helix.evolution.HelixDataLoader``: sorted file stems for a directory
    of ``*.json`` files, stringified indices for a JSON array or JSONL
    file; ``val_path`` unset reuses the train ids).  With seedless mode on,
    they are also GEPA-parity prompt grounding for seed generation:

    - **single-task / no-example mode** (default): ``train_path`` absent /
      ``None`` — no ``## Sample Inputs`` section is added to the seed prompt.
      Matches GEPA O.A. Single-Task Search
      ``optimize_anything(dataset=None, valset=None)``.
    - **multi-task / generalization mode**: ``train_path`` points to a training
      dataset file (JSON array or JSONL) or a directory of JSON files.  The
      first 3 items are read and serialised as string representations, then
      included in the ``## Sample Inputs`` section of the seed prompt — exactly
      mirroring GEPA's ``_build_seed_generation_prompt(dataset=dataset[:3])``.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=False,
        description=(
            "When True, bootstrap an empty worktree and generate the "
            "initial candidate via a single LLM invocation."
        ),
    )
    train_path: Path | None = Field(
        default=None,
        description=(
            "Optional training dataset: a JSON array file, a JSONL file, or "
            "a directory of JSON files.  HELIX reads the train instance ids "
            "from it even with seedless mode off (file stems for a directory, "
            "indices otherwise); in seedless mode its first 3 items also "
            "ground the seed prompt.  None → no Sample Inputs section, and "
            "train ids come from dataset.train_size if set."
        ),
    )
    val_path: Path | None = Field(
        default=None,
        description=(
            "Optional validation dataset path, same layouts as train_path. "
            "HELIX reads the val instance ids from it even with seedless "
            "mode off, unless dataset.val_size is set.  When None, "
            "validation reuses the train_path ids (see also "
            ":attr:`effective_val_path`)."
        ),
    )

    @property
    def effective_val_path(self) -> Path | None:
        return self.val_path if self.val_path is not None else self.train_path


def load_dataset_examples(train_path: Path, max_examples: int = 3) -> list[str]:
    """Load up to *max_examples* string representations from a training dataset.

    Mirrors GEPA's ``dataset[:3]`` slice used in
    ``_build_seed_generation_prompt``.  Supports three layouts:

    - **JSON array file** (``*.json``): parsed as a list; first *max_examples*
      items serialised with :func:`json.dumps`.
    - **JSONL file** (``*.jsonl`` or any extension): each non-blank line parsed
      as a JSON object; first *max_examples* lines used.
    - **Directory**: each ``*.json`` file is one instance (sorted by name);
      first *max_examples* files parsed and serialised.

    Parameters
    ----------
    train_path:
        Path to a JSON array file, JSONL file, or directory of JSON files.
    max_examples:
        Maximum number of examples to return (default 3, matching GEPA).

    Returns
    -------
    list[str]
        String representations of the loaded examples, ready for inclusion in
        the seed-generation prompt.

    Raises
    ------
    ValueError
        If *train_path* does not exist or cannot be parsed.
    """
    if not train_path.exists():
        raise ValueError(f"train_path does not exist: {train_path}")

    items: list[Any] = []

    if train_path.is_dir():
        # Directory of JSON files — one instance per file, sorted by name.
        json_files = sorted(train_path.glob("*.json"))
        for p in json_files[:max_examples]:
            items.append(json.loads(p.read_text()))
    else:
        raw = train_path.read_text().strip()
        # Try JSON array first.
        if raw.startswith("["):
            data = json.loads(raw)
            if isinstance(data, list):
                items = data[:max_examples]
            else:
                raise ValueError(
                    f"train_path JSON file does not contain a top-level array: {train_path}"
                )
        else:
            # Treat as JSONL — one JSON object per non-blank line.
            for line in split_lf_lines(raw):
                line = line.strip()
                if line:
                    items.append(json.loads(line))
                if len(items) >= max_examples:
                    break

    return [
        json.dumps(item, ensure_ascii=False) if not isinstance(item, str) else item
        for item in items
    ]


class EvolutionConfig(BaseModel):
    """Configuration for the evolution process.

    Controls generation count, frontier management, termination caps,
    and parallel proposal settings.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    # Generation cap, at least 1.  GEPA has no generation cap (its stop is
    # `max_metric_calls`); HELIX keeps a required one for simplicity.
    max_generations: int = 10
    perfect_score_threshold: float | None = None
    # Evaluation budget cap. `-1` (default) disables the cap, so HELIX runs until
    # `max_generations` alone. Dataset/minibatch evaluations consume one unit
    # per uncached example; single-task/no-example evaluator calls consume 0/1
    # metric calls (cached=0, uncached=1 because no per-example ids exist).
    max_evaluations: int = -1
    # Score target that ends the run. `None` (default) disables it. Checked at
    # the start of every generation against the best mean validation score of
    # any accepted candidate; the run stops once that is >= this value (GEPA
    # parity: ScoreThresholdStopper in utils/stop_condition.py). Unlike
    # `perfect_score_threshold`, which only skips mutating a parent whose
    # minibatch is already perfect, this ends the run.
    stop_at_score: float | None = None
    # Merge is OFF by default (GEPA parity: merge = None in GEPAConfig).
    merge_enabled: bool = False
    # Total cap on merge invocations across the entire run (not per-gen).
    max_merge_invocations: int = 5
    # Minimum val-set overlap floor for merge candidates. Must be > 0
    # (GEPA parity: merge.py::MergeProposer.__init__ rejects val_overlap_floor <= 0).
    merge_val_overlap_floor: int = 5
    # Number of val ids sampled for merge acceptance. Default 5 matches
    # GEPA (merge.py::MergeProposer.select_eval_subsample_for_merged_program
    # num_subsample_ids=5). Must be >= 1.
    merge_subsample_size: int = 5
    # HELIX's own P: the number of parents sampled per iteration for
    # parallel mutation proposals. Upstream expresses the same idea via
    # its SamplingStrategy classes — see PxNSampling(p, n) in
    # src/gepa/strategies/proposal_sampling.py ("P parents x N mutations
    # each = P*N total tasks").
    num_parallel_proposals: int = Field(
        default=1,
        description=(
            "Number of concurrent mutation proposals per iteration (P). "
            "Upstream GEPA expresses the same idea through its "
            "PxNSampling(p, n) sampling strategy. See "
            "https://gepa-ai.github.io/gepa/blog/2026/07/30/parallel-proposals/ "
            "for the scaling analysis."
        ),
    )
    mutations_per_parent: int = Field(
        default=1,
        description=(
            "Number of children proposed per selected parent (N). Combined "
            "with num_parallel_proposals (P), one iteration proposes P*N "
            "children: P parents sampled with replacement, N mutations each. "
            "Each of the P*N tasks draws its own minibatch. Default 1 keeps "
            "the historical one-child-per-parent behaviour. Note that "
            "max_evaluations is checked between iterations, so raising P*N raises "
            "how far a single iteration can overshoot the cap. See "
            "https://gepa-ai.github.io/gepa/blog/2026/07/30/parallel-proposals/ "
            "for GEPA's scaling analysis."
        ),
    )
    proposal_selection: Literal[
        "all_improvements", "best_improvement", "top_k"
    ] = Field(
        default="all_improvements",
        description=(
            "Which of the proposals that clear the acceptance gate are "
            "promoted to full validation and the frontier. "
            "'all_improvements' (default): every proposal that improves on "
            "its parent. 'best_improvement': only the single largest "
            "improvement. 'top_k': the proposal_top_k largest improvements. "
            "Ties resolve to the earlier proposal in sampled order, so "
            "worker completion timing can never change the outcome."
        ),
    )
    proposal_top_k: int | None = Field(
        default=None,
        description=(
            "Number of proposals to promote under proposal_selection='top_k'. "
            "Required for that strategy and bounded by "
            "num_parallel_proposals * mutations_per_parent; rejected for the "
            "other strategies, where it would have no effect."
        ),
    )
    minibatch_size: int = Field(
        default=3,
        description=(
            "Number of training examples per reflective mutation. "
            "GEPA parity: ReflectionConfig.reflection_minibatch_size default."
        ),
    )
    max_workers: int = Field(
        default_factory=lambda: os.cpu_count() or 32,
        description=(
            "Caps how many proposal slots run concurrently; each slot's "
            "worker does that slot's parent eval and mutation. No effect "
            "with a single slot (no pool is created). Does not bound full "
            "validation, which runs sequentially afterward, or "
            "concurrency inside the evaluator."
        ),
    )
    cache_evaluation: bool = Field(
        default=False,
        description=(
            "Enable content-addressed evaluation caches. Defaults off, matching "
            "GEPA Optimize Anything's conservative cache_evaluation behavior."
        ),
    )
    acceptance_criterion: Literal["strict_improvement", "improvement_or_equal"] = Field(
        default="strict_improvement",
        description=(
            "Acceptance criterion for minibatch gate. "
            "GEPA parity: EngineConfig.acceptance_criterion."
        ),
    )
    val_stage_size: int | None = Field(
        default=None,
        description=(
            "Optional deterministic first-N validation stage that runs after "
            "the train minibatch gate and before full validation. A passing "
            "stage is composed with a later call for the remaining ids. Use "
            "only when per-id scores/objectives are independent of the id "
            "set; do not use with batch-relative scores, cross-example "
            "normalization, shared warm-up, or an aggregate metric used as "
            "an objective. Disabled when unset or 0."
        ),
    )
    retain_rejected_worktrees: bool = Field(
        default=False,
        description=(
            "Whether to keep every rejected candidate (its worktree, its "
            "helix/<id> ref and the agent transcript inside the worktree) "
            "for inspecting, running or re-scoring later. This covers every "
            "rejection: an evaluator-tamper reject, a child whose minibatch "
            "eval raised, the train minibatch gate, the validation-stage "
            "gate, a child dropped by proposal selection or as a duplicate, "
            "and a merge that is tampered, unchanged or scores below its "
            "parents. Either way its scores are recorded in "
            ".helix/attempts/. When disabled (the default), the worktree and "
            "its helix/<id> ref are removed and the candidate's contents "
            "become unrecoverable. Retaining costs one full candidate "
            "repository per rejection; run helix clean to reclaim them."
        ),
    )
    batch_sampler: Literal["epoch_shuffled", "stratified"] = Field(
        default="epoch_shuffled",
        description=(
            "Minibatch sampling strategy. "
            "'epoch_shuffled' (default): GEPA-parity EpochShuffledBatchSampler. "
            "'stratified': StratifiedBatchSampler guarantees each minibatch of "
            "size K touches K distinct groups, where the group key is derived "
            "from each instance id via 'evolution.group_key_separator'. Falls "
            "back to epoch_shuffled behaviour when fewer groups than "
            "minibatch_size are available."
        ),
    )
    num_sampled_groups: int | None = Field(
        default=None,
        description=(
            "Optional stratified sampler group count. When set with "
            "num_examples_per_group, each minibatch contains num_sampled_groups "
            "groups and num_examples_per_group examples from each selected group. "
            "Unset preserves the legacy stratified behavior of "
            "minibatch_size distinct groups with one example each."
        ),
    )
    num_examples_per_group: int | None = Field(
        default=None,
        description=(
            "Optional stratified sampler example count per sampled group. Must "
            "be set together with num_sampled_groups. The effective minibatch "
            "cardinality becomes num_sampled_groups * num_examples_per_group."
        ),
    )
    group_key_separator: str = Field(
        default="__",
        description=(
            "Separator used to derive a group key from each instance id for "
            "the stratified batch sampler: the id is split on this separator "
            "and the first part is taken as the group key (e.g. "
            "'group_alpha__case_3' -> 'group_alpha' when separator='__')."
        ),
    )
    frontier_type: Literal["instance", "objective", "hybrid", "cartesian"] = Field(
        default="instance",
        description=(
            "Pareto frontier dimensionality.  The four modes mirror GEPA's "
            "``FrontierType`` concept; HELIX defaults to ``\"instance\"``.\n\n"
            '- ``"instance"`` (default): one frontier key per example-id, '
            "built from the per-instance scores the built-in helix_result "
            "produces.  This is the only mode with no extra evaluator "
            "requirements.\n"
            '- ``"objective"``: one frontier key per objective-name, '
            "score = mean of that objective across the valset.\n"
            '- ``"hybrid"``: both instance and objective frontiers '
            "maintained; a candidate is retained if it survives on either.\n"
            '- ``"cartesian"``: one frontier key per (val_id, '
            "objective_name) pair.\n\n"
            "**Opting into a multi-axis mode.**  The three non-"
            '``"instance"`` modes need per-example objective scores, which '
            "only the ``helix_result`` score parser can supply: your "
            "evaluator must emit a ``[score, side_info]`` pair per example "
            'with a ``"scores"`` sub-dict mapping objective names to '
            'floats (e.g. ``[0.8, {"scores": {"speed": 0.9, "cost": '
            '0.2}}]``).  Selecting a multi-axis mode without objective '
            "scores emits a "
            "warning; hybrid continues on its instance axis, while "
            "objective/cartesian selection raises an actionable "
            ":class:`helix.population.MissingObjectiveScoresError`.\n\n"
            "The acceptance gate stays positional on ``scores_list`` "
            "regardless of ``frontier_type`` (GEPA's acceptance criteria "
            "in ``strategies/acceptance.py`` compare subsample score lists "
            "positionally); only the Pareto retention / parent-selection decision is "
            "multi-axis.  Non-``instance`` paths require ``helix_result`` "
            'to emit per-example ``side_info["scores"]`` dicts — without '
            "them the objective / cartesian frontiers raise instead of "
            "falling back to scalar semantics."
        ),
    )
    candidate_selection_strategy: Literal[
        "pareto", "current_best", "epsilon_greedy", "top_k_pareto"
    ] = Field(
        default="pareto",
        description=(
            "How to pick the parent candidate for each mutation proposal. "
            "The same four strategies GEPA provides in "
            "``gepa.strategies.candidate_selector`` (gepa-ai/gepa).\n\n"
            '- ``"pareto"`` (default): frequency-weighted draw over the '
            "dominated-stripped per-key Pareto frontier "
            "(``ParetoFrontier.select_parent``).\n"
            '- ``"current_best"``: deterministic argmax over each '
            "candidate's aggregate validation score; ties resolve to the "
            "earliest-discovered candidate.\n"
            '- ``"epsilon_greedy"``: with probability '
            "``candidate_selection_epsilon``, pick uniformly at random from "
            "the whole evaluated pool, not just the frontier; otherwise "
            'fall back to ``"current_best"``.\n'
            '- ``"top_k_pareto"``: restrict the Pareto frontier draw to the '
            "top ``candidate_selection_top_k`` candidates by score; falls "
            "back to a direct argmax when that restriction empties every "
            "frontier key."
        ),
    )
    candidate_selection_epsilon: float | None = Field(
        default=None,
        description=(
            "Random-exploration probability for "
            "``candidate_selection_strategy=\"epsilon_greedy\"``; must be "
            "in [0.0, 1.0]. Required for that strategy and rejected for the "
            "others, where it would have no effect. There is no default: "
            "the exploration rate is a search-budget decision and is stated "
            "per run. GEPA's ``EpsilonGreedyCandidateSelector`` uses 0.1."
        ),
    )
    candidate_selection_top_k: int | None = Field(
        default=None,
        description=(
            "Pool size for "
            "``candidate_selection_strategy=\"top_k_pareto\"``: only the "
            "top-K candidates by score are eligible for the Pareto "
            "frontier draw. Required for that strategy (must be >= 1) and "
            "rejected for the others, where it would have no effect. There "
            "is no default: K trades exploration against exploitation and "
            "is stated per run. GEPA's ``TopKParetoCandidateSelector`` "
            "uses 5."
        ),
    )
    sibling_history: bool = Field(
        default=False,
        description=(
            "Show the mutating agent the children already proposed from the "
            "parent it is mutating: each one's score, whether it was kept, and "
            "a short description of what it changed, written by a separate "
            "call that reads the mutation's diff.\n\n"
            "``false`` (the default) disables the feature outright: no history "
            "is rendered, no summary call is made, nothing is recorded, and "
            "the mutation prompt is identical to one built without it.\n\n"
            "Every child a parent produces is remembered in state, with no "
            "cap — a parent sampled many times is the case the feature exists "
            "for. How many reach the prompt is set separately by "
            "``sibling_history_max_entries``. The record is advisory: it is shown to the agent and never used "
            "to filter a proposal, because an approach that lost on one "
            "minibatch can win on another. Safe to switch on mid-run; a "
            "resume simply starts recording from the next child."
        ),
    )
    sibling_summary_max_words: int = Field(
        default=MAX_SUMMARY_WORDS,
        description=(
            "Word budget for each sibling summary. The same number is quoted "
            "to the summarising call and enforced when its answer is read back, "
            "so the request and the truncation cannot drift apart.\n\n"
            "Only consulted when ``sibling_history`` is on. Raising it makes "
            "each recorded attempt more informative and every later prompt that "
            "renders the history correspondingly longer — a parent with ten "
            "children carries ten of these, so the cost is per-parent, not "
            "per-summary."
        ),
    )
    sibling_history_max_entries: int | None = Field(
        default=None,
        description=(
            "Show the mutating agent only the most recent N children of its "
            "parent (a FIFO window). ``None`` (the default) shows every one.\n\n"
            "Only consulted when ``sibling_history`` is on. The window is "
            "applied when the prompt is built, so the full record stays in "
            "state and the prompt says how many earlier attempts were left "
            "out. Recency, not score, decides what is shown: recorded scores "
            "come from different evaluation stages and do not rank against "
            "each other."
        ),
    )

    def model_post_init(self, __context: object) -> None:
        # Checked here, not in run_evolution, so it is a config error (exit 2)
        # rather than a traceback from inside the run.
        if self.max_generations < 1:
            raise ValueError(
                "evolution.max_generations must be at least 1 "
                f"(got {self.max_generations}); use max_evaluations or "
                "stop_at_score to end a run earlier"
            )
        if self.stop_at_score is not None and not math.isfinite(self.stop_at_score):
            raise ValueError(
                "evolution.stop_at_score must be a finite number "
                f"(got {self.stop_at_score})"
            )
        if self.max_workers < 1:
            raise ValueError(
                f"evolution.max_workers must be >= 1 (got {self.max_workers})"
            )
        # A zero or negative P was accepted before P×N landed: it produced an
        # empty proposal batch every iteration, so the run burned through
        # max_generations without ever proposing a candidate.
        if self.num_parallel_proposals < 1:
            raise ValueError(
                "evolution.num_parallel_proposals must be >= 1 "
                f"(got {self.num_parallel_proposals})"
            )
        if self.mutations_per_parent < 1:
            raise ValueError(
                "evolution.mutations_per_parent must be >= 1 "
                f"(got {self.mutations_per_parent})"
            )
        # ``proposal_top_k`` is meaningful only for the strategy that reads
        # it; accepting it elsewhere would let a config claim a bound that
        # silently does nothing.
        _batch_size = self.num_parallel_proposals * self.mutations_per_parent
        if self.proposal_selection == "top_k":
            if self.proposal_top_k is None:
                raise ValueError(
                    "evolution.proposal_top_k is required when "
                    "evolution.proposal_selection='top_k'"
                )
            if not 1 <= self.proposal_top_k <= _batch_size:
                raise ValueError(
                    "evolution.proposal_top_k must be between 1 and "
                    "num_parallel_proposals * mutations_per_parent "
                    f"({_batch_size}) (got {self.proposal_top_k})"
                )
        elif self.proposal_top_k is not None:
            raise ValueError(
                "evolution.proposal_top_k is only valid when "
                "evolution.proposal_selection='top_k' (got "
                f"proposal_selection={self.proposal_selection!r})"
            )
        if self.sibling_summary_max_words < 1:
            raise ValueError(
                "evolution.sibling_summary_max_words must be >= 1 "
                f"(got {self.sibling_summary_max_words})"
            )
        if (
            self.sibling_history_max_entries is not None
            and self.sibling_history_max_entries < 1
        ):
            raise ValueError(
                "evolution.sibling_history_max_entries must be >= 1 or unset "
                f"(got {self.sibling_history_max_entries})"
            )
        if self.val_stage_size is not None and self.val_stage_size < 0:
            raise ValueError(
                f"evolution.val_stage_size must be >= 0 (got {self.val_stage_size})"
            )
        # GEPA parity (merge.py::MergeProposer.__init__): reject non-positive overlap floors.
        if self.merge_val_overlap_floor <= 0:
            raise ValueError(
                "evolution.merge_val_overlap_floor must be > 0 "
                f"(got {self.merge_val_overlap_floor})"
            )
        if self.merge_subsample_size < 1:
            raise ValueError(
                "evolution.merge_subsample_size must be >= 1 "
                f"(got {self.merge_subsample_size})"
            )
        # group_key_separator is only consumed by the stratified sampler;
        # validate it only on that path so default ('__') configs that use
        # the epoch_shuffled sampler aren't restricted unnecessarily.
        if self.batch_sampler == "stratified" and not self.group_key_separator:
            raise ValueError(
                "evolution.group_key_separator must be a non-empty string "
                "when evolution.batch_sampler='stratified' "
                f"(got {self.group_key_separator!r})"
            )
        if (self.num_sampled_groups is None) != (self.num_examples_per_group is None):
            raise ValueError(
                "evolution.num_sampled_groups and evolution.num_examples_per_group "
                "must be set together"
            )
        if self.candidate_selection_strategy == "epsilon_greedy":
            if self.candidate_selection_epsilon is None:
                raise ValueError(
                    "evolution.candidate_selection_epsilon is required when "
                    "evolution.candidate_selection_strategy='epsilon_greedy'"
                )
            if not 0.0 <= self.candidate_selection_epsilon <= 1.0:
                raise ValueError(
                    "evolution.candidate_selection_epsilon must be between "
                    "0.0 and 1.0 "
                    f"(got {self.candidate_selection_epsilon})"
                )
        elif self.candidate_selection_epsilon is not None:
            raise ValueError(
                "evolution.candidate_selection_epsilon is only valid when "
                "evolution.candidate_selection_strategy='epsilon_greedy' "
                "(got candidate_selection_strategy="
                f"{self.candidate_selection_strategy!r})"
            )
        if self.candidate_selection_strategy == "top_k_pareto":
            if self.candidate_selection_top_k is None:
                raise ValueError(
                    "evolution.candidate_selection_top_k is required when "
                    "evolution.candidate_selection_strategy='top_k_pareto'"
                )
            if self.candidate_selection_top_k < 1:
                raise ValueError(
                    "evolution.candidate_selection_top_k must be >= 1 "
                    f"(got {self.candidate_selection_top_k})"
                )
        elif self.candidate_selection_top_k is not None:
            raise ValueError(
                "evolution.candidate_selection_top_k is only valid when "
                "evolution.candidate_selection_strategy='top_k_pareto' "
                "(got candidate_selection_strategy="
                f"{self.candidate_selection_strategy!r})"
            )
        if self.num_sampled_groups is not None and self.batch_sampler != "stratified":
            raise ValueError(
                "evolution.num_sampled_groups and evolution.num_examples_per_group "
                "require evolution.batch_sampler='stratified'"
            )
        if self.num_sampled_groups is not None and self.num_sampled_groups < 1:
            raise ValueError(
                "evolution.num_sampled_groups must be >= 1 "
                f"(got {self.num_sampled_groups})"
            )
        if self.num_examples_per_group is not None and self.num_examples_per_group < 1:
            raise ValueError(
                "evolution.num_examples_per_group must be >= 1 "
                f"(got {self.num_examples_per_group})"
            )


class AgentConfig(BaseModel):
    """Configuration for the mutation backend integration."""

    model_config = ConfigDict(extra="forbid")

    backend: BackendName = "claude"
    model: str | None = None
    effort: str | None = None
    max_turns: int | None = None
    background: str | None = None
    # ``False`` turns off the backend's built-in web tools only.  User MCP
    # servers and plugins still load, and the shell can still reach the
    # network; a strict no-web guarantee is the sandbox's job.
    web_access: bool = True

    def model_post_init(self, __context: object) -> None:
        if not self.web_access and self.backend not in NO_WEB_BACKENDS:
            supported = ", ".join(sorted(NO_WEB_BACKENDS))
            raise ValueError(
                "agent.web_access = false is not supported for "
                f"backend={self.backend!r}: its CLI has no per-run switch for "
                f"it, and HELIX does not half-apply it (supported: {supported})"
            )


class SandboxConfig(BaseModel):
    """Configuration for OS-level subprocess isolation.

    When enabled, HELIX runs untrusted agent commands in a Docker container
    whose only project mount is a temporary copy of the candidate worktree.
    With ``evaluator`` also set, evaluator commands run the same way through
    ``[evaluator.sidecar]``; otherwise they run on the host.  Agent-side
    filesystem changes are synced back explicitly after the backend exits;
    evaluator-side changes are discarded.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    evaluator: bool = False
    backend: Literal["docker"] = "docker"
    image: str | None = None
    # ``bridge``, ``none``, ``host`` or the name of an existing Docker network
    # (for example an ``--internal`` network whose only route out is an
    # egress proxy).  Applies to agent containers and to evaluator containers
    # when no sidecar runtime supplies its private network.
    network: str = "bridge"
    cpus: float | None = None
    memory: str | None = None
    timeout_seconds: int | None = None
    pids_limit: int | None = 512
    add_host_gateway: bool = False
    extra_hosts: dict[str, str] = Field(default_factory=dict)
    skip_special_files: bool = True
    omit_from_agent: list[str] = Field(default_factory=list)
    # Docker volume mounted at ``/home/node`` in agent containers.  ``None``
    # uses the shared ``helix-auth-<backend>`` login volume.  A dedicated
    # volume keeps one run from seeing credentials, caches or leftovers that
    # other runs wrote to the shared volume.
    auth_volume: str | None = None
    # Every agent invocation's native CLI transcript is copied into the
    # candidate worktree under ``transcript_artifact_dir/<backend>/
    # <session_id>.jsonl`` and used for tool-call accounting: claude
    # (``claude_transcript_root``), codex (``~/.codex/sessions`` rollout),
    # cursor (``~/.cursor/projects/*/agent-transcripts``), agy
    # (``brain/<id>/.../transcript.jsonl`` plus ``<id>.full.jsonl``) and
    # opencode (this session's rows exported from ``opencode.db``) and pi
    # (``~/.pi/agent/sessions/*/*_<id>.jsonl``); see
    # ``helix.backends.BACKEND_TRANSCRIPT_SOURCES``.  Sandboxed runs read the
    # ``helix-auth-<backend>`` volume, whose session state is reset at the
    # start of every generation (``helix.backends.BACKEND_STATE_PATHS``), so
    # these copies are the only durable record of what the agent did.
    transcript_artifact_dir: str = ".helix_artifacts/backend_transcripts"
    claude_transcript_root: str = "/home/node/.claude/projects/-workspace"

    def model_post_init(self, __context: object) -> None:
        _require_docker_object_name("sandbox.network", self.network)
        if self.auth_volume is not None:
            _require_docker_object_name("sandbox.auth_volume", self.auth_volume)


class WorktreeConfig(BaseModel):
    """Configuration for git worktree management.

    Defines where candidate worktrees are created during evolution.
    """

    model_config = ConfigDict(extra="forbid")

    base_dir: str = ".helix/worktrees"
    # Deprecated: GEPA uses append-only population — dominated candidates are
    # filtered at selection time, never pruned from storage.  Kept for TOML
    # back-compat; the value is ignored at runtime.
    cleanup_dominated: bool = False


class HelixConfig(BaseModel):
    """Top-level HELIX configuration.

    Combines all configuration sections (objective, evaluator, dataset,
    evolution, agent, worktree) and validates compatibility constraints.
    """

    model_config = ConfigDict(extra="forbid")

    objective: str
    seed: str = "."
    rng_seed: int = 0  # GEPA parity: deterministic RNG for selection
    passthrough_env: list[str] = Field(
        default_factory=list,
        description=(
            "Environment variable names to pass through the env scrub into "
            "evaluator and agent subprocesses (e.g. "
            '["CUDA_VISIBLE_DEVICES", "MUJOCO_GL", "HF_HOME"]).'
        ),
    )
    env: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Fixed environment variable values to inject into evaluator and "
            "agent subprocesses after passthrough_env. Use this for repeatable "
            "run-local endpoints and non-secret defaults."
        ),
    )
    evaluator: EvaluatorConfig
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    seedless: SeedlessConfig = Field(default_factory=SeedlessConfig)
    evolution: EvolutionConfig = Field(default_factory=EvolutionConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    worktree: WorktreeConfig = Field(default_factory=WorktreeConfig)

    def model_post_init(self, __context: object) -> None:
        if self.seedless.enabled and not self.objective.strip():
            raise ValueError(
                "'objective' must be non-empty when seedless.enabled=True. "
                "The LLM needs the objective to generate an initial candidate."
            )
        if self.sandbox.enabled and self.sandbox.evaluator:
            if self.evaluator.sidecar is None:
                raise ValueError(
                    "Docker sandboxing requires [evaluator.sidecar] with image, "
                    "command, and endpoint."
                )
        _validate_agent_effort(self.agent)


def _validate_agent_effort(agent: AgentConfig) -> None:
    """Warn on ``agent.effort`` settings that the active backend ignores or rejects.

    Two cases are surfaced:

    1. **Backend ignores the field** (``cursor``):
       ``effort`` is silently dropped by ``helix.mutator`` because those CLIs
       don't expose an equivalent flag.  Without a warning, users assume the
       knob is taking effect.
    2. **Effort-aware backend, but unknown value** (e.g. ``claude`` with
       ``effort = "extreme"``): the subprocess will fail with an opaque error
       buried in stderr.  Surfacing the typo at config load gives a far
       clearer signal.

    Both cases are warnings (not errors) so users can override / try forward-
    compatible values; the underlying CLI remains the source of truth for
    what's actually accepted.
    """
    if agent.effort is None:
        return

    backend = agent.backend
    display = backend_display_name(backend)

    if backend not in EFFORT_AWARE_BACKENDS:
        aware = ", ".join(sorted(EFFORT_AWARE_BACKENDS))
        warnings.warn(
            (
                f"agent.effort={agent.effort!r} is set, but the {display!r} "
                f"backend does not propagate an effort/reasoning level; "
                f"the value will be silently ignored. Either remove the "
                f"setting or switch to an effort-aware backend ({aware})."
            ),
            UserWarning,
            stacklevel=2,
        )
        return

    valid = EFFORT_VALID_VALUES.get(backend)
    if valid is not None and agent.effort not in valid:
        known = ", ".join(sorted(valid))
        warnings.warn(
            (
                f"agent.effort={agent.effort!r} is not a recognized value "
                f"for the {display!r} backend (known values: {known}). The "
                f"value will still be passed through to the CLI, but you "
                f"may see an opaque subprocess error if it's a typo."
            ),
            UserWarning,
            stacklevel=2,
        )


def _deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Return *base* with *overrides* applied: dicts merge, anything else replaces."""
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(
    path: Path, overrides: dict[str, Any] | None = None
) -> HelixConfig:
    """Load a HelixConfig from a TOML file.

    Supports both flat format (``objective = "..."`` at root) and the
    ``[project]`` section format (fields are merged into the root).

    *overrides* is a nested dict shaped like the TOML (e.g.
    ``{"evolution": {"max_generations": 3}}``), deep-merged into the file
    before the one validation, so CLI flags get the same checks and error
    output as the file.  Any config error exits with status 2.
    """
    _load_dotenv_file(path.parent / ".env")
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        print(
            f"❌ Error parsing TOML file: {path}\n"
            f"   {e}\n"
            f"   Please check your TOML syntax.",
            file=sys.stderr,
        )
        sys.exit(2)

    # If a [project] section is present, promote its keys to the root level
    # (values already at root take precedence over those inside [project]).
    if "project" in data and isinstance(data["project"], dict):
        merged = {
            **data["project"],
            **{k: v for k, v in data.items() if k != "project"},
        }
        data = merged

    if overrides:
        data = _deep_merge(data, overrides)

    try:
        return HelixConfig.model_validate(data)
    except ValidationError as e:
        source = f"{path} (with command-line overrides)" if overrides else str(path)
        print(
            f"❌ Configuration validation error in {source}:\n",
            file=sys.stderr,
        )
        for error in e.errors():
            field_path = " → ".join(str(loc) for loc in error["loc"])
            msg = error["msg"]
            print(f"   Field: {field_path}", file=sys.stderr)
            print(f"   Error: {msg}", file=sys.stderr)
            if error["type"] == "missing":
                print(
                    f"   Hint: Add '{error['loc'][-1]}' to your helix.toml",
                    file=sys.stderr,
                )
            elif error["type"] == "extra_forbidden":
                print(
                    f"   Hint: '{error['loc'][-1]}' is not a recognised key on this "
                    "section — check for typos or a misplaced sub-section "
                    "(e.g. a key that belongs under [evolution] placed under [evaluator]).",
                    file=sys.stderr,
                )
            elif "type" in str(error["type"]):
                print(
                    "   Hint: Check that the value is the correct type", file=sys.stderr
                )
            print(file=sys.stderr)
        sys.exit(2)
