# HELIX TOML Reference

Use this file when creating or editing `helix.toml`.

## Contents

- Root Fields
- Evaluator
- Dataset
- Seedless
- Evolution
- Agent
- Sandbox
- Worktree

## Root Fields

```toml
objective = "Concrete optimization objective."
seed = "."        # optional, default current project
rng_seed = 0      # deterministic selection/sampling
passthrough_env = ["CUDA_VISIBLE_DEVICES", "HF_HOME", "MUJOCO_GL"]
```

`passthrough_env` is the only normal path for evaluator/agent subprocesses to
receive host env vars after HELIX scrubs the environment. Do not pass secrets to
agents unless the user intentionally accepts that risk. Prefer local proxy URLs
over raw API keys in evaluator code.

## Evaluator

By default, `[evaluator].command` runs directly in the candidate workspace on
the host. This includes runs with `[sandbox].enabled = true`, which sandboxes
mutation agents only. With `[sandbox].enabled = true` and
`[sandbox].evaluator = true`, `[evaluator.sidecar]` is required (config
validation fails without it): HELIX starts that evaluator service once per
`helix evolve`, then runs short-lived evaluator-runner containers that can
reach it.

```toml
[evaluator]
command = "python /runner/evaluate_client.py"
include_stdout = true
include_stderr = true
extra_commands = []

[evaluator.sidecar]
image = "my-private-evaluator:latest"
runner_image = "my-evaluator-runner:latest"
command = "python -m benchmark_server"
endpoint = "http://helix-evaluator:8080/evaluate"
startup_timeout_seconds = 60
# Optional when the default HTTP reachability probe is not enough:
# healthcheck_command = "python /runner/healthcheck.py"
```

Rules:

- `command` is split with `shlex.split()` and run with `shell=false`.
- With sandboxed evaluation, `command` is the evaluator-runner command. The runner sees a
  copied `/workspace`, receives `HELIX_EVALUATOR_ENDPOINT`, calls the sidecar,
  prints `HELIX_RESULT`, and exits.
- `runner_image` is the short-lived evaluator-runner image. It should contain
  the runner script and client dependencies, not private benchmark data.
- `image` is the long-lived private evaluator service image. It should contain
  evaluator code, benchmark data, and expensive simulator dependencies.
- The long-lived sidecar does not mount `/workspace`; the runner must stream
  the needed candidate files/data over RPC, or execute candidate code itself and
  call the sidecar only for private judging/simulation.
- The sidecar container stays warm for the full HELIX run, has no published
  host ports, and is attached only to the private evaluator Docker network.
- Mutation agent containers do not join the evaluator network and do not
  receive the sidecar endpoint.
- `extra_commands` run after the main command in the same evaluator-runner
  workspace.
- `protected_files` are hashed at run start and checked after mutations/merges.
  They are for local prototypes without sandboxed evaluation; do not use
  repo-local evaluator files as the Docker sandbox security boundary.

Score parser:

- `helix_result`: the only supported parser. This is the GEPA-compatible
  per-example contract: emit one positional
  `[score, side_info]` pair per id in `helix_batch.json`; use it for datasets,
  minibatches, side info, and multi-objective frontiers.

## Dataset

```toml
[dataset]
train_size = 100
val_size = 100
```

HELIX does not own train/val files here. It only needs cardinality: the ids are
`"0"` to `"train_size-1"` and `"0"` to `"val_size-1"`. For each evaluation,
HELIX writes a JSON `list[str]` to `helix_batch.json`; the evaluator loads its
own dataset and filters by those ids. Without `val_size`, validation uses the
training ids, as GEPA does with no `valset`.

Single-task mode: leave `[dataset]` sizes and `[seedless]` paths unset.

Stratified task ids: `batch_sampler = "stratified"` groups ids by the text
before the first `evolution.group_key_separator`, so it needs ids shaped like
`task__trial`. `train_size` / `val_size` cannot give those: every id is a bare
index, which is its own group of one. Use a `[seedless]` directory instead
(next section).

## Seedless

```toml
[seedless]
enabled = false
train_path = "splits/train"  # directory of *.json files, or a .json array / .jsonl file
val_path = "splits/val"
```

Seedless mode (`enabled = true`) asks the backend to create the initial
candidate from the objective instead of starting from the current working tree,
and puts the first 3 `train_path` examples in that prompt. The seed prompt does not show
`evaluator.command`, so the objective or `agent.background` must name the file
and interface the evaluator expects.

`train_path` and `val_path` are also where HELIX reads its train and val
instance ids, even with `enabled = false`:

- A directory: the sorted file stems of its `*.json` files
  (`splits/train/pushcube__0.json` gives `"pushcube__0"`). This is how to get
  grouped ids for `batch_sampler = "stratified"`;
  `examples/maniskill_pick_place` does it.
- A JSON array or JSONL file: index ids `"0"` to `"n-1"`.
- `val_path` unset: validation reuses the `train_path` ids.

The evaluator still loads the examples itself. When both kinds of key are set,
`train_path` wins over `dataset.train_size` for train ids, and
`dataset.val_size` wins over `val_path` for validation ids.

## Evolution

```toml
[evolution]
max_generations = 20
perfect_score_threshold = 1.0
max_evaluations = -1
# stop_at_score = 0.95  # end the run once the best val score reaches it; unset = off

minibatch_size = 3
num_parallel_proposals = 4    # P parents per iteration (default 1)
mutations_per_parent = 1      # N children per parent (default 1); P*N proposals
proposal_selection = "all_improvements"  # | "best_improvement" | "top_k"
# proposal_top_k = 2          # required with "top_k" (1..P*N), rejected otherwise
max_workers = 32
cache_evaluation = true
acceptance_criterion = "strict_improvement"
val_stage_size = 10
retain_rejected_worktrees = false  # keep every rejected candidate's worktree
sibling_history = false  # show the mutator every earlier child of the same parent
sibling_summary_max_words = 150  # word budget for each of those summaries
# sibling_history_max_entries = 5  # prompt shows only the N most recent; unset = all

candidate_selection_strategy = "pareto"  # | "current_best" | "epsilon_greedy" | "top_k_pareto"
# candidate_selection_epsilon = 0.1  # required with "epsilon_greedy" (0.0..1.0)
# candidate_selection_top_k = 5      # required with "top_k_pareto" (>= 1)

batch_sampler = "epoch_shuffled"  # or "stratified"
group_key_separator = "__"
# num_sampled_groups = 3        # stratified only; set with num_examples_per_group
# num_examples_per_group = 2

frontier_type = "instance"  # "instance" | "objective" | "hybrid" | "cartesian"

merge_enabled = false
max_merge_invocations = 5
merge_val_overlap_floor = 5
merge_subsample_size = 5
```

Important choices:

- A run ends on `max_generations`, on `max_evaluations` (`<= 0` disables it),
  or on `stop_at_score`, whichever comes first. `stop_at_score` (unset by
  default; `helix evolve --stop-at-score X` overrides it) is checked at the
  start of every generation: once the best mean validation score of any
  accepted candidate is `>= stop_at_score`, the run stops the same way budget
  exhaustion does, with state saved and the frontier printed. It mirrors GEPA's
  `ScoreThresholdStopper`. `helix resume` under the same target stops again
  straight away; raise or unset it to keep evolving.
- `perfect_score_threshold` is not a stop. It is GEPA's skip-perfect gate: a
  parent whose minibatch scores all reach it is not mutated that generation,
  and the run carries on. Use `stop_at_score` to end a run at a score.
- The four frontier modes mirror GEPA's `FrontierType`; `frontier_type =
  "instance"` is the HELIX default and needs no objective
  scores beyond the per-example results from the built-in `helix_result` parser.
- Non-`instance` frontiers need per-example `side_info["scores"]`. Missing
  objective scores warn and no-op the objective axis for `hybrid`, which
  continues on its instance axis; `objective` and `cartesian` raise
  `MissingObjectiveScoresError` when parent selection needs that axis.
- `num_parallel_proposals` (P, default 1) is how many parents are sampled per
  iteration, with replacement; `mutations_per_parent` (N, default 1, `>= 1`) is
  how many children each proposes. One iteration proposes P*N children, each
  gated on its own minibatch. Keep P*N low for expensive agent backends.
- `proposal_selection` picks which children that pass the minibatch gate go on
  to full validation: `"all_improvements"` (default, every improvement),
  `"best_improvement"` (only the largest), or `"top_k"` (the
  `proposal_top_k` largest). `proposal_top_k` is required for `"top_k"`, must
  be between 1 and P*N, and is rejected for the other two. Ties go to the
  earlier proposal in sampled order.
- `candidate_selection_strategy` picks each parent, with GEPA's four
  `gepa.strategies.candidate_selector` strategies: `"pareto"` (default,
  frequency-weighted draw over the Pareto frontier), `"current_best"` (highest
  mean validation score, ties to the earliest), `"epsilon_greedy"` (with
  probability `candidate_selection_epsilon`, a uniform draw from every
  evaluated candidate, else `"current_best"`), or `"top_k_pareto"` (the
  Pareto draw restricted to the top `candidate_selection_top_k` by score).
  `candidate_selection_epsilon` (0.0 to 1.0) and `candidate_selection_top_k`
  (`>= 1`) have no default: each is required by its own strategy and rejected
  by the others. GEPA's defaults are 0.1 and 5.
- `batch_sampler = "stratified"` makes every minibatch touch distinct groups
  (see Dataset for where grouped ids come from); with fewer groups than
  needed it falls back to `"epoch_shuffled"`. `group_key_separator` (default
  `"__"`) must be non-empty with it. `num_sampled_groups` and
  `num_examples_per_group` (set both or neither, each `>= 1`, stratified only)
  make each minibatch that many groups times that many examples per group;
  unset, it is `minibatch_size` groups with one example each.
- `retain_rejected_worktrees = true` keeps every rejected candidate (its
  worktree, `helix/<id>` ref and the agent transcript inside it) at every
  gate: evaluator tamper, a raised minibatch eval, the train minibatch gate,
  the `val_stage_size` gate, selection or duplicate drops, and rejected
  merges. By default each is removed and its contents are lost (scores are
  still recorded in `.helix/attempts/`). Each one is a full repository copy;
  `helix clean` removes them.
- `max_workers` bounds evaluation/mutation thread pools.
- Enable `merge_enabled` only when candidate changes can be meaningfully merged.

## Agent

```toml
[agent]
backend = "claude"  # agy | claude | codex | cursor | opencode | pi
model = "sonnet"
effort = "medium"
max_turns = 20
background = "Only modify src/solver.py and supporting implementation files."
# web_access = false  # turn off the backend's built-in web tools
```

Use `background` as the agent's project-specific guardrail. It is not a
security boundary. With sandboxed evaluation, evaluator secrecy comes from the
sidecar network boundary, not from telling the agent not to edit evaluator files.

Backend notes:

- Agy: usually `agy`, optional model/effort.
- Claude: usually `claude`, `max_turns`, optional model/effort.
- Codex: usually `codex`, model optional.
- Cursor/OpenCode: check CLI support and model naming before pinning.
- pi: `pi`; `model` takes `provider/id` (see `pi --list-models`), `effort`
  maps to `--thinking` (off | minimal | low | medium | high | xhigh | max).
  pi runs a model without thinking support at `off`, without a warning.
  pi has no turn cap, so `max_turns` is only a request in the prompt.
  On a local engine that serves one request at a time, parallel proposals can
  outlive pi's `httpIdleTimeoutMs` (300 s); set it to `"disabled"` in
  `~/.pi/agent/settings.json`.

No web access:

- `web_access = false` turns off the backend's built-in web tools only. Web
  access is on by default. Your own settings still load, including MCP servers
  and plugins you configured, and some of those can reach the web (for
  example codex's browser plugin, a fetch MCP server, or claude.ai
  connectors). The shell can still reach the network too.
- A strict no-web guarantee is the Docker sandbox's job: a fresh home with no
  user config, plus a `[sandbox].network` with no route to the internet.
- Each backend's own flags apply it:
  - claude: `--disallowedTools=WebSearch,WebFetch`.
  - codex: `-c web_search="disabled" -c features.apps=false`. The account-side
    `codex_apps` connector searches the web even with `web_search` disabled,
    so this also turns off your ChatGPT app connectors for the run.
  - opencode: `OPENCODE_PERMISSION` denying `webfetch`/`websearch`, which
    overrides every config file.
  - pi ships no web tools, so it needs no flag.
  - agy and cursor have no such switch, so `web_access = false` is a
    configuration error for them, including through `helix evolve --backend`.
- `web_access = false` is pinned for resume: resuming with it changed in
  either direction is rejected, because a no-web comparison holds only if
  every proposal ran without web tools.

## Sandbox

```toml
[sandbox]
enabled = true     # run mutation and merge agents in Docker
evaluator = true   # also run evaluation in Docker through [evaluator.sidecar]
image = "ghcr.io/ke7/helix-evo-runner-claude:latest" # optional
network = "bridge"  # or the name of an existing Docker network
# auth_volume = "my-run-home"  # dedicated /home/node volume instead of helix-auth-<backend>
cpus = 4.0             # docker --cpus; default unset
memory = "16g"         # docker --memory; default unset
timeout_seconds = 3600 # per sandboxed command; default unset (no limit)
pids_limit = 512       # docker --pids-limit; default 512
add_host_gateway = false
# extra_hosts = { "proxy.internal" = "10.0.0.5" }  # extra --add-host entries
skip_special_files = true
```

Resource and host options:

- `cpus`, `memory` and `pids_limit` become `docker run --cpus`, `--memory` and
  `--pids-limit` on agent and evaluator-runner containers. `cpus` and `memory`
  are unset (no limit) by default; `pids_limit` defaults to 512. The
  evaluator sidecar gets none of them.
- `timeout_seconds` is a wall-clock limit on each sandboxed command: one agent
  call, or one evaluator-runner command. When it expires the container is
  removed and that call fails (a mutation fails like any backend error). Unset
  means no limit. It does not apply to a host-run evaluator
  (`evaluator = false`).
- `add_host_gateway = true` adds `--add-host host.docker.internal:host-gateway`
  to agent and evaluator-runner containers (needed on Linux; Docker Desktop
  provides the name already).
- `extra_hosts` maps host names to addresses, each passed as
  `--add-host NAME:ADDRESS` to agent, evaluator-runner and sidecar containers.
  Default empty.
- `auth_volume` replaces the shared `helix-auth-<backend>` volume for agent
  containers, the transcript copy and the per-generation reset.
  `helix sandbox login` never writes it, so use it when the credential reaches
  the agent another way. Give each concurrent run its own (see below).

Recommended new-project workflow:

```bash
helix sandbox login claude
helix sandbox status claude
```

If `image` is unset, HELIX chooses the image from `agent.backend`.

Sandbox behavior:

- Agent runs in a copied `/workspace`; agent changes sync back.
- With `evaluator = false` (the default), the evaluator command runs on the
  host in the candidate worktree, and `[evaluator.sidecar]` is not used.
- With `evaluator = true`, the evaluator sidecar starts once per
  `helix evolve` on a private internal Docker network.
- With `evaluator = true`, evaluator-runner containers run in fresh copied
  `/workspace` directories, use `[evaluator.sidecar].runner_image`, join the
  private evaluator network, call the sidecar, and exit. Their changes are
  discarded.
- The sidecar sees only what the runner sends over the endpoint.
- Agent auth volume mounts at `/home/node`.
- Evaluator containers do not get agent auth volumes.
- `helix.toml`, `.env`, `.env.*`, `.git`, and HELIX artifacts are excluded
  from sandbox workspace copies/sync-back.
- After each agent invocation HELIX copies the CLI's own transcript for that
  session (claude `projects/-workspace/<id>.jsonl`, codex `sessions/.../
  rollout-*-<thread_id>.jsonl`, cursor `projects/*/agent-transcripts/<id>/`,
  agy `brain/<id>/.system_generated/logs/transcript*.jsonl`, opencode this
  session's rows exported from `opencode.db`, pi
  `.pi/agent/sessions/*/*_<id>.jsonl`) out of the auth volume into
  `.helix_artifacts/backend_transcripts/<backend>/<session_id>.jsonl`. This
  always happens for every backend; override `transcript_artifact_dir` /
  `claude_transcript_root` under `[sandbox]` for custom layouts. See
  `run-debug.md` for the full per-backend table.
- Sandboxed runs reset the backend CLI's session state in its auth volume at
  the start of every generation. Credentials and operator configuration are
  never touched; the copied transcripts are the only durable record of what
  the agent did.
- The reset deletes only the listed session-state paths
  (`helix.backends.BACKEND_STATE_PATHS`). Anything else an agent writes under
  `/home/node`, such as `~/.codex/AGENTS.md`, `~/.claude/CLAUDE.md`, skills or
  hook settings, stays on the volume and reaches later candidates and later
  runs that mount it. Use a fresh `auth_volume` when that matters.
- Two runs at once on the same volume (the default `helix-auth-<backend>`)
  can delete each other's live sessions, and with them the transcripts HELIX
  copies when each call ends, because each run's reset wipes the whole
  volume's session state. Give each concurrent run its own `auth_volume`.
- Sync-back drops any new symlink in the agent's workspace that is absolute
  or resolves outside the candidate worktree, with a warning; links the
  candidate already had are kept.
- Special files are skipped by default; set `skip_special_files = false` to
  raise on unsupported file types instead.

Use `add_host_gateway = true` on Linux when code in an agent or
evaluator-runner container must reach a host-side service at
`http://host.docker.internal:<port>/...`.

## Worktree

```toml
[worktree]
base_dir = ".helix/worktrees"
# cleanup_dominated = false  # deprecated and ignored; accepted so old configs load
```

Leave this alone unless the project needs worktrees on a faster or larger disk.
