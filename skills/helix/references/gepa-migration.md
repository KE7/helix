# Migrating From GEPA `optimize_anything.py` To HELIX

Use this file when translating a GEPA `optimize_anything(...)` workflow into a
HELIX project.

## Contents

- Mental Model Shift
- Basic Mapping
- Evaluator Translation
- Single-Task GEPA Mode
- Multi-Objective Migration
- Config Translation Example
- Candidate Representation
- Dataset ID Strategy
- Docker Sandbox In Migration
- Migration Checklist

## Mental Model Shift

GEPA `optimize_anything`:

```text
candidate object/string
  -> Python evaluator(candidate, example)
  -> GEPA proposer mutates candidate text
```

HELIX:

```text
whole repository candidate
  -> evaluator command in a worktree
  -> coding agent mutates files
```

Migration usually means:

1. Put the candidate artifact into repo files, e.g. `solve.py`, prompts,
   config, model wrapper, or policy code.
2. Put evaluator code and benchmark data in a private sidecar image; keep them
   out of the candidate workspace.
3. Configure `helix.toml` so HELIX owns evolution and calls the evaluator.

## Basic Mapping

| GEPA optimize_anything | HELIX |
|---|---|
| `candidate` initial value | initial repo contents, or `[seedless]` |
| `evaluate(candidate)` | evaluator-runner command calling the sidecar |
| `dataset` | `[dataset].train_size`, `[dataset].val_size` (index ids), or `[seedless].train_path` / `val_path` directories (file-stem ids); evaluator owns actual data |
| per-example score | `HELIX_RESULT` entry score |
| `side_info` / trajectory | per-example `side_info` in `HELIX_RESULT` |
| `side_info["scores"]` objective metrics | reserved `side_info["scores"]` dict |
| `reflection_minibatch_size` | `[evolution].minibatch_size` |
| `num_parallel_proposals` | `[evolution].num_parallel_proposals` |
| `max_metric_calls` | `[evolution].max_evaluations` |
| `frontier_type` | `[evolution].frontier_type` |
| `candidate_selection_strategy` (`"pareto"`, `"current_best"`, `"epsilon_greedy"`, `"top_k_pareto"`) | `[evolution].candidate_selection_strategy`, same four names; set `candidate_selection_epsilon = 0.1` or `candidate_selection_top_k = 5` to match GEPA's built-in strategy defaults (HELIX requires them) |
| `cache_evaluation` | `[evolution].cache_evaluation` |
| `merge=MergeConfig(...)` | `[evolution].merge_enabled = true` plus merge fields |
| GEPA proposer model | `[agent]` coding backend/model/effort |

One difference changes results: with no `valset` (HELIX: no `val_size` in
`[dataset]` and no `val_path` in `[seedless]`), HELIX averages each
parent's fresh minibatch re-scores into its frontier scores, where GEPA keeps
the first validation measurement. A deterministic evaluator gives the same
frontier either way. See
[Noisy evaluators](https://ke7.github.io/helix/concepts/how-it-works.html#noisy-evaluators).

## Evaluator Translation

GEPA single-example evaluator:

```python
def evaluate(candidate, example):
    output = run_candidate(candidate, example)
    return score, {"trace": output, "scores": {"accuracy": score}}
```

HELIX sidecar-backed evaluator runner:

```python
import json
from pathlib import Path
import os
import requests

ENDPOINT = os.environ["HELIX_EVALUATOR_ENDPOINT"]

ids = json.loads(Path("helix_batch.json").read_text())
response = requests.post(
    ENDPOINT,
    json={
        "ids": ids,
        "candidate": Path("solve.py").read_text(),
    },
    timeout=300,
)
response.raise_for_status()
payload = response.json()["results"]

print("HELIX_RESULT=" + json.dumps(payload))
```

Configure:

```toml
[evaluator]
command = "python /runner/evaluate_client.py"

[evaluator.sidecar]
image = "my-private-evaluator:latest"
runner_image = "my-evaluator-runner:latest"
command = "python -m benchmark_server"
endpoint = "http://helix-evaluator:8080/evaluate"

[dataset]
train_size = 100
val_size = 100

[sandbox]
enabled = true
evaluator = true  # the sidecar is used only with both flags set
```

## Single-Task GEPA Mode

If GEPA had no dataset and only optimized one aggregate objective, HELIX can
use a single-entry ``helix_result`` output contract:

```python
import json
score = evaluate_candidate()
print("HELIX_RESULT=" + json.dumps([[score, {"scores": {"objective": score}}]]))
```

```toml
[evaluator]
command = "python /runner/evaluate_client.py"

[evaluator.sidecar]
image = "my-private-evaluator:latest"
runner_image = "my-evaluator-runner:latest"
command = "python -m benchmark_server"
endpoint = "http://helix-evaluator:8080/evaluate"

[sandbox]
enabled = true
evaluator = true  # the sidecar is used only with both flags set
```

Use `helix_result` anyway when you want side info in reflection prompts or
future multi-axis scoring.

## Multi-Objective Migration

GEPA `optimize_anything` supports `FrontierType` values:

```text
instance | objective | hybrid | cartesian
```

HELIX supports the same values:

```toml
[evolution]
frontier_type = "hybrid"
```

For objective/hybrid/cartesian, emit per-example named objective scores:

```python
payload.append([primary_score, {
    "scores": {
        "success": success,
        "latency": -latency,      # higher is better
        "format": format_score,
    },
    "notes": "diagnostic text for reflection",
}])
```

All HELIX scores are treated as higher-is-better. Negate costs/losses.

## Config Translation Example

GEPA:

```python
config = GEPAConfig(
    engine=EngineConfig(
        max_metric_calls=500,
        num_parallel_proposals=4,
        max_workers=32,
        frontier_type="hybrid",
        cache_evaluation=True,
    ),
    reflection=ReflectionConfig(reflection_minibatch_size=3),
    merge=MergeConfig(max_merge_invocations=5),
)
```

HELIX:

```toml
[evolution]
max_evaluations = 500
num_parallel_proposals = 4
max_workers = 32
frontier_type = "hybrid"
cache_evaluation = true
minibatch_size = 3
merge_enabled = true
max_merge_invocations = 5
```

## Candidate Representation

For GEPA text candidates, choose one:

- Put text in `candidate.txt`; evaluator reads it.
- Put prompts in `prompts/*.md`; agent edits prompt files.
- Put executable code in `solve.py`; evaluator imports and tests it.
- For multi-file systems, let the whole repo be candidate state.

Give the agent a precise `[agent].background`:

```toml
[agent]
background = """
The candidate is solve.py and prompts/system.md.
Improve correctness on the benchmark while preserving the public API.
"""
```

## Dataset ID Strategy

HELIX writes string ids. For positional datasets:

```python
ids = json.loads(Path("helix_batch.json").read_text())
examples = [DATA[int(i)] for i in ids]
```

For task/trial datasets:

```python
task, trial = eid.split("__", 1)
```

HELIX only produces such ids from file names: write one `<task>__<trial>.json`
file per instance into a train and a val directory, and point `[seedless]` at
them (read for ids even with seedless off). `[dataset].train_size` gives bare
index ids, which stratification cannot group. Then:

```toml
[seedless]
enabled = false
train_path = "splits/train"   # splits/train/pushcube__0.json -> id "pushcube__0"
val_path = "splits/val"

[evolution]
batch_sampler = "stratified"
group_key_separator = "__"

[evaluator]
protected_files = ["evaluate.py", "splits"]

[sandbox]
enabled = true
omit_from_agent = ["evaluate.py", "splits/val"]   # held-out files never reach the agent
```

`splits/val` lives in the project, so without `omit_from_agent` the sandboxed
agent's copy would hold the held-out files. Keep them omitted (and protected),
or keep held-out data outside the project and behind `[evaluator.sidecar]`.

Use stratified sampling when each minibatch should cover multiple tasks.

## Docker Sandbox In Migration

For GEPA workflows that relied on a local Python process, HELIX adds coding agents
and should normally use Docker sandboxing:

```toml
[sandbox]
enabled = true     # run mutation agents in Docker
evaluator = true   # run evaluation through [evaluator.sidecar]
network = "bridge"
skip_special_files = true
```

Run once per backend:

```bash
helix sandbox login claude
```

If the old GEPA evaluator depends on local packages, either:

- build them into the sidecar image if they are evaluator/benchmark
  dependencies, or
- build them into `runner_image` if they are evaluator-runner dependencies.

## Migration Checklist

1. Identify the candidate artifact and put it in repo files.
2. Build a private evaluator sidecar image with evaluator code and data.
3. Write an evaluator-runner command that reads `helix_batch.json`, calls
   `HELIX_EVALUATOR_ENDPOINT`, and prints `HELIX_RESULT=...`.
4. Emit `HELIX_RESULT=` with one entry per requested id.
5. Add `[evaluator.sidecar]` with image, command, and endpoint.
6. Add `[dataset]` cardinalities.
7. Map GEPA engine/reflection/merge config into `[evolution]`.
8. Configure `[agent]` with backend, model, max turns, and background.
9. Set `[sandbox].enabled = true` and `[sandbox].evaluator = true`, and log in
   the backend.
10. Run evaluator manually, then `helix evolve`.
11. Inspect `helix frontier`, `helix best`, and `helix log`.
