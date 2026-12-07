# How HELIX works

## Terms

| Term | Meaning |
|---|---|
| **Candidate** | One version of your repository. HELIX scores and evolves candidates. |
| **Seed** | The starting candidate: your repo as it is when you run `helix evolve`. |
| **Worktree** | The git worktree under `.helix/worktrees/` that holds one candidate. Your own checkout is never modified. |
| **Instance** (or example) | One case your evaluator scores, such as a test, a benchmark problem or a simulation trial, named by an id in `helix_batch.json`. |
| **Generation** | One round of the loop: pick a parent, mutate it, gate the child, validate it. |
| **Mutation** | One coding-agent session that edits a copy of the parent into a child candidate. |
| **Minibatch** | A few training instances the child and parent are both scored on. |
| **Gate** | The check that keeps a child only if it beats its parent on the minibatch. |
| **Pareto frontier** | The candidates that are the best on at least one validation instance. Parents are drawn from it. |
| **side_info** | The per-instance feedback your evaluator returns with each score. The next mutation reads it. |
| **Merge** | An optional step (off by default) where an agent combines two frontier candidates. |

## Why HELIX?

A coding agent on its own makes one attempt and stops when it thinks it is done. HELIX runs many attempts against your evaluator, keeps only children that measurably beat their parents, and keeps every candidate that is the best on some instance, so a fix for one case is not lost to a regression on another. You get a search with a scorer you control, and the result is plain code you can read.

HELIX is built for improving **real, multi-file codebases**, where useful mutations require exploration, iteration, and tooling.

HELIX treats the **entire repository** as the evolving organism, rather than one file or one patch. Each mutation is an agentic coding session running inside an isolated git worktree, so a mutation can:

1. **Read across the codebase** to understand architecture and dependencies.
2. **Edit multiple files coherently** in one mutation.
3. **Use tools mid-mutation** like tests, linters, shell commands, and, where the backend provides it, web search.
4. **Take multiple turns to diagnose and self-correct** before the mutation is scored.

### Design

HELIX's search loop (minibatch-gated acceptance, instance-level Pareto parent selection, and merge) is ported from GEPA `optimize_anything` ([Agrawal et al., 2026](https://doi.org/10.1145/3786335.3813167); see [Acknowledgments](https://github.com/KE7/helix#acknowledgments)). In HELIX:

- The candidate is the whole working tree. There is no `target_file`, and a mutation may create, edit, or delete files.
- Each mutation is a multi-turn session of a coding-agent CLI (`agy`, `claude`, `codex`, `cursor`, `opencode`, or `pi`) that can read, edit, and run code in the candidate's worktree before HELIX scores it.
- Each candidate lives in its own git worktree.
- An optional Docker sandbox (`[sandbox].enabled = true`) runs mutation and merge agents in copied workspaces. An optional evaluator sidecar (`[sandbox].enabled = true` and `[sandbox].evaluator = true`, plus `[evaluator.sidecar]`) runs evaluation on a private Docker network that agent containers cannot reach.

Meta-Harness ([Lee et al., 2026](https://arxiv.org/abs/2603.28052)) is concurrent work that uses a coding-agent proposer to optimize single-file harness programs.

## Key Features

| | Feature | Description |
|---|---|---|
| 🧬 | **Whole-codebase evolution** | The candidate is your repository, not a single file, prompt, or patch |
| 📂 | **Multi-file editing** | Mutate entire directory trees — edit `auth.py:42` and `routes.py:18` in one coherent session |
| 🔁 | **Multi-turn mutations** | A single mutation can inspect, edit, test, revise, and continue before being evaluated |
| 🔧 | **Tool access during mutation** | The configured backend can read, grep, run tests, inspect the codebase, and, where the backend provides it, use the web mid-mutation |
| ✅ | **Self-verification** | A mutation can run tests and other commands to check its changes before HELIX scores it |
| 📊 | **Pareto frontier** | Instance-level Pareto selection across test cases — no single metric bottleneck |
| ⚡ | **Parallel evaluation** | Worktrees are isolated → parallel proposals via `ThreadPoolExecutor` (proposal concurrency bounded by `evolution.max_workers`) |
| 🔀 | **Merge / crossover** | Combine two frontier candidates that excel on different instances |
| 💾 | **State persistence & resume** | Crash-safe generation-granular resume with `helix resume` |
| 🚦 | **Gated mutations** | Train-set gating rejects regressions before Pareto evaluation |
| 📋 | **Run log** | `helix log` lists every candidate in order: parent, outcome, score change, files changed and what the agent changed |

## How It Works

![The HELIX search loop: pick a parent from the instance-level Pareto frontier, let a coding agent edit it over many turns in its own worktree, gate the child against its parent on a training minibatch, score it on the full validation set, and add it to the frontier. Both scoring steps use a protected evaluator.](../assets/helix-loop-light.svg#only-light)
![The HELIX search loop](../assets/helix-loop-dark.svg#only-dark)

**The loop in detail:**

1. **Seed** — Your starting code is copied into a git worktree and evaluated
2. **Evaluate** — Run the evaluator command in the candidate worktree and parse its `HELIX_RESULT` line. With sandboxed evaluation (`[sandbox].enabled = true`, `[sandbox].evaluator = true`, and `[evaluator.sidecar]`), HELIX starts the private evaluator sidecar once per run and runs short-lived evaluator-runner containers that call it
3. **Select** — Pick a parent from the Pareto frontier (weighted by instance wins)
4. **Mutate** — Spawn the configured agent backend in the candidate's worktree. With `[sandbox].enabled = true`, the backend runs in an isolated Docker workspace, where it can edit candidate files and use its backend auth but does not join the evaluator network
5. **Gate** — Re-evaluate on the train set. Reject if the mutation caused regressions
6. **Pareto Update** — Evaluate on the val set and update the Pareto frontier. When no validation set is given, so validation uses the training set, each time a frontier candidate is picked as a parent, its fresh minibatch scores from step 5 are averaged into its frontier scores (see [Noisy evaluators](#noisy-evaluators))
7. **Merge** — Periodically combine two complementary frontier candidates via the configured backend. The agent starts in a copy of candidate A and gets the objective and each parent's diff against their common ancestor. The diffs leave out protected evaluator files and `[sandbox].omit_from_agent` paths, and the prompt carries no scores or validation ids. A merge that leaves the code identical to a parent is rejected without being evaluated (`helix attempts --reason merge_no_change`), and one that fails its validation-subsample gate is recorded the same way (`--reason merge_subsample`). A merge that passes its validation-subsample gate is always evaluated on the full validation set and joins the frontier, even when that crosses `max_evaluations`, as in GEPA
8. **Cleanup** — Remove dominated worktrees; persist state; repeat

### Noisy evaluators

GEPA measures each candidate's validation scores once and ranks on them for the rest of the run. In a noisy evaluator, such as a robotics simulator, a fragile candidate can pass a task once by luck and keep its frontier spot. HELIX departs from GEPA here.

Every time a frontier candidate is picked as a parent, HELIX re-scores it on that generation's training minibatch, skipping the cache. When no validation set is given, validation uses the training set (as in GEPA), so those scores land on ids the frontier ranks on, and HELIX folds them in: each frontier score becomes the plain mean of every measurement of that (candidate, id), with the validation measurement as the first. Parent selection picks the best-looking candidates most often, so a lucky score gets re-measured and corrected where it matters most.

- **When it applies:** only when no validation set is given: no `val_size` in `[dataset]` and no `val_path` in `[seedless]`. To average re-scores, omit the validation set. With a validation set nothing is averaged, even if its ids look like the training ids (two splits indexed `"0"` to `"n-1"` usually hold different examples). There is no option to turn it off.
- **What is averaged:** the per-id scores. With `frontier_type` set to `objective`, `hybrid` or `cartesian`, the objective scores stay the validation measurement.
- **The evaluator sees `HELIX_SPLIT=train` for validation too**, since it scores training examples. An evaluator that loads data by `HELIX_SPLIT` therefore loads the same examples for validation and for parent re-scores.
- **The mutation minibatch gate does not change:** a child is still compared with its parent's fresh scores on the same minibatch, never with the averaged scores. Two other gates do now compare with averaged parent scores: the merge subsample gate (a merge must reach the better parent's score on a validation subsample) and the `val_stage_size` gate. The mean is the better estimate of the parent, so neither gate can be cleared just by matching one lucky parent score.
- **Each id's score must not depend on the batch.** Averaging assumes an id scores the same whichever other ids were requested with it, the same assumption as `val_stage_size`. Don't rely on it with batch-relative metrics, cross-example normalization or shared warm-up.
- **To make every score sturdier from the start,** run several trials per id inside your evaluator and return each id's mean. That multiplies the cost of every evaluation; HELIX's averaging only reuses the parent re-scores it already runs. The two combine.
- **What you see:** `helix frontier` adds a `Samples/id` column and `helix log` adds a `samples/id` line to each frontier score, giving how many measurements each per-id score averages (a range such as `1-3` when ids differ). Both appear once any score has more than one sample. The sums and counts are saved in `.helix/state.json`, so a resumed run keeps averaging from where it stopped.
