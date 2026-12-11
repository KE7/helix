---
hide:
  - navigation
---

![HELIX](assets/logo/helix-wordmark-light.svg#only-light){ width="320" }
![HELIX](assets/logo/helix-wordmark-dark.svg#only-dark){ width="320" }

# Evolve whole codebases with coding agents

HELIX optimizes a whole repository against your evaluator. Each mutation is a multi-turn session of a coding agent, such as Claude Code or Codex, that reads, edits, runs and tests code in its own git worktree before HELIX scores the result. Candidates are kept on an instance-level Pareto frontier, so a program that is best on any one case survives. The search loop comes from GEPA's [optimize_anything](https://doi.org/10.1145/3786335.3813167).

[Get started](getting-started/quickstart.md){ .md-button .md-button--primary } [See the results](showcase.md){ .md-button }

<div class="helix-demo" markdown>

| | Seed | Evolved by HELIX |
|---|---|---|
| **Push** | <video src="assets/maniskill/seed-pushcube.mp4" autoplay loop muted playsinline></video> | <video src="assets/maniskill/evolved-pushcube.mp4" autoplay loop muted playsinline></video> |
| **Pick** | <video src="assets/maniskill/seed-pickcube.mp4" autoplay loop muted playsinline></video> | <video src="assets/maniskill/evolved-pickcube.mp4" autoplay loop muted playsinline></video> |
| **Stack** | <video src="assets/maniskill/seed-stackcube.mp4" autoplay loop muted playsinline></video> | <video src="assets/maniskill/evolved-stackcube.mp4" autoplay loop muted playsinline></video> |

</div>

One HELIX mutation by Claude Sonnet 5.5 rewrote a Franka Panda solver package on ManiSkill 3: validation went from 0.064 to 1.0, and the evolved package solves all 141 train, validation and held-out trials. The videos show validation trial 26 of each task, with the wrist camera in the top left. [Read the write-up](experiments/maniskill-pick-place.md).

## Watch the search live

`helix ui` opens a live dashboard of a run in your browser: the best score generation by generation, each agent at work with its transcript streaming, the lineage of every proposal and the path from the seed to the best candidate, and every candidate's diff, weakest cases and evaluator feedback. The loop is drawn inside its isolation boundaries, so a sandbox setting you did not intend stands out. The dashboard only reads the run; for a run on another machine, forward one port over SSH. [Read the guide](guides/ui.md).

<div class="helix-ui" markdown>
<video class="ui-light" src="assets/ui/helix-ui-tour-light.mp4" poster="assets/ui/helix-ui-light.png" aria-label="helix ui on a live eterna100 RNA design run" width="1440" height="900" autoplay loop muted playsinline></video>
<video class="ui-dark" src="assets/ui/helix-ui-tour-dark.mp4" poster="assets/ui/helix-ui-dark.png" aria-label="helix ui on a live eterna100 RNA design run" width="1440" height="900" autoplay loop muted playsinline></video>
</div>

## Results

| | |
|---|---|
| **0.064 → 1.0** | ManiSkill push, pick and stack: one Claude Sonnet 5.5 mutation (40 s of agent time, $0.14) solves all 141 trials, including 90 held out. [Write-up](experiments/maniskill-pick-place.md) |
| **99.0%** | [RHO](https://rho-robotics.github.io/) on Robosuite: HELIX-evolved robot-policy repositories reach 99.0% single-turn success (693/700), against CaP-Agent0's 68.29% with multi-turn correction. |
| **12.2× faster** | RHO's evolved repositories run as fixed code with no LLM calls in the control loop: 9.31 s per trial, against CaP-Agent0's 113.6 s. |
| **0.912** | [Auto-evolved kits](https://arxiv.org/abs/2612.13014) on TF Bind 8: an agent with a HELIX-evolved kit reaches a median normalized binding score of 0.912, against 0.873 for N2CE, the best published method, at $0.46 per search run. |
| **5 of 10** | With a HELIX-evolved ASO kit, an agent designs Tofersen, an FDA-approved ALS drug, exactly in 5 of 10 trials without being told the gene's name or that the drug exists. |

## How it works

![The HELIX search loop: pick a parent from the instance-level Pareto frontier, let a coding agent edit it over many turns in its own worktree, gate the child against its parent on a training minibatch, score it on the full validation set, and add it to the frontier if it is the best on some instance. Both scoring steps use a protected evaluator.](assets/helix-loop-light.svg#only-light)
![The HELIX search loop](assets/helix-loop-dark.svg#only-dark)

More in [How HELIX works](concepts/how-it-works.md).

<style>
  .helix-demo table { width: 100%; }
  .helix-demo video { width: 100%; max-width: 420px; display: block; border-radius: 4px; }
  .md-typeset td strong { white-space: nowrap; }
  .helix-ui video { width: 100%; height: auto; display: block; border-radius: 6px; border: 1px solid var(--md-default-fg-color--lightest); }
  [data-md-color-scheme="slate"] .helix-ui .ui-light, [data-md-color-scheme="default"] .helix-ui .ui-dark { display: none; }
</style>
