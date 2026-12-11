<div align="center">

<h1>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/KE7/helix/main/docs/assets/logo/helix-wordmark-dark.svg">
  <img src="https://raw.githubusercontent.com/KE7/helix/main/docs/assets/logo/helix-wordmark-light.svg" alt="HELIX" width="360">
</picture>
</h1>

### 🧬 Evolve whole codebases with coding agents

[![License: BSD 3-Clause](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](https://github.com/KE7/helix/blob/main/LICENSE) [![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/) [![PyPI](https://img.shields.io/pypi/v/helix-evo.svg)](https://pypi.org/project/helix-evo/) [![CI](https://github.com/KE7/helix/actions/workflows/ci.yml/badge.svg)](https://github.com/KE7/helix/actions/workflows/ci.yml)

[Docs](https://ke7.github.io/helix/) · [Quickstart](#quickstart) · [Live dashboard](#watch-the-search-live) · [Results](#results) · [Built with HELIX](#built-with-helix) · [Examples](#examples)

</div>

<table align="center">
  <tr><th></th><th>Seed</th><th>Evolved by HELIX</th></tr>
  <tr>
    <td><b>Push</b></td>
    <td><img src="https://raw.githubusercontent.com/KE7/helix/main/docs/assets/maniskill/seed-pushcube.gif" width="320" alt="Seed solver on PushCube: the arm barely moves and the blue cube stays put"></td>
    <td><img src="https://raw.githubusercontent.com/KE7/helix/main/docs/assets/maniskill/evolved-pushcube.gif" width="320" alt="Evolved solver on PushCube: the gripper pushes the blue cube onto the red and white target"></td>
  </tr>
  <tr>
    <td><b>Pick</b></td>
    <td><img src="https://raw.githubusercontent.com/KE7/helix/main/docs/assets/maniskill/seed-pickcube.gif" width="320" alt="Seed solver on PickCube: the red cube is not lifted"></td>
    <td><img src="https://raw.githubusercontent.com/KE7/helix/main/docs/assets/maniskill/evolved-pickcube.gif" width="320" alt="Evolved solver on PickCube: the red cube is lifted to the green goal marker"></td>
  </tr>
  <tr>
    <td><b>Stack</b></td>
    <td><img src="https://raw.githubusercontent.com/KE7/helix/main/docs/assets/maniskill/seed-stackcube.gif" width="320" alt="Seed solver on StackCube: the red cube is not stacked"></td>
    <td><img src="https://raw.githubusercontent.com/KE7/helix/main/docs/assets/maniskill/evolved-stackcube.gif" width="320" alt="Evolved solver on StackCube: the red cube is placed on the green cube"></td>
  </tr>
</table>

<p align="center"><sub>One HELIX mutation by Claude Sonnet 5.5 rewrote a Franka Panda solver package on ManiSkill 3: validation went from 0.064 to 1.0, and the evolved package solves all 141 train, validation and held-out trials. Validation trial 26 of each task, wrist camera top left. <a href="https://ke7.github.io/helix/experiments/maniskill-pick-place.html">Write-up</a></sub></p>

HELIX optimizes a whole repository against your evaluator. Each mutation is a multi-turn session of a coding agent, such as Claude Code or Codex, that reads, edits, runs and tests code in its own git worktree before HELIX scores the result. Candidates are kept on an instance-level Pareto frontier, so a program that is best on any one case survives. The search loop comes from GEPA's [optimize_anything](https://doi.org/10.1145/3786335.3813167).

Unlike a single coding-agent session, HELIX keeps going: it runs many attempts against a scorer you control, keeps only changes that measurably help, and hands back plain code. You provide a repository, an objective, and an evaluator that prints a score per case.

## Watch the search live

`helix ui` opens a live dashboard of a run in your browser: the best score generation by generation, each agent at work with its transcript streaming, the lineage of every proposal and the path from the seed to the best candidate, and every candidate's diff, weakest cases and evaluator feedback. The loop is drawn inside its isolation boundaries, so a sandbox setting you did not intend stands out. The dashboard only reads the run; for a run on another machine, forward one port over SSH. [Live dashboard guide](https://ke7.github.io/helix/guides/ui.html)

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/KE7/helix/main/docs/assets/ui/helix-ui-tour-dark.gif">
  <img src="https://raw.githubusercontent.com/KE7/helix/main/docs/assets/ui/helix-ui-tour-light.gif" width="900" alt="helix ui on a live run of the eterna100 RNA design example: Codex agents improve an RNA sequence designer in parallel with a live transcript, the loop shows what the agent may change and the evaluator's feedback flowing back to it, the best score winds up a helix from 5 to 17 of 30 puzzles, the lineage shows the path to the best candidate with rejected proposals counted, and the Path view lists its steps from the seed">
</picture>
</p>

## Results

| | |
|---|---|
| **0.064 → 1.0** | ManiSkill push, pick and stack: one Claude Sonnet 5.5 mutation (40 s of agent time, $0.14) solves all 141 trials, including 90 held out. [Write-up](https://ke7.github.io/helix/experiments/maniskill-pick-place.html) |
| **99.0%** | [RHO](https://rho-robotics.github.io/) on Robosuite: HELIX-evolved robot-policy repositories reach 99.0% single-turn success (693/700), against CaP-Agent0's 68.29% with multi-turn correction. |
| **12.2× faster** | RHO's evolved repositories run as fixed code with no LLM calls in the control loop: 9.31 s per trial, against CaP-Agent0's 113.6 s. |
| **0.912** | [Auto-evolved kits](https://arxiv.org/abs/2612.13014) on TF Bind 8: an agent with a HELIX-evolved kit reaches a median normalized binding score of 0.912, against 0.873 for N2CE, the best published method, at $0.46 per search run. |
| **5 of 10** | With a HELIX-evolved ASO kit, an agent designs Tofersen, an FDA-approved ALS drug, exactly in 5 of 10 trials without being told the gene's name or that the drug exists. |

## Built with HELIX

| Paper | Venue | How HELIX is used | Links |
|---|---|---|---|
| **RHO: Your Coding Agent is Secretly a Roboticist** | [Sim2Real2Field Workshop @ CoRL 2026](https://sim2real2field-corl26.github.io/) · [Lifelong Agents Workshop @ COLM 2026](https://lifelongagent.github.io/) | HELIX evolves multi-file robot-policy repositories in simulation; the result ships as fixed code | [Paper](https://arxiv.org/abs/2606.16458) · [Project page](https://rho-robotics.github.io/) |
| **Auto-Evolved Kits for Nucleic Acid Design** | arXiv preprint | HELIX evolves the multi-file kits for DNA transcription-factor binding and antisense oligonucleotide (ASO) design; an agent then designs sequences with the kit | [Paper](https://arxiv.org/abs/2612.13014) · [Code](https://github.com/apsk14/autokit) |

Using HELIX in a paper or project? Open a pull request to add it here.

## Quickstart

```bash
pip install helix-evo
cd your-project/
helix init          # writes helix.toml; set your objective and evaluator command
```

HELIX scores a candidate by running your evaluator, which prints one `HELIX_RESULT=` line:

```python
# evaluate.py
import json
score, feedback = run_my_benchmark()  # your code
print("HELIX_RESULT=" + json.dumps([[score, {"feedback": feedback}]]))
```

```bash
helix evolve        # run the search
helix frontier      # candidates on the Pareto frontier
helix ui            # live dashboard in the browser
helix best --export ./best
```

HELIX never touches your branch, HEAD or remote: every candidate lives in a detached worktree under `.helix/worktrees/`. For a first run, turn on the [Docker sandbox](https://ke7.github.io/helix/getting-started/quickstart.html#recommended-sandbox-the-agent). The [docs](https://ke7.github.io/helix/) cover [writing an evaluator](https://ke7.github.io/helix/getting-started/evaluator.html), [configuration](https://ke7.github.io/helix/guides/configuration.html) and the [CLI](https://ke7.github.io/helix/reference/cli.html).

## Examples

| Example | What HELIX evolves | Result | Checked by |
|---|---|---|---|
| [`maniskill_pick_place`](https://github.com/KE7/helix/tree/main/examples/maniskill_pick_place) | A multi-file `solver/` package that drives a Franka Panda through push, pick and stack in ManiSkill 3 | 0.064 → 1.0 validation in one mutation ([write-up](https://ke7.github.io/helix/experiments/maniskill-pick-place.html)) | 90 held-out trials the agent never sees |
| [`circle_packing`](https://github.com/KE7/helix/tree/main/examples/circle_packing) | optimize_anything's circle-packing seed code and refiner prompt: pack 26 circles in the unit square | [Write-up](https://ke7.github.io/helix/experiments/circle-packing.html) | GEPA's own fitness function |
| [`web_researcher`](https://github.com/KE7/helix/tree/main/examples/web_researcher) | A question-answering agent for software questions whose answers change over time | Run it to produce results | Versions fetched live from PyPI and endoflife.date at scoring time |
| [`eterna100`](https://github.com/KE7/helix/tree/main/examples/eterna100) | An RNA sequence designer: for a target secondary structure, a sequence that folds into it (Eterna100-V2) | 6 → 32–33 of 50 held-out puzzles in a 49-minute run with `gpt-6-luna`, at 8 s per puzzle; on par with SentRNA and LEARNA ([write-up](https://ke7.github.io/helix/experiments/eterna100.html)) | 50 held-out puzzles the agent never sees |

## How it works

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/KE7/helix/main/docs/assets/helix-loop-dark.svg">
  <img src="https://raw.githubusercontent.com/KE7/helix/main/docs/assets/helix-loop-light.svg" width="100%" alt="The HELIX search loop: pick a parent from the instance-level Pareto frontier, let a coding agent edit it over many turns in its own worktree, gate the child against its parent on a training minibatch, score it on the full validation set, and add it to the frontier if it is the best on some instance. Both scoring steps use a protected evaluator.">
</picture>
</p>

More in [How HELIX works](https://ke7.github.io/helix/concepts/how-it-works.html).

## Related work

- **GEPA optimize_anything** ([Agrawal et al., CAIS 2026](https://doi.org/10.1145/3786335.3813167)) optimizes any text parameter with reflective Pareto search. HELIX ports its search loop and makes the candidate a whole repository, mutated by a coding agent.
- **Meta-Harness** ([Lee et al., 2026](https://arxiv.org/abs/2603.28052)), concurrent work, uses a coding-agent proposer to optimize a single-file harness program, not a repository.
- **OpenEvolve** and **ShinkaEvolve** evolve a program, typically the code inside marked blocks, with LLM-written diffs.
- **SkyDiscover** evolves programs with AdaEvolve and EvoX, and its Synthesize mode has coding agents build complete systems from a spec.

## Citation

If you use HELIX, please cite it and optimize_anything, whose search loop it uses.

```bibtex
@software{helix2026,
  title  = {HELIX: Hierarchical Evolution via LLM-Informed eXploration},
  author = {Elmaaroufi, Karim},
  year   = {2026},
  url    = {https://github.com/KE7/helix}
}

@inproceedings{agrawal2026optimizeanything,
  title         = {optimize\_anything: Unified Text Optimization can Outperform Specialized Systems},
  author        = {Agrawal, Lakshya A and Lee, Donghyun and Tan, Shangyin and Ma, Wenjie and Elmaaroufi, Karim and Sandadi, Rohit and Seshia, Sanjit A. and Sen, Koushik and Klein, Dan and Stoica, Ion and Gonzalez, Joseph E. and Khattab, Omar and Dimakis, Alexandros G. and Zaharia, Matei},
  booktitle     = {Proceedings of the ACM Conference on AI and Agentic Systems (CAIS '26)},
  address       = {San Jose, CA, USA},
  publisher     = {ACM},
  month         = may,
  year          = {2026},
  pages         = {1--16},
  doi           = {10.1145/3786335.3813167},
  eprint        = {2605.19633},
  archiveprefix = {arXiv},
  primaryclass  = {cs.CL},
  note          = {arXiv version titled ``optimize\_anything: A Universal API for Optimizing any Text Parameter''}
}
```

## Acknowledgments

HELIX's search algorithm is GEPA optimize_anything's, by Agrawal, Lee, Tan, Ma, Elmaaroufi, Sandadi, Seshia, Sen, Klein, Stoica, Gonzalez, Khattab, Dimakis and Zaharia ([paper](https://doi.org/10.1145/3786335.3813167), [arXiv](https://arxiv.org/abs/2605.19633)). The mutation backends are [Antigravity CLI](https://antigravity.google/cli), [Claude Code](https://docs.anthropic.com/en/docs/claude-code), [Codex CLI](https://developers.openai.com/codex/cli), [Cursor CLI](https://cursor.com/cli/), [OpenCode](https://opencode.ai/docs/cli/) and [pi](https://github.com/earendil-works/pi). HELIX was built with [OMAR](http://omar.tech/).

## License

BSD 3-Clause. See [LICENSE](https://github.com/KE7/helix/blob/main/LICENSE).
