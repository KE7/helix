# Showcase

Papers, projects and examples built with HELIX. Every number on this page comes from a public paper or from a recorded run in this repository.

Using HELIX in a paper or project? [Open a pull request](https://github.com/KE7/helix/pulls) to add it here.

## Papers

### RHO: 99.0% on Robosuite with a frozen, single-turn robot repository

*RHO: Your Coding Agent is Secretly a Roboticist.* Elmaaroufi, Kalade, Wu, Svegliato, Schelle, Mehr, Seshia and Zaharia. Accepted at the [Sim2Real2Field Workshop @ CoRL 2026](https://sim2real2field-corl26.github.io/) and the [2nd Workshop on Lifelong Agents @ COLM 2026](https://lifelongagent.github.io/).

RHO uses HELIX to evolve multi-file robot-policy repositories in simulation, then ships the result as fixed code, with no LLM calls in the control loop.

**Key results** (from the [project page](https://rho-robotics.github.io/)):

- 99.0% single-turn success on CaP-Bench Robosuite (693/700, GPT-6.1 Sol mutator, best of two searches, on evaluation seeds never seen in search), against CaP-Agent0's 68.29% with multi-turn correction.
- 9.31 s per trial against CaP-Agent0's 113.6 s, 12.2× faster.
- The best search reached 99.0% by generation 17, in 16.5 h, for $20.50 of mutator tokens.

[Paper](https://arxiv.org/abs/2606.16458) · [Project page](https://rho-robotics.github.io/)

### Auto-evolved kits: state of the art on TF Bind 8 and a rediscovered ALS drug

*Auto-Evolved Kits for Nucleic Acid Design.* Kohli, Dave, Sodhi, Agrawal, Sankhe, Elmaaroufi, Fu and Zaharia. arXiv preprint, 2026.

A kit is a library of code that an LLM evolves to help an agent solve a task. The paper uses HELIX to evolve the kits for DNA transcription-factor binding and antisense oligonucleotide (ASO) design, because HELIX evolves multi-file repositories and candidates for both tasks are quick to evaluate. GEPA evolves the third kit, for inverse RNA folding.

**Key results** (from the [paper](https://arxiv.org/abs/2612.13014)):

- TF Bind 8: an agent with the HELIX-evolved kit reaches a median normalized binding score of 0.912, against 0.873 for N2CE, the best published method, at $0.46 per search run.
- ASO potency: the HELIX-evolved predictor reaches a median per-screen Spearman of 0.5514 on held-out genes, against 0.4454 for the strongest OligoGym baseline and 0.4438 for OligoAI.
- ASO design: given the kit, the agent proposes Tofersen, an FDA-approved ASO for ALS, exactly in 5 of 10 trials without being told the gene's name or that the drug exists, at $1.70 per trial.
- The paper's kits cost about $20–80 in tokens each and took less than a day to evolve.

[Paper](https://arxiv.org/abs/2612.13014) · [Code](https://github.com/apsk14/autokit)

## Examples

### ManiSkill pick and place: 0.064 → 1.0 in one mutation

HELIX evolves a multi-file `solver/` package that drives a Franka Panda through push, pick and stack in ManiSkill 3, using four primitives for observation, motion and the gripper. The mutation agent works in HELIX's Docker sandbox and each solver runs in a throwaway container. Contributed by Mahanth Komuravelli.

**Key results** (from the recorded run):

- Validation went from 0.064 (seed) to 1.0 in generation 1, with one accepted mutation.
- The evolved package solves all 141 train, validation and held-out trials. The 90 held-out trials are never shown to the agent.
- The agent session took 6 turns, 5 tool calls and 40 s, and cost $0.14 as reported by Claude Code.

[Write-up](experiments/maniskill-pick-place.md) · [Example](https://github.com/KE7/helix/tree/main/examples/maniskill_pick_place)

### Circle packing

HELIX runs optimize_anything's circle-packing experiment: pack 26 circles in the unit square to maximize the sum of radii, with GEPA's own fitness function and refiner, evolving GEPA's seed code and refiner prompt.

[Write-up](experiments/circle-packing.md) · [Example](https://github.com/KE7/helix/tree/main/examples/circle_packing)

### Eterna100 RNA design: 6 → 32–33 of 50 held-out puzzles in 49 minutes

HELIX evolves an RNA sequence designer for the Eterna100-V2 benchmark. The task is inverse folding, which is [NP-hard](https://arxiv.org/abs/1710.11513): for a target secondary structure from the Eterna citizen-science game, return a sequence whose ViennaRNA 2 minimum-free-energy fold is exactly that structure. The seed pairs every stem G-C and does no search. The agent is Codex with `gpt-6-luna`, OpenAI's lowest-priced GPT-6 model.

**Key results** (from the recorded run):

- On 50 held-out puzzles never shown to the agents, the evolved designer solves 32–33 (three scorings) at 8 seconds per puzzle, against 6 for the seed.
- That is on par with the published SentRNA (33) and LEARNA (34), with median times per puzzle of 73 minutes for SentRNA and 30 seconds for LEARNA. DesiRNA solves 45 and NEMO 44.
- The agents built it on ViennaRNA's own `RNAinverse` (8 of 50 alone), adding restarts and simulated annealing.
- The run took 49 minutes, and its API cost was $0.42.

[Write-up](experiments/eterna100.md) · [Example](https://github.com/KE7/helix/tree/main/examples/eterna100)

### Web researcher

A question-answering agent for software-engineering questions whose answers change over time, such as current package versions. The seed asks Claude Haiku directly, with no web access, and the evaluator scores answers against versions it fetches live from PyPI and endoflife.date.

[Example](https://github.com/KE7/helix/tree/main/examples/web_researcher)
