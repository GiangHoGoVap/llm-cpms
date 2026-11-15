# LLM4A3C — implementation for FJSP and FJSP-W

Implementation of Hong & Li (2026), *"Large language model driven
adaptive deep reinforcement learning with dynamic definition
refinement for flexible job shop scheduling problem"* (Applied Soft
Computing 186, 114253), extended to worker-flexible FJSP (FJSP-W:
every operation needs a `(machine, worker)` pair, dual-resource
scheduling in the style of your reference solver).

Standalone package; local Ollama is used as the LLM backend
(no external API calls, no API keys).

## Layout

```
problems/    FJSP / FJSP-W instances, DES-style decision-epoch simulator,
             dispatching primitive rules (DPR-1..6) and the Hybrid
             Scheduling Rule (HSR) action space (Section 3.2.2 / Fig. 3)
state/       State feature registry (Eqs. 4-12) + StateBuilder that
             assembles a subset of features into s_t
reward/      Base immediate reward (Eqs. 21-24) + potential-based
             shaping from LLM-selected sub-goals (Eqs. 25-27)
rl/          Actor-Critic network + A3C trainer (Algorithm 1)
llm/         Ollama client, structured prompts (Fig. 4), state/reward
             definition generation + validation (3.4.2/3.4.3), and the
             epsilon-greedy exploitation selector (Algorithm 3)
metrics/     Trend/stability summaries (Fig. 4), sample efficiency,
             convergence, correlation coefficient (Eqs. 27-29, Sec. 4.4)
training/    LLM4A3COrchestrator (the full closed loop of Fig. 1) +
             example scripts train_fjsp.py / train_fjspw.py
```

## Quick start

```bash
pip install -r src/llm4a3c/requirements.txt

# plain-A3C baseline, no Ollama needed
python -m training.train_fjsp --no-llm --n-jobs 15 --n-machines 15 --iterations 10

# LLM4A3C — needs `ollama serve` running with a pulled model
ollama pull llama3.2
python -m training.train_fjsp --n-jobs 15 --n-machines 15 --iterations 10 \
    --ollama-model llama3.2

# FJSP-W (worker flexibility)
python -m training.train_fjspw --n-jobs 15 --n-machines 15 --n-workers 8 \
    --iterations 10 --ollama-model llama3.2
```

Or drive it directly from Python:

```python
from problems.instance import generate_fjsp_instance
from training.orchestrator import LLM4A3COrchestrator
from llm.ollama_client import OllamaClient, OllamaConfig

instances = [generate_fjsp_instance(n_jobs=15, n_machines=15, seed=s) for s in range(8)]
orch = LLM4A3COrchestrator(
    instances=instances,
    problem_name="FJSP",
    ollama=OllamaClient(OllamaConfig(model="llama3.2")),
    episodes_per_iteration=20,
)
logs = orch.run(n_iterations=20)
```

Each `IterationLog` carries per-episode `EpisodeStats` (reward,
makespan, tardiness, steps) plus the state/sub-goal definition used
for that iteration, which is what you'd feed into
`metrics.evaluation_score`, `metrics.sample_efficiency`,
`metrics.convergence_iteration`, and `metrics.correlation_coefficient`
to reproduce Tables 4-7 / Figs. 6-8 of the paper.

## Design choices where the paper is underspecified

These are documented in-line (see module docstrings) but summarized
here since they materially affect results if you're trying to match
the paper's numbers exactly:

1. **A3C parallelism.** `rl/a3c.py` runs several environments
   *synchronously* per outer iteration and accumulates gradients
   before a single optimizer step (A2C-style), rather than true
   multi-process asynchronous actor-learners. The per-segment math
   (Eqs. 2-3, n-step returns/advantages) is identical either way; only
   the update cadence differs. A true multiprocessing variant can be
   built by wrapping `A3CTrainer._run_one_episode` in worker processes
   that push gradients to a shared optimizer.

2. **System clock `t`.** Table 2 defines `tau_sys(t) = t` (Eq. 11),
   which we take literally: `t` is the decision-step counter (one
   dispatch = one step), not a wall-clock DES time. This makes several
   other quantities well-defined that the paper leaves implicit (see
   `problems/simulation.py`'s module docstring for how `RP_i` and
   "estimated completion time" are derived from this).

3. **Base reward "t+1" terms (Eqs. 21-23, Algorithm 2).** The
   pseudocode compares state `t` to state `t+1`, but `t+1` is only
   known *after* the next dispatch happens — not causal as literally
   written. We compute the reward retrospectively for the dispatch
   that just occurred, comparing it against the *previous* dispatch
   wherever the paper compares `t` to `t+1`. See `reward/base.py`'s
   docstring for the exact substitution.

4. **"Current job" for `D_cur(t)`.** Interpreted as the job selected
   by the just-executed dispatch.

5. **FJSP-W extension.** Not in the paper; added a Worker-Selection
   rule set (WSR, mirrors MS: shortest processing time / longest idle
   time) so the HSR action space becomes `|JS| x |MS| x |WSR| = 16`
   combinations instead of 8, plus `w_idle`/`w_util` state features and
   an `increase_worker_availability` sub-goal.

6. **Hurink-instance benchmarking (Section 4.1, Table 3) and the
   DQN/LLM4DQN baselines are not implemented** — this package covers
   the LLM4A3C method itself (Sections 3.2-3.4) plus the scenario-based
   training loop (Section 4.2's S1/S2/S3 setup, via
   `due_date_tightness` and `problems.instance.apply_bottleneck_scenario`).
   Happy to add the Hurink parser/benchmark harness or a DQN baseline
   next if useful.
