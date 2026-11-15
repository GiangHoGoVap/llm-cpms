"""Example: train LLM4A3C (and plain A3C) on FJSP-W (worker-flexible
FJSP: every operation needs a (machine, worker) pair).

Usage:
    python -m training.train_fjspw --n-jobs 15 --n-machines 15 --n-workers 8 --iterations 20
"""
from __future__ import annotations

import argparse
import logging

from llm.ollama_client import OllamaClient, OllamaConfig
from problems.instance import generate_fjspw_instance
from rl.a3c import A3CConfig
from state import DEFAULT_STATE_VARS
from training.orchestrator import LLM4A3COrchestrator


def build_instance_pool(n_jobs: int, n_machines: int, n_workers: int, pool_size: int, seed: int, due_date_tightness: float):
    return [
        generate_fjspw_instance(
            n_jobs=n_jobs,
            n_machines=n_machines,
            n_workers=n_workers,
            ops_per_job=(2, 8),
            due_date_tightness=due_date_tightness,
            seed=seed + k,
            name=f"fjspw_{n_jobs}x{n_machines}x{n_workers}_seed{seed + k}",
        )
        for k in range(pool_size)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-jobs", type=int, default=15)
    parser.add_argument("--n-machines", type=int, default=15)
    parser.add_argument("--n-workers", type=int, default=8)
    parser.add_argument("--pool-size", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--episodes-per-iteration", type=int, default=20)
    parser.add_argument("--due-date-tightness", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ollama-model", type=str, default="llama3.2")
    parser.add_argument("--ollama-host", type=str, default="http://localhost:11434")
    parser.add_argument("--no-llm", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    instances = build_instance_pool(
        args.n_jobs, args.n_machines, args.n_workers, args.pool_size, args.seed, args.due_date_tightness
    )

    ollama = OllamaClient(OllamaConfig(model=args.ollama_model, host=args.ollama_host))
    if not args.no_llm and not ollama.is_reachable():
        logging.warning(
            "Ollama server not reachable at %s -- definition generation will fall back to "
            "'keep current definition' every iteration until it becomes reachable.",
            args.ollama_host,
        )

    orchestrator = LLM4A3COrchestrator(
        instances=instances,
        problem_name="FJSP-W (worker-flexible FJSP)",
        a3c_config=A3CConfig(n_parallel_envs=min(4, args.pool_size)),
        ollama=ollama,
        episodes_per_iteration=args.episodes_per_iteration,
        use_llm=not args.no_llm,
    )
    # Seed the initial state definition with the FJSP-W-specific worker
    # features so the very first iteration already observes worker load.
    orchestrator.state_vars = list(DEFAULT_STATE_VARS) + ["w_idle", "w_util"]
    orchestrator._apply_new_definitions(orchestrator.state_vars, orchestrator.sub_goals, orchestrator.sub_goal_weights)

    orchestrator.run(args.iterations)


if __name__ == "__main__":
    main()
