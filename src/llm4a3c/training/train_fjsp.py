"""Example: train LLM4A3C (and, for comparison, plain A3C) on FJSP.

Usage:
    python -m training.train_fjsp --n-jobs 15 --n-machines 15 --iterations 20

Requires a local Ollama server (`ollama serve`) with a model pulled,
e.g. `ollama pull llama3.2`, for the LLM4A3C run. The plain-A3C
baseline (`--no-llm`) does not need Ollama at all.
"""
from __future__ import annotations

import argparse
import logging

from llm.ollama_client import OllamaClient, OllamaConfig
from problems.instance import generate_fjsp_instance
from rl.a3c import A3CConfig
from training.orchestrator import LLM4A3COrchestrator


def build_instance_pool(n_jobs: int, n_machines: int, pool_size: int, seed: int, due_date_tightness: float):
    return [
        generate_fjsp_instance(
            n_jobs=n_jobs,
            n_machines=n_machines,
            ops_per_job=(2, 8),
            due_date_tightness=due_date_tightness,
            seed=seed + k,
            name=f"fjsp_{n_jobs}x{n_machines}_seed{seed + k}",
        )
        for k in range(pool_size)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-jobs", type=int, default=15)
    parser.add_argument("--n-machines", type=int, default=15)
    parser.add_argument("--pool-size", type=int, default=8, help="number of resampled instances trained over")
    parser.add_argument("--iterations", type=int, default=20, help="number of LLM4A3C closed-loop iterations")
    parser.add_argument("--episodes-per-iteration", type=int, default=20)
    parser.add_argument("--due-date-tightness", type=float, default=1.5, help="f; halve for the 'urgent order' scenario (S2)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ollama-model", type=str, default="llama3.2")
    parser.add_argument("--ollama-host", type=str, default="http://localhost:11434")
    parser.add_argument("--no-llm", action="store_true", help="run the plain-A3C baseline instead of LLM4A3C")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    instances = build_instance_pool(args.n_jobs, args.n_machines, args.pool_size, args.seed, args.due_date_tightness)

    ollama = OllamaClient(OllamaConfig(model=args.ollama_model, host=args.ollama_host))
    if not args.no_llm and not ollama.is_reachable():
        logging.warning(
            "Ollama server not reachable at %s -- definition generation will fall back to "
            "'keep current definition' every iteration until it becomes reachable.",
            args.ollama_host,
        )

    orchestrator = LLM4A3COrchestrator(
        instances=instances,
        problem_name="FJSP",
        a3c_config=A3CConfig(n_parallel_envs=min(4, args.pool_size)),
        ollama=ollama,
        episodes_per_iteration=args.episodes_per_iteration,
        use_llm=not args.no_llm,
    )
    orchestrator.run(args.iterations)


if __name__ == "__main__":
    main()
