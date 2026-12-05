from __future__ import annotations

import argparse
from fnmatch import fnmatch
from typing import Any, Callable
import numpy as np

from src.alns_solver import solve_instance as solve_alns_instance
from src.llm4a3c_solver import solve_instance as solve_llm4a3c_instance
from src.llm_cpms import solve_instance as solve_llm_cpms_instance
from src.mealpy_solver import solve_instance as solve_mealpy_instance
from src.ortools_solver import solve_instance as solve_ortools_instance
from src.pymoo_solver import solve_instance as solve_pymoo_instance
from util.encoding import WorkerEncoding
from util.evaluation import makespan, minizinc_score, translate
from util.greedy_solver import GreedyFJSSPWSolver
from util.load_benchmarks import load_fjssp_w, load_fjssp
from util.visualization import visualize_gaps


def select_instances(instances: dict[str, Any], instances_pattern: str, max_instances: int | None = None) -> dict[str, Any]:
    if instances_pattern:
        wildcard = instances_pattern.split("/")[-1]
        instances = {name: enc for name, enc in instances.items() if fnmatch(f"{name}.fjs", wildcard)}

    if max_instances is not None and max_instances >= 0:
        selected_names = sorted(instances.keys())[:max_instances]
        instances = {name: instances[name] for name in selected_names}

    return instances


def run_greedy(encoding: Any) -> float:
    greedy_solver = GreedyFJSSPWSolver(encoding.durations(), encoding.job_sequence())
    sequence, machines, workers = greedy_solver.solve()
    start_times, machines, workers = translate(sequence, machines, workers, encoding.durations())
    return float(makespan(start_times, machines, workers, encoding.durations()))


def to_worker_encoding(encoding: Any) -> WorkerEncoding:
    durations = encoding.durations()
    job_sequence = list(encoding.job_sequence())

    if len(durations.shape) == 3:
        worker_durations = np.asarray(durations, dtype=int)
    else:
        n_ops, n_machines = durations.shape
        worker_durations = np.zeros((n_ops, n_machines, 1), dtype=int)
        for op in range(n_ops):
            for machine in range(n_machines):
                worker_durations[op, machine, 0] = int(durations[op, machine])

    filtered_job_sequence: list[int] = []
    filtered_rows: list[np.ndarray] = []
    max_ops = min(len(worker_durations), len(job_sequence))
    for op in range(max_ops):
        job = job_sequence[op]
        if job is None:
            continue
        row = worker_durations[op]
        if not np.any(row > 0):
            continue
        filtered_job_sequence.append(int(job))
        filtered_rows.append(row)

    if len(filtered_rows) == 0:
        raise ValueError("No feasible operations found after normalization")

    normalized_durations = np.asarray(filtered_rows, dtype=int)
    return WorkerEncoding(normalized_durations, filtered_job_sequence)


def normalize_instances_for_pipeline(instances: dict[str, Any]) -> dict[str, WorkerEncoding]:
    normalized: dict[str, WorkerEncoding] = {}
    for name, encoding in instances.items():
        normalized[name] = to_worker_encoding(encoding)
    return normalized


def _best_over_runs(args: argparse.Namespace, run_once: Callable[[int], float]) -> float:
    best = float("inf")
    for run_idx in range(args.runs):
        best = min(best, run_once(args.seed + run_idx))
    return best


def _run_pymoo(encoding: Any, args: argparse.Namespace, algorithm: str, seed: int) -> float:
    return solve_pymoo_instance(encoding=encoding, algorithm_name=algorithm, n_gen=args.n_gen, pop_size=args.pop_size, seed=seed).makespan


def _run_alns(encoding: Any, args: argparse.Namespace, seed: int) -> float:
    return solve_alns_instance(encoding=encoding, n_iterations=args.alns_iterations, seed=seed).makespan


def _run_ortools(encoding: Any, args: argparse.Namespace, seed: int) -> float:
    return solve_ortools_instance(encoding=encoding, time_limit_s=args.ortools_time_limit_s, num_workers=args.ortools_num_workers, seed=seed).makespan


def _run_mealpy(encoding: Any, args: argparse.Namespace, method: str, seed: int) -> float:
    return solve_mealpy_instance(encoding=encoding, method=method, epoch=args.mealpy_epoch, pop_size=args.mealpy_pop_size, seed=seed)


def _run_llm4a3c(encoding: Any, args: argparse.Namespace, instance_name: str, seed: int) -> float:
    return solve_llm4a3c_instance(encoding=encoding, n_iterations=args.llm4a3c_iterations, episodes_per_iteration=args.llm4a3c_episodes, use_llm=not args.llm4a3c_no_llm, ollama_model=args.llm4a3c_ollama_model, ollama_host=args.llm4a3c_ollama_host, seed=seed, instance_name=instance_name).makespan


def _run_llm_cpms(encoding: Any, args: argparse.Namespace, seed: int) -> Any:
    return solve_llm_cpms_instance(
        encoding=encoding,
        n_iterations=args.llm_cpms_iterations,
        ea_generations_per_iteration=args.llm_cpms_generations_per_iteration,
        pop_size=args.llm_cpms_pop_size,
        use_llm=not args.llm_cpms_no_llm,
        ollama_model=args.llm_cpms_ollama_model,
        ollama_host=args.llm_cpms_ollama_host,
        seed=seed,
        elite_frac=args.llm_cpms_elite_frac,
        immigrant_frac=args.llm_cpms_immigrant_frac,
        mutation_prob=args.llm_cpms_mutation_prob,
        mutation_sigma=args.llm_cpms_mutation_sigma,
        local_search_trials=args.llm_cpms_local_search_trials,
        use_cp_lns=not args.llm_cpms_no_cp_lns,
        cp_lns_time_limit=args.llm_cpms_cp_lns_time_limit,
        controller_mode=args.llm_cpms_controller_mode,
        robust=args.llm_cpms_robust,
        robust_n_simulations=args.llm_cpms_robust_sims,
        robust_uncertainty_factor=args.llm_cpms_robust_factor,
        robust_uncertainty_offset=args.llm_cpms_robust_offset,
        robust_uncertainty_source=args.llm_cpms_robust_source,
        robust_machine_breakdowns=args.llm_cpms_robust_machine_breakdowns,
        robust_worker_unavailabilities=args.llm_cpms_robust_worker_unavailabilities,
        robust_risk_z=args.llm_cpms_robust_risk_z,
        robust_n_elites=args.llm_cpms_robust_elites,
    )


def run_experiment(instances: dict[str, Any], args: argparse.Namespace, include_greedy: bool) -> dict[str, dict[str, float]]:
    mealpy_keys = [f"mealpy-{m.lower()}" for m in args.mealpy_methods]
    results: dict[str, dict[str, float]] = {}
    if include_greedy:
        results["greedy"] = {}
    for algorithm in args.algorithms:
        results[algorithm] = {}
    if args.include_alns:
        results["alns"] = {}
    if args.include_ortools:
        results["ortools"] = {}
    if args.include_llm4a3c:
        results["llm4a3c"] = {}
    if args.include_llm_cpms:
        results["llm_cpms"] = {}
    if args.include_mealpy:
        for key in mealpy_keys:
            results[key] = {}

    for instance_name, encoding in instances.items():
        print(f"[instance] {instance_name}")
        if include_greedy:
            results["greedy"][instance_name] = run_greedy(encoding)
            print(f"  greedy: {results['greedy'][instance_name]:.2f}")

        for algorithm in args.algorithms:
            best = _best_over_runs(args, lambda seed: _run_pymoo(encoding, args, algorithm, seed))
            results[algorithm][instance_name] = best
            print(f"  {algorithm}: {best:.2f}")

        if args.include_alns:
            best = _best_over_runs(args, lambda seed: _run_alns(encoding, args, seed))
            results["alns"][instance_name] = best
            print(f"  alns: {best:.2f}")

        if args.include_ortools:
            best = _best_over_runs(args, lambda seed: _run_ortools(encoding, args, seed))
            results["ortools"][instance_name] = best
            print(f"  ortools: {best:.2f}")

        if args.include_mealpy:
            for method, key in zip(args.mealpy_methods, mealpy_keys):
                best = _best_over_runs(args, lambda seed: _run_mealpy(encoding, args, method, seed))
                results[key][instance_name] = best
                print(f"  {key}: {best:.2f}")

        if args.include_llm4a3c:
            best = _best_over_runs(args, lambda seed: _run_llm4a3c(encoding, args, instance_name, seed))
            results["llm4a3c"][instance_name] = best
            print(f"  llm4a3c: {best:.2f}")

        if args.include_llm_cpms:
            best_res = None
            best_key = float("inf")
            for run_idx in range(args.runs):
                res = _run_llm_cpms(encoding, args, args.seed + run_idx)
                if args.llm_cpms_robust and res.robust_mean is not None and res.robust_stdev is not None:
                    key = res.robust_mean + args.llm_cpms_robust_risk_z * res.robust_stdev
                else:
                    key = res.makespan
                if key < best_key:
                    best_key = key
                    best_res = res

            results["llm_cpms"][instance_name] = best_res.makespan
            if args.llm_cpms_robust and best_res.robust_mean is not None:
                print(
                    f"  llm_cpms: cmax={best_res.makespan:.2f} | "
                    f"J_rob={best_key:.2f} (mean={best_res.robust_mean:.2f}, "
                    f"std={best_res.robust_stdev:.2f}, ratio={best_res.robust_ratio:.3f})"
                )
            else:
                print(f"  llm_cpms: {best_res.makespan:.2f}")

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the LLM-CPMS solver on FJSSP-W/FJSSP benchmarks, optionally against baseline solvers.")
    parser.add_argument("--problem-type", type=str, choices=["fjssp", "fjssp-w"], default="fjssp-w", help="Problem type to load.")
    parser.add_argument("--instances-pattern", type=str, default="instances/fjssp-w/*.fjs", help="Glob pattern for FJSSP-W instance files.")
    parser.add_argument("--max-instances", type=int, default=-1, help="Maximum number of instances to run (set -1 for all).")
    parser.add_argument("--algorithms", nargs="*", default=["ga", "de", "pso"], help="pymoo algorithms to run. Supported: ga, de, pso")
    parser.add_argument("--include-alns", action="store_true", help="Include ALNS in the comparison.")
    parser.add_argument("--include-mealpy", action="store_true", help="Include MEALPY optimizers in the comparison.")
    parser.add_argument("--include-ortools", action="store_true", help="Include OR-Tools CP-SAT solver in the comparison.")
    parser.add_argument("--include-llm4a3c", action="store_true", help="Include LLM4A3C solver in the comparison.")
    parser.add_argument("--include-llm-cpms", action="store_true", help="Include LLM-CPMS solver in the comparison.")
    parser.add_argument("--only-llm4a3c", action="store_true", help="Run only LLM4A3C (skip greedy, pymoo, ALNS, MEALPY, OR-Tools).")
    parser.add_argument("--only-llm-cpms", action="store_true", help="Run only LLM-CPMS (skip greedy, pymoo, ALNS, MEALPY, OR-Tools, LLM4A3C).")
    parser.add_argument("--n-gen", type=int, default=150, help="Generations per run.")
    parser.add_argument("--pop-size", type=int, default=80, help="Population size.")
    parser.add_argument("--alns-iterations", type=int, default=2000, help="ALNS iterations per run.")
    parser.add_argument("--mealpy-methods", nargs="+", default=["SA", "TS"], help="MEALPY methods to run (supported here: SA, TS, HC).")
    parser.add_argument("--mealpy-epoch", type=int, default=400, help="MEALPY optimizer epochs/iterations.")
    parser.add_argument("--mealpy-pop-size", type=int, default=50, help="MEALPY population size when applicable.")
    parser.add_argument("--ortools-time-limit-s", type=float, default=1200.0, help="OR-Tools CP-SAT time limit in seconds per run.")
    parser.add_argument("--ortools-num-workers", type=int, default=8, help="OR-Tools CP-SAT search workers.")
    parser.add_argument("--llm4a3c-iterations", type=int, default=5, help="LLM4A3C closed-loop iterations per run.")
    parser.add_argument("--llm4a3c-episodes", type=int, default=10, help="Episodes per LLM4A3C iteration.")
    parser.add_argument("--llm4a3c-no-llm", action="store_true", help="Use plain A3C baseline (disable LLM refinement) inside LLM4A3C module.")
    parser.add_argument("--llm4a3c-ollama-model", type=str, default="llama3.2", help="Ollama model name for LLM4A3C refinement.")
    parser.add_argument("--llm4a3c-ollama-host", type=str, default="http://localhost:11434", help="Ollama host URL for LLM4A3C refinement.")
    parser.add_argument("--llm-cpms-iterations", type=int, default=10, help="Closed-loop iterations for LLM-CPMS.")
    parser.add_argument("--llm-cpms-generations-per-iteration", type=int, default=20, help="EA generations per LLM-CPMS iteration.")
    parser.add_argument("--llm-cpms-pop-size", type=int, default=80, help="Population size for LLM-CPMS.")
    parser.add_argument("--llm-cpms-elite-frac", type=float, default=0.10, help="Fraction of elites retained in LLM-CPMS.")
    parser.add_argument("--llm-cpms-immigrant-frac", type=float, default=0.06, help="Fraction of random immigrants in LLM-CPMS.")
    parser.add_argument("--llm-cpms-mutation-prob", type=float, default=0.16, help="Mutation probability in LLM-CPMS.")
    parser.add_argument("--llm-cpms-mutation-sigma", type=float, default=0.055, help="Gaussian mutation sigma in LLM-CPMS.")
    parser.add_argument("--llm-cpms-local-search-trials", type=int, default=8, help="Local refinement trials per elite in LLM-CPMS.")
    parser.add_argument("--llm-cpms-no-llm", action="store_true", help="Disable LLM controller for LLM-CPMS (uses adaptive/random controller based on --llm-cpms-controller-mode).")
    parser.add_argument("--llm-cpms-ollama-model", type=str, default="llama3.2", help="Ollama model name for LLM-CPMS controller.")
    parser.add_argument("--llm-cpms-ollama-host", type=str, default="http://localhost:11434", help="Ollama host URL for LLM-CPMS controller.")
    parser.add_argument("--llm-cpms-no-cp-lns", action="store_true", help="Disable CP-LNS intensification in LLM-CPMS.")
    parser.add_argument("--llm-cpms-cp-lns-time-limit", type=float, default=2.0, help="CP-LNS time limit (seconds) per call in LLM-CPMS.")
    parser.add_argument("--llm-cpms-controller-mode", type=str, choices=["llm", "adaptive", "random"], default="llm", help="Controller mode for LLM-CPMS.")
    parser.add_argument("--llm-cpms-robust", action="store_true", help="Enable risk-aware robust selection in LLM-CPMS.")
    parser.add_argument("--llm-cpms-robust-sims", type=int, default=30, help="Monte-Carlo simulations per elite.")
    parser.add_argument("--llm-cpms-robust-factor", type=float, default=2.0, help="Uncertainty factor (lower = more severe).")
    parser.add_argument("--llm-cpms-robust-offset", type=float, default=1.0, help="Uncertainty offset.")
    parser.add_argument("--llm-cpms-robust-source", type=str, choices=["worker", "machine"], default="worker", help="Primary uncertainty source.")
    parser.add_argument("--llm-cpms-robust-machine-breakdowns", action="store_true", help="Include machine breakdowns in simulation.")
    parser.add_argument("--llm-cpms-robust-worker-unavailabilities", action="store_true", help="Include worker unavailabilities in simulation.")
    parser.add_argument("--llm-cpms-robust-risk-z", type=float, default=1.0, help="Risk-aversion coefficient z in mean + z * stdev.")
    parser.add_argument("--llm-cpms-robust-elites", type=int, default=5, help="Number of top elites evaluated for robustness per iteration.")
    parser.add_argument("--runs", type=int, default=3, help="Independent runs per algorithm-instance pair; best makespan is kept.")
    parser.add_argument("--seed", type=int, default=1, help="Base random seed.")
    parser.add_argument("--no-plot", action="store_true", help="Skip matplotlib visualization at the end of the run.")
    return parser.parse_args()


def _apply_only_flags(args: argparse.Namespace) -> None:
    if args.only_llm4a3c:
        args.include_llm4a3c = True
        args.include_llm_cpms = False
        args.include_alns = False
        args.include_mealpy = False
        args.include_ortools = False
        args.algorithms = []

    if args.only_llm_cpms:
        args.include_llm_cpms = True
        args.include_llm4a3c = False
        args.include_alns = False
        args.include_mealpy = False
        args.include_ortools = False
        args.algorithms = []


def main() -> None:
    args = parse_args()
    include_greedy = not (args.only_llm4a3c or args.only_llm_cpms)
    _apply_only_flags(args)

    instances = load_fjssp_w(bounds={}) if args.problem_type == "fjssp-w" else load_fjssp(bounds={})
    instances = normalize_instances_for_pipeline(instances)
    instances = select_instances(instances, args.instances_pattern, args.max_instances)
    if not instances:
        raise RuntimeError(f"No instances found after filtering with pattern: {args.instances_pattern}")

    results = run_experiment(instances, args, include_greedy)

    print("\nMiniZinc-like score (higher is better):")
    scores = minizinc_score(results, ignoreCompletionTime=True)
    for solver, score in sorted(scores.items(), key=lambda item: item[1], reverse=True):
        print(f"  {solver}: {score:.2f}")

    if not args.no_plot:
        visualize_gaps(results, title="Makespan", n_instances=len(instances), x_lim_ub=1.0)


if __name__ == "__main__":
    main()
