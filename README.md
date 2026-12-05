# FJSSP-W: LLM-CPMS Solver

This repository accompanies a research paper introducing **LLM-CPMS**, an LLM-guided Cooperative Memetic Search algorithm for the Flexible Job Shop Scheduling Problem with Worker Flexibility (FJSSP-W).

The implementation builds on the [FJSSP-W-Competition](https://github.com/jrc-rodec/FJSSP-W-Competition) benchmarking environment, reusing its instance-loading, evaluation, and visualization utilities in [`util/`](util/). It extends the original environment with [`main.py`](main.py), a single entry point for running experiments, and a collection of solvers in [`src/`](src/) for comparative evaluation.

## Repository Structure

### Main Algorithm

The proposed LLM-CPMS implementation is located in [`src/llm_cpms/`](src/llm_cpms/).

The implementation is organized into three main modules:

- **`schedule.py`** – Schedule decoding and evaluation, including critical-path analysis.
- **`operators.py`** – Genetic operators, semantic neighborhoods, and CP-SAT-based Large Neighborhood Search (LNS).
- **`solver.py`** – LLM-CPMS controller, main search loop, and public API.

### Baselines and Ablations

The repository includes the following algorithms for comparison:

| Solver | Implementation | Description |
|---|---|---|
| Greedy heuristic | [`util/greedy_solver.py`](util/greedy_solver.py) | Greedy constructive heuristic |
| GA, DE, PSO | [`src/pymoo_solver.py`](src/pymoo_solver.py) | Population-based metaheuristics implemented using pymoo |
| ALNS | [`src/alns_solver.py`](src/alns_solver.py) | Adaptive Large Neighborhood Search |
| MEALPY | [`src/mealpy_solver.py`](src/mealpy_solver.py) | Metaheuristic algorithms from MEALPY |
| CP-SAT | [`src/ortools_solver.py`](src/ortools_solver.py) | Exact optimization solver using Google OR-Tools |
| LLM4A3C | [`src/llm4a3c_solver.py`](src/llm4a3c_solver.py) | Prior LLM-guided solver, reimplemented based on Hong & Li (2026) |

## Installation

**Requirements:** Python 3.11 or later.

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Optional Dependencies

**Ollama (LLM-CPMS controller)**

LLM-CPMS can optionally use a locally hosted LLM through [Ollama](https://ollama.com).

Start the Ollama service and download the default model:

```bash
ollama serve
ollama pull llama3.2
```

If Ollama is unavailable or you want to run the non-LLM ablation, use:

```bash
--llm-cpms-no-llm
```

**LLM4A3C baseline**

LLM4A3C requires additional dependencies, including PyTorch. Install them only if you intend to run this baseline:

```bash
pip install -r src/llm4a3c/requirements.txt
```

## Reproducing Experiments

All experiments can be executed through [`main.py`](main.py).

The script loads FJSSP-W or FJSSP benchmark instances, runs the selected solvers, reports per-instance makespans and a MiniZinc-style aggregate score, and generates gap and empirical cumulative distribution function (ECDF) plots.

### Run LLM-CPMS Only

Run the proposed algorithm on a small subset of instances without using an LLM:

```bash
python main.py --only-llm-cpms --max-instances 5 --llm-cpms-no-llm --no-plot
```

### Run LLM-CPMS with the LLM Controller

This requires Ollama to be running with the configured model available:

```bash
python main.py --only-llm-cpms --max-instances 5
```

### Run LLM-CPMS with All Baselines

Run the proposed algorithm alongside the available baselines on the full benchmark set:

```bash
python main.py \
    --include-alns \
    --include-mealpy \
    --include-ortools \
    --include-llm-cpms
```

## Configuration and Ablation Studies

Run the following command to see all available options:

```bash
python main.py --help
```

The LLM-CPMS implementation supports several controller configurations and ablation settings:

| Option | Description |
|---|---|
| `--llm-cpms-controller-mode llm` | Use the LLM-based controller |
| `--llm-cpms-controller-mode adaptive` | Use the adaptive controller |
| `--llm-cpms-controller-mode random` | Use a random controller |
| `--llm-cpms-no-cp-lns` | Disable CP-SAT-based Large Neighborhood Search |
| `--llm-cpms-no-llm` | Disable LLM calls and run the non-LLM variant |

For larger FJSSP-W instances, the OR-Tools CP-SAT solver may require a longer time limit to find feasible solutions. This is particularly relevant for instances with many machine-worker combinations. Adjust the `--ortools-time-limit-s` option accordingly.

## Notes

- The default installation does not require PyTorch unless the LLM4A3C baseline is used.
- The LLM-CPMS algorithm can run without Ollama using the `--llm-cpms-no-llm` option.
- For reproducible comparisons, use consistent benchmark instances and computational time limits across solvers.