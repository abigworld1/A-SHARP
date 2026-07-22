# A♯ (Adaptive Safe HAven Retreat Planner)

Research artifact for the paper:

> Taisei Hirayama, Kohei Yoshida, Hiroki Sakaji, and Itsuki Noda.
>
> **Dynamic Haven Selection for Multi-Agent Pickup and Delivery in Constrained Warehouses.**
>
> CAIPI/PRL at IJCAI-ECAI 2026.

A♯ extends the fixed-Haven SHARP baseline by selecting an available retreat Haven at task-assignment time. The artifact contains the simulator, planner implementations, machine-readable maps, paired-task generator, experiment runner, analysis scripts, and generated plots used in the paper.

<p align="center">
  <img src="ST-MAPD-anime.gif" alt="Animation of a multi-agent pickup-and-delivery run in the warehouse environment" width="960">
</p>

## Terms of Use

This source code is provided for evaluation and research purposes only.
Commercial use, redistribution, and use in competing products are prohibited without prior written permission.
No patent license is granted.

See [`LICENSE`](LICENSE) for the repository terms. This repository is source-available for research evaluation; it is not distributed under an open-source license.

## Repository Contents

- `main_single.py`: simulator and command-line entry point.
- `tasks_generator.py`: deterministic paired-task schedule generator.
- `run_experiment.sh`: complete 72,000-run experiment sweep.
- `run_single_algo_comparison_job.sh`: one-run experiment helper.
- `analyze_algo_comparison_results.py`: aggregate statistics and plot generation.
- `summarize_paper_results.py`: exact reproduction of the paper's SHARP/A♯ effect-summary table.
- `verify_haven_conditions.py`: verification of the Haven structure conditions.
- `map/`: the four machine-readable ASCII grid maps used in the paper.
- `pictures/`: rendered versions of the maps.
- `plots/`: figures generated from the reported experiment.
- `results/`: machine-readable per-run and aggregate results, when included in the release.
- `Dockerfile.cpu`, `docker-compose.yml`, and `requirements-cpu.txt`: reproducible CPU environment.

## Reproduction Parameters

The full sweep uses:

- maps: `well-formed`, `narrow-bicon`, `narrow-bicon-de`, and `tree`;
- agent counts: 5, 10, 15, 20, 25, and 30;
- task generation rates: 0.5, 1.0, 1.5, 2.0, 2.5, and 3.0;
- algorithms: TP, PIBT, PIBTTP-TA, SHARP, and A♯;
- 100 paired seeds per configuration: 1001 through 1100;
- task releases at timesteps 0 through 300;
- maximum 10,000 simulation timesteps and 3,000 seconds wall-clock time per run.

For a fixed map, task rate, and seed, `tasks_generator.py` creates one JSON schedule that is replayed by every agent-count/algorithm configuration. The sweep therefore contains 2,400 unique schedule files, 14,400 paired map/agent-count/task-rate/seed cases, and five algorithms per case, for 72,000 runs. Within each paired case, every algorithm receives the same task sequence.

## Quickstart with Docker

```bash
docker compose build cpu
docker compose run --rm cpu bash
```

Run the remaining commands inside the container from `/sharp`.

## Verify the Maps

```bash
python verify_haven_conditions.py --compute-diameter map/*.txt
```

This checks that the core graph is connected, every Haven is adjacent to the core, and every task endpoint belongs to the core. It also reports the core diameter used to set the SIPP segment horizon.

## Reproduce a Paired Example

Generate one task schedule:

```bash
mkdir -p demo
python tasks_generator.py \
  --map map/tree.txt \
  --task-spawn-prob 1.0 \
  --max-generation-time 30 \
  --max-timesteps 1000 \
  --seed 1001 \
  --output demo/tree_prob1.0_seed1001.json \
  --force
```

Replay that schedule with the fixed-Haven baseline and A♯:

```bash
python main_single.py \
  --algo sharp \
  --map map/tree.txt \
  --num-agents 10 \
  --task-spawn-prob 1.0 \
  --max-generation-time 30 \
  --max-timesteps 1000 \
  --window 1 \
  --seed 1001 \
  --tasks-file demo/tree_prob1.0_seed1001.json \
  --start-policy exclusive \
  --log-level ERROR \
  --metrics-path demo/sharp.json

python main_single.py \
  --algo adaptive-sharp \
  --map map/tree.txt \
  --num-agents 10 \
  --task-spawn-prob 1.0 \
  --max-generation-time 30 \
  --max-timesteps 1000 \
  --window 1 \
  --seed 1001 \
  --tasks-file demo/tree_prob1.0_seed1001.json \
  --start-policy exclusive \
  --log-level ERROR \
  --metrics-path demo/adaptive-sharp.json
```

The two JSON files contain collision checks, success status, task metrics, and computation-time measurements.

## Full Experiment Sweep

The full 72,000-run sweep can take a long time. The reported host exposed 24 logical processors; for example:

```bash
bash run_experiment.sh --jobs 24
```

The runner first creates deterministic JSON task schedules under `experiments/<timestamp>_algo_comparison/tasks/`, then writes per-run metrics and an aggregate CSV under the same experiment directory. For a limited execution check, use:

```bash
bash run_experiment.sh --jobs 4 --limit-jobs 20
```

The limited mode still generates the complete deterministic schedule set before running only the requested number of jobs.

## Regenerate Statistics and Plots

From a completed experiment directory:

```bash
python analyze_algo_comparison_results.py \
  experiments/<timestamp>_algo_comparison
```

From the released per-run CSV:

```bash
mkdir -p reproduced
python analyze_algo_comparison_results.py \
  --csv results/algo_comparison_runs_all.csv \
  --output-dir reproduced
```

Reproduce the configuration-level effect-summary table reported in the paper:

```bash
python summarize_paper_results.py
```

The script validates the 72,000-row input, excludes configurations without a Haven surplus (`|A| < |H|`), pairs SHARP and adaptive-SHARP runs by random seed, applies two-sided Wilcoxon signed-rank tests, and applies Holm correction across all 138 configurations separately for makespan and service time. It prints the eight paper-table rows and writes 276 configuration-metric rows to `results/paper_effect_summary.csv`. The per-run CSV used by the authors has SHA-256 checksum `f109648c95d3f70e723fd2bbbfc3083a3a535aa1e31bd4135d8b8e44205f23c3`.

Reported runtime values are implementation- and machine-dependent. Task performance and paired statistical comparisons should be reproduced using the same maps, schedules, parameters, and algorithm versions recorded above.

## Optional C++ Acceleration

The reported algorithms can also use the optional C++ SIPP extension:

```bash
python setup_sharp_cpp.py build_ext --inplace
python main_single.py --algo adaptive-sharp-cpp
```
