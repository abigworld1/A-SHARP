#!/bin/bash

set -euo pipefail

usage() {
    cat <<USAGE
Usage: $(basename "$0") [--jobs N] [--limit-jobs N]
  --jobs, -j    Maximum number of experiments to run in parallel (default: number of CPU cores)
  --limit-jobs  Stop after launching N jobs (for quick smoke tests)
  --help, -h    Show this help message
USAGE
}

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "$SCRIPT_DIR"

DEFAULT_PARALLEL_JOBS=$(command -v nproc >/dev/null 2>&1 && nproc || echo 1)
PARALLEL_JOBS=$DEFAULT_PARALLEL_JOBS
JOB_LIMIT=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --jobs|-j)
            if [[ $# -lt 2 ]]; then
                echo "Error: --jobs requires a numeric argument" >&2
                exit 1
            fi
            PARALLEL_JOBS="$2"
            shift 2
            ;;
        --limit-jobs)
            if [[ $# -lt 2 ]]; then
                echo "Error: --limit-jobs requires a numeric argument" >&2
                exit 1
            fi
            JOB_LIMIT="$2"
            shift 2
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage
            exit 1
            ;;
    esac
done

if ! [[ "$PARALLEL_JOBS" =~ ^[0-9]+$ ]]; then
    echo "Error: --jobs argument must be a positive integer" >&2
    exit 1
fi
if ! [[ "$JOB_LIMIT" =~ ^[0-9]+$ ]]; then
    echo "Error: --limit-jobs argument must be a non-negative integer" >&2
    exit 1
fi
if [ "$PARALLEL_JOBS" -lt 1 ]; then
    PARALLEL_JOBS=1
fi

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
MAP_FILES=(
    "map/well-formed.txt"
    "map/narrow-bicon.txt"
    "map/narrow-bicon-de.txt"
    "map/tree.txt"
)
BASE_SEED=1000
NUM_RUNS=100
MAX_TIMESTEPS=10000
MAX_GENERATION_TIME=300
WINDOW_SIZE=1

NUM_AGENTS_VALUES=(30 25 20 15 10 5)
TASK_SPAWN_PROBS=(3.0 2.5 2.0 1.5 1.0 0.5)
ALGORITHMS=("tp" "pibt" "pibttp-ta" "sharp" "adaptive-sharp")
MAX_RUN_TIME=3000  # Maximum wall time in seconds for any algorithm

# --------------------------------------------------------------------------- #
# Derived paths
# --------------------------------------------------------------------------- #
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
EXPERIMENT_DIR="experiments/${TIMESTAMP}_algo_comparison"
TASKS_DIR="${EXPERIMENT_DIR}/tasks"
RESULTS_DIR="${EXPERIMENT_DIR}/results"
LOG_ROOT="${EXPERIMENT_DIR}/logs"
AGGREGATED_RESULTS_CSV="${EXPERIMENT_DIR}/all_results.csv"
EXPERIMENT_LOG="${EXPERIMENT_DIR}/experiment_log.txt"
JOB_LIST_FILE="${EXPERIMENT_DIR}/job_list.tsv"

mkdir -p "$TASKS_DIR" "$RESULTS_DIR" "$LOG_ROOT"
> "$JOB_LIST_FILE"

RUN_SINGLE_JOB_SCRIPT="$SCRIPT_DIR/run_single_algo_comparison_job.sh"
if [ ! -f "$RUN_SINGLE_JOB_SCRIPT" ] || [ ! -r "$RUN_SINGLE_JOB_SCRIPT" ]; then
    echo "Error: helper script not found or not readable: $RUN_SINGLE_JOB_SCRIPT" >&2
    exit 1
fi

TOTAL_EXPERIMENTS=$(( ${#MAP_FILES[@]} * ${#NUM_AGENTS_VALUES[@]} * ${#TASK_SPAWN_PROBS[@]} * ${#ALGORITHMS[@]} * NUM_RUNS ))

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
append_metrics_to_csv() {
    local csv_path="$1"
    local metrics_path="$2"
    local config_name="$3"
    local map_name="$4"
    local num_agents="$5"
    local spawn_prob="$6"
    local algo="$7"
    local run_index="$8"
    local seed="$9"
    local run_time="${10}"
    local status="${11}"

    python - <<'PY' "$csv_path" "$metrics_path" "$config_name" "$map_name" "$num_agents" "$spawn_prob" "$algo" "$run_index" "$seed" "$run_time" "$status"
import csv
import json
import math
import os
import sys
from collections import OrderedDict

(
    csv_path,
    metrics_path,
    config_name,
    map_name,
    num_agents,
    spawn_prob,
    algo,
    run_index,
    seed,
    run_time,
    status,
) = sys.argv[1:]

if os.path.exists(metrics_path):
    with open(metrics_path, "r", encoding="utf-8") as fh:
        metrics = json.load(fh)
else:
    metrics = {}

row = OrderedDict()
row["config_name"] = config_name
row["map_name"] = map_name
row["num_agents"] = int(num_agents)
row["task_spawn_prob"] = float(spawn_prob)
row["algorithm"] = algo
row["run_index"] = int(run_index)
row["random_seed"] = int(seed)
row["status"] = status
try:
    row["run_wall_time_seconds"] = float(run_time)
except ValueError:
    row["run_wall_time_seconds"] = math.nan

for key in sorted(metrics.keys()):
    value = metrics[key]
    if isinstance(value, (dict, list)):
        row[f"metrics_{key}"] = json.dumps(value, ensure_ascii=False)
    else:
        row[f"metrics_{key}"] = value

fieldnames = list(row.keys())

if not os.path.exists(csv_path):
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(row)
else:
    with open(csv_path, "r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        existing_fieldnames = reader.fieldnames or []
        existing_rows = list(reader)

    new_fields = [name for name in fieldnames if name not in existing_fieldnames]
    if new_fields:
        merged_header = existing_fieldnames + new_fields
        with open(csv_path + ".tmp", "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=merged_header)
            writer.writeheader()
            for existing_row in existing_rows:
                writer.writerow(existing_row)
            writer.writerow(row)
        os.replace(csv_path + ".tmp", csv_path)
    else:
        with open(csv_path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=existing_fieldnames)
            writer.writerow(row)
PY
}

write_header() {
    {
        echo "=== Algorithm Comparison Experiment Configuration ==="
        echo "Date: $(date)"
        echo "Maps: ${MAP_FILES[*]}"
        echo "Base seed: $BASE_SEED"
        echo "Runs per configuration: $NUM_RUNS"
        echo "Max timesteps: $MAX_TIMESTEPS"
        echo "Max generation time: $MAX_GENERATION_TIME"
        echo "Window size: $WINDOW_SIZE"
        echo "NUM_AGENTS: ${NUM_AGENTS_VALUES[*]}"
        echo "TASK_SPAWN_PROBS: ${TASK_SPAWN_PROBS[*]}"
        echo "ALGORITHMS: ${ALGORITHMS[*]}"
        echo "Parallel jobs: $PARALLEL_JOBS"
        echo "Total experiments: $TOTAL_EXPERIMENTS"
        echo ""
        echo "Termination policy:"
        echo "  - All algorithms use the same timeout: ${MAX_RUN_TIME}s"
        echo "  - Timeout/failure rate becomes a key performance metric"
        echo ""
    } > "$EXPERIMENT_LOG"
}

estimate_eta() {
    local total_elapsed="$1"
    local completed="$2"
    local total="$3"

    if [ "$completed" -le 0 ]; then
        echo "N/A"
        return
    fi

    # Use bc for floating-point division to avoid truncation to 0
    # when total_elapsed < completed
    local avg_time=$(echo "scale=2; $total_elapsed / $completed" | bc)
    local remaining=$(( total - completed ))
    local eta_seconds=$(echo "scale=0; ($avg_time * $remaining) / 1" | bc)
    local eta_minutes=$(( eta_seconds / 60 ))
    local eta_hours=$(( eta_minutes / 60 ))
    eta_minutes=$(( eta_minutes % 60 ))

    if [ "$eta_hours" -gt 0 ]; then
        printf "%dh %dm" "$eta_hours" "$eta_minutes"
    else
        printf "%dm" "$eta_minutes"
    fi
}

extract_map_name() {
    local map_path="$1"
    local basename
    basename=$(basename "$map_path" .txt)
    echo "${basename#simple-}"
}

read_summary_value() {
    local summary_file="$1"
    local key="$2"
    if [ ! -f "$summary_file" ]; then
        echo ""
        return
    fi
    local value
    value=$(grep -E "^${key}=" "$summary_file" | tail -1 | cut -d'=' -f2-)
    echo "$value"
}

write_header

echo "Results directory: $EXPERIMENT_DIR"
echo ""

echo "Step 1: Generating task schedules..."
for MAP_FILE in "${MAP_FILES[@]}"; do
    MAP_NAME=$(extract_map_name "$MAP_FILE")
    for PROB in "${TASK_SPAWN_PROBS[@]}"; do
        for RUN in $(seq 1 "$NUM_RUNS"); do
            SEED=$((BASE_SEED + RUN))
            TASK_FILE="$TASKS_DIR/tasks_${MAP_NAME}_prob${PROB}_seed${SEED}.json"
            if [ -f "$TASK_FILE" ]; then
                continue
            fi
            printf "  Generating tasks for %s, prob=%s, seed=%s... " "$MAP_NAME" "$PROB" "$SEED"
            if python "$SCRIPT_DIR/tasks_generator.py" \
                --map "$MAP_FILE" \
                --seed "$SEED" \
                --task-spawn-prob "$PROB" \
                --max-generation-time "$MAX_GENERATION_TIME" \
                --output "$TASK_FILE" \
                --force > /dev/null 2>&1; then
                echo "done"
            else
                echo "FAILED"
                exit 1
            fi
        done
    done
done

printf "\n"
echo "Step 2: Preparing job list..."

JOB_ID=0
for MAP_FILE in "${MAP_FILES[@]}"; do
    MAP_NAME=$(extract_map_name "$MAP_FILE")
    for NUM_AGENTS in "${NUM_AGENTS_VALUES[@]}"; do
        for PROB in "${TASK_SPAWN_PROBS[@]}"; do
            for RUN in $(seq 1 "$NUM_RUNS"); do
                SEED=$((BASE_SEED + RUN))
                TASK_FILE="$TASKS_DIR/tasks_${MAP_NAME}_prob${PROB}_seed${SEED}.json"
                for ALGO in "${ALGORITHMS[@]}"; do
                    case "$ALGO" in
                        sharp|sharp-cpp|adaptive-sharp|adaptive-sharp-cpp)
                            START_POLICY="exclusive"
                            ;;
                        *)
                            START_POLICY="shared"
                            ;;
                    esac
                    CONFIG_NAME="${MAP_NAME}_agents${NUM_AGENTS}_prob${PROB}_${ALGO}"
                    CONFIG_DIR="$RESULTS_DIR/$CONFIG_NAME"
                    LOG_DIR="$CONFIG_DIR/logs"
                    mkdir -p "$CONFIG_DIR" "$LOG_DIR"

                    METRICS_PATH="$CONFIG_DIR/metrics_run${RUN}_seed${SEED}.json"
                    OUTPUT_FILE="$CONFIG_DIR/run${RUN}_seed${SEED}.log"
                    SUMMARY_FILE="$CONFIG_DIR/run${RUN}_seed${SEED}.summary"

                    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
                        "$JOB_ID" "$MAP_FILE" "$MAP_NAME" "$NUM_AGENTS" "$PROB" "$ALGO" "$RUN" "$SEED" \
                        "$TASK_FILE" "$CONFIG_NAME" "$CONFIG_DIR" "$METRICS_PATH" "$OUTPUT_FILE" "$LOG_DIR" \
                        "$START_POLICY" "$SUMMARY_FILE" >> "$JOB_LIST_FILE"
                    JOB_ID=$((JOB_ID + 1))
                done
            done
        done
    done
done

TOTAL_JOBS_GENERATED=$(wc -l < "$JOB_LIST_FILE")
printf "Prepared %d jobs.\n\n" "$TOTAL_JOBS_GENERATED"

echo "Step 3: Running experiments in parallel..."

declare -a RUNNING_PIDS=()
declare -A PID_TO_JOB_LINE
declare -A PID_TO_SUMMARY
declare -i COMPLETED_JOBS=0
TOTAL_ELAPSED_TIME=0
SUCCESSFUL_JOBS=0
INCOMPLETE_JOBS=0
TIMEOUT_JOBS=0
FAILED_JOBS=0
NO_METRICS_JOBS=0
STOP_REQUESTED=0
EXPERIMENT_WALL_START=$(date +%s)

kill_job_group() {
    local target_pid="$1"
    local signal="${2:-TERM}"
    if [ -z "${target_pid:-}" ]; then
        return
    fi
    if ! kill -0 "$target_pid" >/dev/null 2>&1; then
        return
    fi
    local pgid=""
    pgid=$(ps -o pgid= "$target_pid" 2>/dev/null || true)
    pgid=${pgid//[[:space:]]/}
    if [ -n "$pgid" ]; then
        kill "-$signal" -- "-$pgid" >/dev/null 2>&1 || true
    else
        kill "-$signal" "$target_pid" >/dev/null 2>&1 || true
    fi
}

cleanup() {
    STOP_REQUESTED=1
    for pid in "${RUNNING_PIDS[@]}"; do
        kill_job_group "$pid" TERM
    done
    for pid in "${RUNNING_PIDS[@]}"; do
        if kill -0 "$pid" >/dev/null 2>&1; then
            kill_job_group "$pid" KILL
        fi
        wait "$pid" 2>/dev/null || true
    done
    RUNNING_PIDS=()
}

trap 'cleanup; echo "\nAborted by user."; exit 130' INT
trap 'cleanup; exit 143' TERM
trap 'cleanup' EXIT

handle_job_completion() {
    local pid="$1"
    local exit_status="$2"
    local job_line="${PID_TO_JOB_LINE[$pid]}"
    local summary_file="${PID_TO_SUMMARY[$pid]}"

    unset PID_TO_JOB_LINE["$pid"]
    unset PID_TO_SUMMARY["$pid"]

    local JOB_ID MAP_FILE MAP_NAME NUM_AGENTS PROB ALGO RUN_INDEX SEED TASK_FILE CONFIG_NAME CONFIG_DIR METRICS_PATH OUTPUT_FILE LOG_DIR START_POLICY SUMMARY_FILE
    IFS=$'\t' read -r JOB_ID MAP_FILE MAP_NAME NUM_AGENTS PROB ALGO RUN_INDEX SEED TASK_FILE CONFIG_NAME CONFIG_DIR METRICS_PATH OUTPUT_FILE LOG_DIR START_POLICY SUMMARY_FILE <<< "$job_line"

    local status="FAILED"
    local run_time=0
    local makespan="N/A"
    local tasks_completed="N/A"
    local tasks_generated="N/A"
    local computation="N/A"
    local response_time="N/A"
    local service_time="N/A"
    local avg_active="N/A"
    local avg_moving="N/A"

    if [ -f "$summary_file" ]; then
        status=$(read_summary_value "$summary_file" "status")
        run_time=$(read_summary_value "$summary_file" "run_time_seconds")
        makespan=$(read_summary_value "$summary_file" "makespan")
        tasks_completed=$(read_summary_value "$summary_file" "tasks_completed")
        tasks_generated=$(read_summary_value "$summary_file" "tasks_generated")
        computation=$(read_summary_value "$summary_file" "computation_time_seconds")
        response_time=$(read_summary_value "$summary_file" "response_time_avg")
        service_time=$(read_summary_value "$summary_file" "service_time_avg")
        avg_active=$(read_summary_value "$summary_file" "avg_active")
        avg_moving=$(read_summary_value "$summary_file" "avg_moving")
    else
        status="FAILED"
        run_time=0
    fi

    COMPLETED_JOBS=$((COMPLETED_JOBS + 1))
    local run_time_int=${run_time:-0}
    if [[ "$run_time_int" =~ ^[0-9]+$ ]]; then
        : # run_time still used for logging; accumulation not needed for ETA
    fi

    TOTAL_ELAPSED_TIME=$(( $(date +%s) - EXPERIMENT_WALL_START ))

    case "$status" in
        SUCCESS)
            SUCCESSFUL_JOBS=$((SUCCESSFUL_JOBS + 1))
            ;;
        INCOMPLETE)
            INCOMPLETE_JOBS=$((INCOMPLETE_JOBS + 1))
            ;;
        TIMEOUT)
            TIMEOUT_JOBS=$((TIMEOUT_JOBS + 1))
            ;;
        NO_METRICS)
            NO_METRICS_JOBS=$((NO_METRICS_JOBS + 1))
            ;;
        FAILED|*)
            FAILED_JOBS=$((FAILED_JOBS + 1))
            ;;
    esac

    local eta_str
    eta_str=$(estimate_eta "$TOTAL_ELAPSED_TIME" "$COMPLETED_JOBS" "$TOTAL_EXPERIMENTS")
    local progress_str="progress: ${COMPLETED_JOBS}/${TOTAL_EXPERIMENTS}"

    local message_prefix
    message_prefix=$(printf "  [%s] (algo=%s, seed=%s, %s, timeout: %ds)" \
        "$CONFIG_NAME" "$ALGO" "$SEED" "$progress_str" "$MAX_RUN_TIME")

    local message
    case "$status" in
        SUCCESS)
            message=$(printf "%s completed (MS=%s, TC=%s, RT=%s, ST=%s, Util=%s/%s, CompTime=%ss, RunTime=%ss, ETA: %s)" \
                "$message_prefix" \
                "${makespan:-N/A}" "${tasks_completed:-N/A}" "${response_time:-N/A}" "${service_time:-N/A}" \
                "${avg_active:-N/A}" "${avg_moving:-N/A}" "${computation:-N/A}" "${run_time:-N/A}" "$eta_str")
            ;;
        INCOMPLETE)
            message=$(printf "%s incomplete (TC=%s/%s, CompTime=%ss, RunTime=%ss, ETA: %s)" \
                "$message_prefix" \
                "${tasks_completed:-N/A}" "${tasks_generated:-N/A}" "${computation:-N/A}" "${run_time:-N/A}" "$eta_str")
            ;;
        NO_METRICS)
            message=$(printf "%s WARNING: metrics file not found (RunTime=%ss)" \
                "$message_prefix" "${run_time:-N/A}")
            ;;
        TIMEOUT)
            message=$(printf "%s TIMEOUT (RunTime=%ss, limit=%ds, ETA: %s)" \
                "$message_prefix" "${run_time:-N/A}" "$MAX_RUN_TIME" "$eta_str")
            ;;
        FAILED|*)
            message=$(printf "%s FAILED (exit code %s, RunTime=%ss, ETA: %s)" \
                "$message_prefix" "${exit_status}" "${run_time:-N/A}" "$eta_str")
            ;;
    esac

    echo "$message"
    echo "$message" >> "$EXPERIMENT_LOG"
}

check_finished_jobs() {
    local still_running=()
    for pid in "${RUNNING_PIDS[@]}"; do
        if kill -0 "$pid" >/dev/null 2>&1; then
            still_running+=("$pid")
        else
            local exit_status=0
            if wait "$pid"; then
                exit_status=0
            else
                exit_status=$?
            fi
            handle_job_completion "$pid" "$exit_status"
        fi
    done
    RUNNING_PIDS=("${still_running[@]}")
}

manage_parallelism() {
    while [ "${#RUNNING_PIDS[@]}" -ge "$PARALLEL_JOBS" ]; do
        sleep 0.2
        check_finished_jobs
    done
}

JOBS_STARTED=0
while IFS=$'\t' read -r JOB_ID MAP_FILE MAP_NAME NUM_AGENTS PROB ALGO RUN_INDEX SEED TASK_FILE CONFIG_NAME CONFIG_DIR METRICS_PATH OUTPUT_FILE LOG_DIR START_POLICY SUMMARY_FILE; do
    if [ "$STOP_REQUESTED" -eq 1 ]; then
        break
    fi
    manage_parallelism
    printf -v job_line '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s' \
        "$JOB_ID" "$MAP_FILE" "$MAP_NAME" "$NUM_AGENTS" "$PROB" "$ALGO" "$RUN_INDEX" "$SEED" "$TASK_FILE" "$CONFIG_NAME" "$CONFIG_DIR" "$METRICS_PATH" "$OUTPUT_FILE" "$LOG_DIR" "$START_POLICY" "$SUMMARY_FILE"
    bash "$RUN_SINGLE_JOB_SCRIPT" \
        "$SCRIPT_DIR" \
        "$MAP_FILE" \
        "$MAP_NAME" \
        "$NUM_AGENTS" \
        "$PROB" \
        "$ALGO" \
        "$RUN_INDEX" \
        "$SEED" \
        "$TASK_FILE" \
        "$CONFIG_NAME" \
        "$CONFIG_DIR" \
        "$METRICS_PATH" \
        "$OUTPUT_FILE" \
        "$LOG_DIR" \
        "$START_POLICY" \
        "$SUMMARY_FILE" \
        "$MAX_TIMESTEPS" \
        "$MAX_GENERATION_TIME" \
        "$WINDOW_SIZE" \
        "$MAX_RUN_TIME" </dev/null &
    pid=$!
    RUNNING_PIDS+=("$pid")
    PID_TO_JOB_LINE["$pid"]="$job_line"
    PID_TO_SUMMARY["$pid"]="$SUMMARY_FILE"

    JOBS_STARTED=$((JOBS_STARTED + 1))
    if [ "$JOB_LIMIT" -gt 0 ] && [ "$JOBS_STARTED" -ge "$JOB_LIMIT" ]; then
        break
    fi
done < "$JOB_LIST_FILE"

while [ "${#RUNNING_PIDS[@]}" -gt 0 ]; do
    sleep 0.2
    check_finished_jobs
done

trap - INT TERM EXIT

{
    echo ""
    echo "=== Experiment Summary ==="
    echo "Total experiments completed: $COMPLETED_JOBS"
    echo "  Success: $SUCCESSFUL_JOBS"
    echo "  Incomplete: $INCOMPLETE_JOBS"
    echo "  Timeouts: $TIMEOUT_JOBS"
    echo "  Failed: $FAILED_JOBS"
    echo "  Missing metrics: $NO_METRICS_JOBS"
    echo "Results directory: $EXPERIMENT_DIR"
} | tee -a "$EXPERIMENT_LOG"

# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #

echo ""
echo "Aggregating results into CSV..."
rm -f "$AGGREGATED_RESULTS_CSV"

if [ "$STOP_REQUESTED" -eq 1 ]; then
    echo "  Aggregation skipped due to abort" >> "$EXPERIMENT_LOG"
else
    python - <<'PY' "$JOB_LIST_FILE" "$AGGREGATED_RESULTS_CSV" "$JOB_LIMIT" "$EXPERIMENT_LOG"
import csv
import json
import os
import sys
from collections import OrderedDict

job_list_path, csv_path, job_limit, log_path = sys.argv[1:5]
job_limit = int(job_limit)

warnings = []
rows = []
fieldnames = OrderedDict()
fieldnames.update({
    "config_name": None,
    "map_name": None,
    "num_agents": None,
    "task_spawn_prob": None,
    "algorithm": None,
    "run_index": None,
    "random_seed": None,
    "status": None,
    "run_wall_time_seconds": None,
})

def parse_summary(path: str) -> dict:
    data = {}
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if "=" not in line:
                    continue
                key, value = line.rstrip("\n").split("=", 1)
                data[key] = value
    except FileNotFoundError:
        pass
    return data

with open(job_list_path, encoding="utf-8") as fh:
    reader = csv.reader(fh, delimiter="\t")
    for idx, job in enumerate(reader):
        if job_limit > 0 and idx >= job_limit:
            break
        (
            job_id,
            map_file,
            map_name,
            num_agents,
            prob,
            algo,
            run_index,
            seed,
            task_file,
            config_name,
            config_dir,
            metrics_path,
            output_file,
            log_dir,
            start_policy,
            summary_file,
        ) = job

        summary = parse_summary(summary_file)
        if not summary:
            warnings.append(f"  WARNING: Missing summary for {config_name} run={run_index} seed={seed}")
            continue

        status = summary.get("status", "UNKNOWN")
        run_time = summary.get("run_time_seconds", "")

        row = OrderedDict()
        row["config_name"] = config_name
        row["map_name"] = map_name
        try:
            row["num_agents"] = int(num_agents)
        except ValueError:
            row["num_agents"] = num_agents
        try:
            row["task_spawn_prob"] = float(prob)
        except ValueError:
            row["task_spawn_prob"] = prob
        row["algorithm"] = algo
        try:
            row["run_index"] = int(run_index)
        except ValueError:
            row["run_index"] = run_index
        try:
            row["random_seed"] = int(seed)
        except ValueError:
            row["random_seed"] = seed
        row["status"] = status
        try:
            row["run_wall_time_seconds"] = float(run_time)
        except ValueError:
            row["run_wall_time_seconds"] = run_time

        if os.path.exists(metrics_path):
            try:
                with open(metrics_path, encoding="utf-8") as mf:
                    metrics = json.load(mf)
            except json.JSONDecodeError:
                metrics = {}
        else:
            metrics = {}

        for key, value in metrics.items():
            col = f"metrics_{key}"
            if col not in fieldnames:
                fieldnames[col] = None
            if isinstance(value, (dict, list)):
                value = json.dumps(value, ensure_ascii=False)
            row[col] = value

        rows.append(row)

field_list = list(fieldnames.keys())
with open(csv_path, "w", newline="", encoding="utf-8") as out:
    writer = csv.DictWriter(out, fieldnames=field_list)
    writer.writeheader()
    for row in rows:
        writer.writerow({name: row.get(name, "") for name in field_list})

if warnings:
    with open(log_path, "a", encoding="utf-8") as log_fh:
        for message in warnings:
            print(message)
            log_fh.write(message + "\n")
PY
    echo "CSV aggregation complete: $AGGREGATED_RESULTS_CSV"
fi

# --------------------------------------------------------------------------- #
# Per-configuration summaries (same as sequential version)
# --------------------------------------------------------------------------- #

echo "" | tee -a "$EXPERIMENT_LOG"
echo "Average metrics by configuration:" | tee -a "$EXPERIMENT_LOG"
echo "Map | Agents | SpawnProb | Algorithm | SuccessRate | AvgMakespan | AvgRespTime | AvgServTime | AvgUtil(A/M) | AvgCompTime | AvgRunTime" | tee -a "$EXPERIMENT_LOG"
echo "----|--------|-----------|------|-------------|-------------|-------------|-------------|--------------|-------------|------------" | tee -a "$EXPERIMENT_LOG"

for MAP_FILE in "${MAP_FILES[@]}"; do
    MAP_NAME=$(extract_map_name "$MAP_FILE")
    for NUM_AGENTS in "${NUM_AGENTS_VALUES[@]}"; do
        for PROB in "${TASK_SPAWN_PROBS[@]}"; do
            for ALGO in "${ALGORITHMS[@]}"; do
                CONFIG_NAME="${MAP_NAME}_agents${NUM_AGENTS}_prob${PROB}_${ALGO}"
                CONFIG_DIR="$RESULTS_DIR/$CONFIG_NAME"
                SUMMARY_LINE=$(python - <<'PY' "$CONFIG_DIR" "$MAP_NAME" "$NUM_AGENTS" "$PROB" "$ALGO" "$AGGREGATED_RESULTS_CSV"
import csv
import json
import os
import sys

config_dir, map_name, num_agents, spawn_prob, algo, csv_path = sys.argv[1:7]
metrics = []
if os.path.isdir(config_dir):
    for name in os.listdir(config_dir):
        if name.startswith("metrics_") and name.endswith(".json"):
            path = os.path.join(config_dir, name)
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    metrics.append(json.load(fh))
            except Exception:
                pass

def safe_avg(values):
    if not values:
        return None
    return sum(values) / len(values)

def fmt(value):
    if value is None:
        return "N/A"
    if isinstance(value, (int, float)):
        return f"{value:.2f}"
    return str(value)

runs = len(metrics)
success_values = [1.0 if m.get("success") else 0.0 for m in metrics]
success_rate = safe_avg(success_values) if success_values else None
makespans = [m.get("makespan") for m in metrics if m.get("makespan") is not None]
response_times = [m.get("response_time", {}).get("avg") for m in metrics if m.get("response_time", {}).get("avg") is not None]
service_times = [m.get("service_time", {}).get("avg") for m in metrics if m.get("service_time", {}).get("avg") is not None]
avg_actives = [m.get("agent_utilization", {}).get("avg_active") for m in metrics if m.get("agent_utilization", {}).get("avg_active") is not None]
avg_movings = [m.get("agent_utilization", {}).get("avg_moving") for m in metrics if m.get("agent_utilization", {}).get("avg_moving") is not None]
computation_times = [m.get("computation_time_seconds") for m in metrics if m.get("computation_time_seconds") is not None]

run_times = []
if os.path.exists(csv_path):
    with open(csv_path, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if (row.get("map_name") == map_name and
                row.get("num_agents") == num_agents and
                row.get("task_spawn_prob") == spawn_prob and
                row.get("algorithm") == algo and
                row.get("status") in ["SUCCESS", "INCOMPLETE", "TIMEOUT", "NO_METRICS", "FAILED"]):
                try:
                    run_times.append(float(row.get("run_wall_time_seconds", "nan")))
                except Exception:
                    pass

util_str = f"{fmt(safe_avg(avg_actives))}/{fmt(safe_avg(avg_movings))}"

print(
    f"{map_name:>15} | "
    f"{num_agents:>6} | "
    f"{float(spawn_prob):>9.2f} | "
    f"{algo:>13} | "
    f"{fmt(success_rate):>11} | "
    f"{fmt(safe_avg(makespans)):>11} | "
    f"{fmt(safe_avg(response_times)):>11} | "
    f"{fmt(safe_avg(service_times)):>11} | "
    f"{util_str:>12} | "
    f"{fmt(safe_avg(computation_times)):>11} | "
    f"{fmt(safe_avg(run_times)):>10}"
)
PY
                )
                echo "$SUMMARY_LINE" | tee -a "$EXPERIMENT_LOG"
            done
        done
    done
done

echo ""
echo "=== Experiments completed! ===" | tee -a "$EXPERIMENT_LOG"
echo ""
echo "Results directory: $EXPERIMENT_DIR"
echo "  - CSV: $AGGREGATED_RESULTS_CSV"
echo "  - Log: $EXPERIMENT_LOG"
echo ""
echo "To analyze detailed results and generate plots, run:"
echo "  python analyze_algo_comparison_results.py $EXPERIMENT_DIR"
echo ""
