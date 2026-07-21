#!/bin/bash
# Helper script to execute a single algorithm-comparison experiment for main_single.py.
# Arguments:
#   1: SCRIPT_DIR (absolute path to working directory)
#   2: MAP_FILE
#   3: MAP_NAME (unused, kept for parity with parent script logging)
#   4: NUM_AGENTS
#   5: TASK_SPAWN_PROB
#   6: ALGO
#   7: RUN_INDEX
#   8: SEED
#   9: TASK_FILE (pre-generated tasks JSON)
#  10: CONFIG_NAME
#  11: CONFIG_DIR
#  12: METRICS_PATH (JSON output path)
#  13: OUTPUT_FILE (stdout/stderr capture)
#  14: LOG_DIR (directory for per-run logs)
#  15: START_POLICY (shared|exclusive)
#  16: SUMMARY_FILE (key=value output for parent script)
#  17: MAX_TIMESTEPS
#  18: MAX_GENERATION_TIME
#  19: WINDOW_SIZE
#  20: MAX_RUN_TIME (seconds, wall-clock timeout)

set -euo pipefail

if [ "$#" -ne 20 ]; then
    echo "Usage: $(basename "$0") <script_dir> <map_file> <map_name> <num_agents> <task_spawn_prob> <algo> <run_index> <seed> <task_file> <config_name> <config_dir> <metrics_path> <output_file> <log_dir> <start_policy> <summary_file> <max_timesteps> <max_generation_time> <window_size> <max_run_time>" >&2
    exit 2
fi

SCRIPT_DIR="$1"
MAP_FILE="$2"
MAP_NAME="$3"
NUM_AGENTS="$4"
TASK_SPAWN_PROB="$5"
ALGO="$6"
RUN_INDEX="$7"
SEED="$8"
TASK_FILE="$9"
CONFIG_NAME="${10}"
CONFIG_DIR="${11}"
METRICS_PATH="${12}"
OUTPUT_FILE="${13}"
LOG_DIR="${14}"
START_POLICY="${15}"
SUMMARY_FILE="${16}"
MAX_TIMESTEPS="${17}"
MAX_GENERATION_TIME="${18}"
WINDOW_SIZE="${19}"
MAX_RUN_TIME="${20}"

mkdir -p "$CONFIG_DIR" "$LOG_DIR"
rm -f "$SUMMARY_FILE" "$METRICS_PATH"
: > "$OUTPUT_FILE"

BEFORE_RUN=$(date +%s)
CMD=(
    timeout "${MAX_RUN_TIME}s"
    python "$SCRIPT_DIR/main_single.py"
    --map "$MAP_FILE"
    --num-agents "$NUM_AGENTS"
    --task-spawn-prob "$TASK_SPAWN_PROB"
    --max-generation-time "$MAX_GENERATION_TIME"
    --max-timesteps "$MAX_TIMESTEPS"
    --window "$WINDOW_SIZE"
    --seed "$SEED"
    --tasks-file "$TASK_FILE"
    --metrics-path "$METRICS_PATH"
    --log-dir "$LOG_DIR"
    --log-level ERROR
    --algo "$ALGO"
    --start-policy "$START_POLICY"
)

EXIT_CODE=0
if "${CMD[@]}" >> "$OUTPUT_FILE" 2>&1; then
    EXIT_CODE=0
else
    EXIT_CODE=$?
fi

AFTER_RUN=$(date +%s)
RUN_TIME=$((AFTER_RUN - BEFORE_RUN))
if [ "$RUN_TIME" -lt 0 ]; then
    RUN_TIME=0
fi

python_status=0
python - <<'PY' "$SUMMARY_FILE" "$METRICS_PATH" "$RUN_TIME" "$EXIT_CODE" "$MAX_RUN_TIME"
import json
import os
import sys

summary_path, metrics_path, run_time, exit_code, timeout_limit = sys.argv[1:6]
run_time = int(run_time)
exit_code = int(exit_code)
timeout_limit = int(timeout_limit)

metrics = {}
if os.path.exists(metrics_path):
    try:
        with open(metrics_path, "r", encoding="utf-8") as fh:
            metrics = json.load(fh)
    except Exception:
        metrics = {}

success_flag = bool(metrics.get("success")) if metrics else False

if exit_code == 0:
    if metrics:
        status = "SUCCESS" if success_flag else "INCOMPLETE"
    else:
        status = "NO_METRICS"
elif exit_code == 124:
    status = "TIMEOUT"
else:
    status = "FAILED"

response_time = metrics.get("response_time") or {}
service_time = metrics.get("service_time") or {}
agent_util = metrics.get("agent_utilization") or {}

def fmt(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value

tmp_path = summary_path + ".tmp"
with open(tmp_path, "w", encoding="utf-8") as fh:
    fh.write(f"status={status}\n")
    fh.write(f"run_time_seconds={run_time}\n")
    fh.write(f"exit_code={exit_code}\n")
    fh.write(f"timeout_seconds={timeout_limit}\n")
    fh.write(f"metrics_available={'true' if metrics else 'false'}\n")
    fh.write(f"makespan={fmt(metrics.get('makespan'))}\n")
    fh.write(f"timesteps={fmt(metrics.get('timesteps'))}\n")
    fh.write(f"tasks_completed={fmt(metrics.get('tasks_completed'))}\n")
    fh.write(f"tasks_generated={fmt(metrics.get('tasks_generated'))}\n")
    fh.write(f"total_distance={fmt(metrics.get('total_distance'))}\n")
    fh.write(f"computation_time_seconds={fmt(metrics.get('computation_time_seconds'))}\n")
    fh.write(f"response_time_avg={fmt(response_time.get('avg'))}\n")
    fh.write(f"service_time_avg={fmt(service_time.get('avg'))}\n")
    fh.write(f"avg_active={fmt(agent_util.get('avg_active'))}\n")
    fh.write(f"avg_moving={fmt(agent_util.get('avg_moving'))}\n")
    fh.write(f"metrics_success={fmt(success_flag)}\n")
os.replace(tmp_path, summary_path)
PY
python_status=$?

if [ "$python_status" -ne 0 ]; then
    exit "$python_status"
fi

exit "$EXIT_CODE"