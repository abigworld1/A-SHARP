#!/usr/bin/env python3
"""
Analyzer for algorithm comparison experiments.
Processes results from run_experiment.sh and generates statistical analysis and plots.
"""

import os
import sys
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path
import argparse
from matplotlib.colors import BoundaryNorm, ListedColormap
from typing import Optional
from scipy import stats
try:
    # Optional dependency; we provide a minimal Holm fallback below.
    from statsmodels.stats.multitest import multipletests  # type: ignore
except ModuleNotFoundError:
    def multipletests(pvals, alpha=0.05, method="holm"):
        """Minimal multipletests fallback (Holm correction only).

        Returns (reject, pvals_corrected, alpha_sidak, alpha_bonf) to match statsmodels.
        """
        if method != "holm":
            raise ValueError("Fallback multipletests supports method='holm' only.")

        pvals_arr = np.asarray(pvals, dtype=float)
        reject = np.zeros_like(pvals_arr, dtype=bool)
        corrected = np.full_like(pvals_arr, np.nan, dtype=float)

        finite_mask = np.isfinite(pvals_arr)
        if not finite_mask.any():
            return reject, corrected, np.nan, np.nan

        finite_p = pvals_arr[finite_mask]
        m = finite_p.size
        order = np.argsort(finite_p)
        sorted_p = finite_p[order]
        adjusted_sorted = (m - np.arange(m)) * sorted_p
        adjusted_sorted = np.maximum.accumulate(adjusted_sorted)
        adjusted_sorted = np.minimum(adjusted_sorted, 1.0)

        adjusted = np.empty_like(finite_p)
        adjusted[order] = adjusted_sorted
        corrected[finite_mask] = adjusted
        reject[finite_mask] = corrected[finite_mask] <= alpha

        alpha_bonf = alpha / m if m > 0 else np.nan
        # Sidak is not used by this script; return a reasonable placeholder.
        alpha_sidak = 1.0 - (1.0 - alpha) ** (1.0 / m) if m > 0 else np.nan
        return reject, corrected, alpha_sidak, alpha_bonf

from graph_analyzer import GraphAnalyzer

# ===== PLOT CONFIGURATION =====
SHOW_ERROR_BARS = True  # Set to False to hide standard deviation error bars
# ==============================

def load_summary_txt(summary_path):
    """Load pre-aggregated summary data from summary.txt file.

    Returns:
        df_full: DataFrame reconstructed from raw boxplot data
        df_success_only: Same as df_full (already filtered to success-only)
        metric_columns: List of metric column names
        stats_df: Pre-computed statistics DataFrame
        success_rate_df: Pre-computed success rate DataFrame
    """
    with open(summary_path, 'r', encoding='utf-8') as f:
        summary = json.load(f)

    print(f"Loaded summary with {len(summary['aggregated_stats'])} configurations")

    # Reconstruct DataFrame from raw boxplot data
    rows = []
    for metric_data in summary['raw_data_for_boxplot']:
        metric = metric_data['metric']
        for entry in metric_data['data']:
            map_name = entry['map_name']
            num_agents = entry['num_agents']
            task_spawn_prob = entry['task_spawn_prob']
            algorithm = entry['algorithm']

            # Create one row per value
            for value in entry['values']:
                row = {
                    'map_name': map_name,
                    'num_agents': num_agents,
                    'task_spawn_prob': task_spawn_prob,
                    'algorithm': algorithm,
                    metric: value
                }
                rows.append(row)

    # Merge all rows (some rows may have different metrics)
    df_list = []
    for row in rows:
        df_list.append(pd.DataFrame([row]))

    if df_list:
        df_reconstructed = pd.concat(df_list, ignore_index=True)
        # Group by configuration and merge metric columns
        df_reconstructed = df_reconstructed.groupby(
            ['map_name', 'num_agents', 'task_spawn_prob', 'algorithm'],
            as_index=False
        ).first()
    else:
        df_reconstructed = pd.DataFrame()

    # Actually, we need to reconstruct it differently - each value is a separate run
    # Let's reconstruct properly
    all_rows = []
    metric_columns = [m['metric'] for m in summary['raw_data_for_boxplot']]

    # Create a mapping from (map, agents, prob, algo) to metric values
    config_data = {}
    for metric_data in summary['raw_data_for_boxplot']:
        metric = metric_data['metric']
        for entry in metric_data['data']:
            key = (entry['map_name'], entry['num_agents'], entry['task_spawn_prob'], entry['algorithm'])
            if key not in config_data:
                config_data[key] = {
                    'map_name': entry['map_name'],
                    'num_agents': entry['num_agents'],
                    'task_spawn_prob': entry['task_spawn_prob'],
                    'algorithm': entry['algorithm'],
                }
            config_data[key][metric] = entry['values']

    # Convert to rows (one row per run)
    for key, data in config_data.items():
        # Find max length among all metrics
        max_len = max(len(data.get(m, [])) for m in metric_columns)

        for i in range(max_len):
            row = {
                'map_name': data['map_name'],
                'num_agents': data['num_agents'],
                'task_spawn_prob': data['task_spawn_prob'],
                'algorithm': data['algorithm'],
            }
            for metric in metric_columns:
                values = data.get(metric, [])
                if i < len(values):
                    row[metric] = values[i]
                else:
                    row[metric] = np.nan
            all_rows.append(row)

    df_reconstructed = pd.DataFrame(all_rows)

    # Convert stats to DataFrame
    stats_rows = []
    for stat in summary['aggregated_stats']:
        row = {
            'map_name': stat['map_name'],
            'num_agents': stat['num_agents'],
            'task_spawn_prob': stat['task_spawn_prob'],
            'algorithm': stat['algorithm'],
            'num_runs': stat['num_runs']
        }

        for metric, stats in stat['metrics'].items():
            row[f"{metric}_mean"] = stats['mean']
            row[f"{metric}_std"] = stats['std']
            row[f"{metric}_min"] = stats['min']
            row[f"{metric}_max"] = stats['max']

        stats_rows.append(row)

    stats_df = pd.DataFrame(stats_rows)

    # Convert success rate data to DataFrame
    success_rate_df = pd.DataFrame(summary['success_rate_data'])

    # Merge success rate into stats_df
    stats_df = stats_df.merge(
        success_rate_df[['map_name', 'num_agents', 'task_spawn_prob', 'algorithm', 'success_rate', 'avg_computation_time']],
        on=['map_name', 'num_agents', 'task_spawn_prob', 'algorithm'],
        how='left'
    )

    # Add metrics_success column to reconstructed df (all True since it's success-only data)
    df_reconstructed['metrics_success'] = True
    df_reconstructed['status'] = 'SUCCESS'

    return df_reconstructed, df_reconstructed, metric_columns, stats_df, success_rate_df


def load_json_results(experiment_dir):
    """Load experiment results, preferring the aggregated CSV when available."""

    aggregate_csv = Path(experiment_dir) / "all_results.csv"
    if aggregate_csv.exists():
        df = pd.read_csv(aggregate_csv)
        return df

    rows = []
    for config_dir in Path(experiment_dir).glob("*_agents*_prob*_*"):
        if not config_dir.is_dir():
            continue

        parts = config_dir.name.split('_')
        if len(parts) < 4:
            continue

        try:
            map_name = parts[0]
            num_agents = int(parts[1].replace('agents', ''))
            prob = float(parts[2].replace('prob', ''))
            algo = parts[3]
        except (ValueError, IndexError):
            continue

        for json_file in config_dir.glob("metrics_*.json"):
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            except Exception as exc:
                print(f"Warning: could not read {json_file}: {exc}")
                continue

            row = {
                'config_name': config_dir.name,
                'result_file': json_file.name,
                'result_path': str(json_file),
                'map_name': map_name,
                'num_agents': num_agents,
                'task_spawn_prob': prob,
                'algorithm': algo,
            }

            for key, value in data.items():
                col = f'metrics_{key}'
                if isinstance(value, (dict, list)):
                    row[col] = json.dumps(value, ensure_ascii=False)
                else:
                    row[col] = value

            rows.append(row)

    return pd.DataFrame(rows)

def prepare_dataframe(df):
    """Prepare the raw dataframe by ensuring types and discovering metric columns.

    Returns:
        df_full: Full dataframe with all valid runs (for absolute metrics)
        df_success_only: Dataframe with only SUCCESS runs (for comparative metrics)
        metric_columns: List of metric column names
    """

    if df.empty:
        return df, df, []

    df = df.copy()

    if 'algorithm' not in df.columns:
        df['algorithm'] = 'unknown'

    df['algorithm'] = df['algorithm'].astype(str)
    df['map_name'] = df['map_name'].astype(str)

    for column in ['num_agents', 'task_spawn_prob']:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors='coerce')

    df = df.dropna(subset=['num_agents', 'task_spawn_prob'])
    df['num_agents'] = df['num_agents'].astype(int)

    # Filter runs by completion status
    if 'status' in df.columns:
        original_count = len(df)
        # Keep SUCCESS, INCOMPLETE, and TIMEOUT (all have metrics with computation_time)
        # Exclude FAILED (program crashed - may have no valid metrics) and NO_METRICS
        valid_statuses = ['SUCCESS', 'INCOMPLETE', 'TIMEOUT']
        df_full = df[df['status'].isin(valid_statuses)].copy()
        excluded_count = original_count - len(df_full)

        # Create TRUE-SUCCESS dataframe: tasks fully completed
        # IMPORTANT: Use metrics_success (all tasks done), not status (program didn't crash)
        if 'metrics_success' in df.columns:
            df_success_only = df[(df['status'].isin(valid_statuses)) & (df['metrics_success'] == True)].copy()
            partial_success = len(df_full) - len(df_success_only)
            print(f"\nFiltered to {len(df_full)} runs with valid metrics")
            print(f"  - Excluded {excluded_count} FAILED/NO_METRICS runs")
            print(f"  - TRUE SUCCESS (all tasks completed): {len(df_success_only)} runs")
            print(f"  - Partial completion or timeout: {partial_success} runs")
        else:
            df_success_only = df[df['status'] == 'SUCCESS'].copy()
            print(f"\nFiltered to {len(df_full)} runs with valid metrics")
            print(f"  - Excluded {excluded_count} FAILED/NO_METRICS runs")
            print(f"  - SUCCESS only: {len(df_success_only)} runs")

        if 'status' in df_full.columns:
            status_counts = df_full['status'].value_counts()
            for status, count in status_counts.items():
                print(f"    - {status}: {count} runs")
    else:
        df_full = df
        df_success_only = df

    metric_candidates = [col for col in df_full.columns if col.startswith('metrics_')]
    if 'run_wall_time_seconds' in df_full.columns:
        metric_candidates.append('run_wall_time_seconds')

    # Expand nested JSON metrics (response_time, service_time, agent_utilization)
    nested_metrics = ['metrics_response_time', 'metrics_service_time', 'metrics_agent_utilization']
    for col in nested_metrics:
        if col not in df_full.columns:
            continue

        # Parse JSON strings and extract 'avg' field
        def extract_avg(val):
            if pd.isna(val):
                return None
            if isinstance(val, (int, float)):
                return val
            if isinstance(val, str):
                try:
                    data = json.loads(val)
                    if isinstance(data, dict) and 'avg' in data:
                        return data['avg']
                except:
                    pass
            return None

        df_full[col] = df_full[col].apply(extract_avg)
        if col in df_success_only.columns:
            df_success_only[col] = df_success_only[col].apply(extract_avg)

    # Convert to numeric, but skip boolean columns
    for col in metric_candidates:
        # Skip metrics_success (it's boolean)
        if col == 'metrics_success':
            continue
        df_full[col] = pd.to_numeric(df_full[col], errors='coerce')
        if col in df_success_only.columns:
            df_success_only[col] = pd.to_numeric(df_success_only[col], errors='coerce')

    # Exclude boolean and non-numeric columns from metric columns
    metric_columns = sorted([
        col for col in metric_candidates
        if col != 'metrics_success' and col in df_full.columns and pd.api.types.is_numeric_dtype(df_full[col])
    ])

    return df_full, df_success_only, metric_columns

def compute_statistics(df, metric_columns):
    """Aggregate all numeric metrics for each configuration."""

    grouped = df.groupby(['map_name', 'num_agents', 'task_spawn_prob', 'algorithm'], dropna=False)

    if not metric_columns:
        raise ValueError("No numeric metrics available for aggregation.")

    aggregated = grouped[metric_columns].agg(['mean', 'std', 'min', 'max'])
    aggregated.columns = [f"{col}_{stat}" for col, stat in aggregated.columns]
    aggregated = aggregated.reset_index()
    aggregated['num_runs'] = grouped.size().values
    return aggregated


def print_metric_tables(stats_df, metric_columns):
    """Print pivot tables and summaries for each metric across algorithms.

    IMPORTANT: Analysis is done per-configuration to avoid Simpson's Paradox.
    Algorithms may succeed only in certain configurations (e.g., low task frequency),
    so overall averages can be misleading.
    """

    print("\n" + "=" * 100)
    print("ALGORITHM COMPARISON ANALYSIS (Per-Configuration)")
    print("=" * 100)
    print("\nNote: Each configuration is analyzed independently to ensure fair comparison.")
    print("Overall averages can be misleading if algorithms succeed in different settings.")

    # Fixed algorithm order (only algorithms present in the data are used)
    algo_order = ['tp', 'pibt', 'pibttp', 'pibttp-ta', 'sharp', 'adaptive-sharp', 'sharp-cpp', 'adaptive-sharp-cpp']
    algos = [a for a in algo_order if a in stats_df['algorithm'].unique()]

    # First, show success rate (most important metric for fair comparison)
    if 'success_rate' in stats_df.columns:
        print(f"\n\n### SUCCESS RATE (% of runs completing all tasks) ###")
        print("-" * 80)

        for map_name in sorted(stats_df['map_name'].unique()):
            print(f"\nMap: {map_name}")
            map_data = stats_df[stats_df['map_name'] == map_name]

            pivot = map_data.pivot_table(
                values='success_rate',
                index=['num_agents', 'task_spawn_prob'],
                columns='algorithm'
            )

            pivot = pivot.reindex(columns=algos)
            # Convert to percentage
            pivot = pivot * 100
            print(pivot.round(1))

            # Show which algorithm has best success rate for each configuration
            print("\nBest success rate per configuration:")
            for idx in pivot.index:
                row = pivot.loc[idx]
                if row.isna().all():
                    continue
                best_algo = row.idxmax()
                best_val = row[best_algo]
                if pd.notna(best_val):
                    print(f"  Agents={idx[0]}, Prob={idx[1]}: {best_algo} ({best_val:.1f}%)")

    # Show average computation time (including timeouts)
    if 'avg_computation_time' in stats_df.columns:
        print(f"\n\n### AVERAGE COMPUTATION TIME (seconds, including timeouts) ###")
        print("-" * 80)

        for map_name in sorted(stats_df['map_name'].unique()):
            print(f"\nMap: {map_name}")
            map_data = stats_df[stats_df['map_name'] == map_name]

            pivot = map_data.pivot_table(
                values='avg_computation_time',
                index=['num_agents', 'task_spawn_prob'],
                columns='algorithm'
            )

            pivot = pivot.reindex(columns=algos)
            print(pivot.round(2))

            # Show which algorithm is fastest for each configuration
            print("\nFastest algorithm per configuration:")
            for idx in pivot.index:
                row = pivot.loc[idx]
                if row.isna().all():
                    continue
                best_algo = row.idxmin()
                best_val = row[best_algo]
                if pd.notna(best_val):
                    print(f"  Agents={idx[0]}, Prob={idx[1]}: {best_algo} ({best_val:.2f}s)")

    for metric in metric_columns:
        mean_column = f"{metric}_mean"
        if mean_column not in stats_df.columns:
            continue

        display_name = metric.replace('metrics_', '').replace('_', ' ').title()
        print(f"\n\n### {display_name} ###")
        print("-" * 80)

        for map_name in sorted(stats_df['map_name'].unique()):
            print(f"\nMap: {map_name}")
            map_data = stats_df[stats_df['map_name'] == map_name]

            pivot = map_data.pivot_table(
                values=mean_column,
                index=['num_agents', 'task_spawn_prob'],
                columns='algorithm'
            )

            pivot = pivot.reindex(columns=algos)
            print(pivot.round(3))

            # Show which algorithm is best for each configuration
            print("\nBest algorithm per configuration:")
            for idx in pivot.index:
                row = pivot.loc[idx]
                if row.isna().all():
                    continue
                best_algo = row.idxmin() if 'makespan' in metric or 'time' in metric else row.idxmax()
                best_val = row[best_algo]
                if pd.notna(best_val):
                    print(f"  Agents={idx[0]}, Prob={idx[1]}: {best_algo} ({best_val:.2f})")

    print(f"\n{display_name} WARNING: Overall average can be misleading!")
    print("Algorithms may succeed in different configurations.")
    print("Per-configuration analysis above is more reliable.")


def _find_map_file(map_name: str, map_dir: Path) -> Optional[Path]:
    """Find the map file for a given map name inside map_dir."""
    direct = map_dir / f"{map_name}.txt"
    if direct.exists():
        return direct

    for candidate in map_dir.glob("*.txt"):
        base = candidate.stem
        normalized = base.replace("simple-", "")
        if base == map_name or normalized == map_name:
            return candidate
    return None


def visualize_map_structures(map_names, map_dir=None, output_dir=None):
    """Create color-coded PNGs that show main area vs. tree areas for each map."""

    if map_names is None or len(map_names) == 0:
        return

    script_dir = Path(__file__).resolve().parent
    map_dir = Path(map_dir) if map_dir is not None else script_dir / "map"
    output_dir = Path(output_dir) if output_dir is not None else script_dir / "map_structure"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n=== Visualizing map structures (main area vs trees) ===")

    for map_name in sorted(set(map_names)):
        map_path = _find_map_file(map_name, map_dir)
        if map_path is None:
            print(f"  - Skipping {map_name}: map file not found under {map_dir}")
            continue

        with open(map_path, "r", encoding="utf-8") as f:
            grid = [line.rstrip("\n") for line in f if line.strip()]

        if not grid:
            print(f"  - Skipping {map_name}: map file is empty")
            continue

        height = len(grid)
        width = len(grid[0])
        obstacles = {(x, y) for y, row in enumerate(grid) for x, ch in enumerate(row) if ch in {"R", "X"}}

        analyzer = GraphAnalyzer(grid, obstacles, map_name=map_name)

        # 0=obstacle, 1=main area, 2=tree area
        data = np.zeros((height, width), dtype=int)
        for y in range(height):
            for x in range(width):
                if (x, y) in obstacles:
                    data[y, x] = 0
                else:
                    data[y, x] = 1  # default to main area

        for pos in analyzer.cell_to_tree:
            x, y = pos
            data[y, x] = 2

        for pos in analyzer.main_area_cells:
            x, y = pos
            data[y, x] = 1

        cmap = ListedColormap(["#4a4a4a", "#1f77b4", "#2ca02c"])
        norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)

        fig_width = max(6, width * 0.25)
        fig_height = max(6, height * 0.25)
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        ax.imshow(data, cmap=cmap, norm=norm, origin="upper")
        ax.set_title(f"Map structure: {map_name}")
        ax.set_xticks(np.arange(width))
        ax.set_yticks(np.arange(height))
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_xlim(-0.5, width - 0.5)
        ax.set_ylim(height - 0.5, -0.5)
        ax.grid(which="both", color="lightgray", linewidth=0.5, alpha=0.5)
        ax.set_aspect("equal")

        # Highlight connecting nodes (junction between trees and main area)
        for conn in analyzer.connecting_nodes.values():
            ax.scatter(conn[0], conn[1], marker="s", s=80, color="#ffcc00",
                       edgecolors="black", linewidths=0.8, zorder=3)

        handles = [
            mpatches.Patch(color="#4a4a4a", label="Obstacle"),
            mpatches.Patch(color="#1f77b4", label="Main area"),
            mpatches.Patch(color="#2ca02c", label="Tree area"),
        ]
        if analyzer.connecting_nodes:
            handles.append(mpatches.Patch(color="#ffcc00", label="Tree junction"))
        ax.legend(handles=handles, bbox_to_anchor=(1.05, 1), loc="upper left")

        output_path = output_dir / f"{map_name}_structure.png"
        fig.tight_layout()
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"  - Saved map structure: {output_path}")

def create_metric_visualizations(df, metric_columns, experiment_dir, df_full=None):
    """Generate per-metric visualizations and save them to disk.

    Args:
        df: Main dataframe (typically SUCCESS-only for comparative metrics)
        metric_columns: List of metric column names
        experiment_dir: Path to experiment directory
        df_full: Full dataframe including all statuses (for success rate calculation)
    """

    if not metric_columns:
        return

    plots_dir = Path(experiment_dir).parent / "plots"
    plots_dir.mkdir(exist_ok=True)

    sns.set_theme(style="whitegrid")

    # Fixed algorithm order
    algo_order = ['tp', 'pibt', 'pibttp', 'pibttp-ta', 'sharp', 'adaptive-sharp', 'sharp-cpp', 'adaptive-sharp-cpp']
    algos = [a for a in algo_order if a in df['algorithm'].unique()]

    # Fixed colors for algorithms
    algo_colors = {
        'tp': '#1f77b4',       # Blue
        'pibt': '#ff7f0e',     # Orange
        'pibttp': '#2ca02c',   # Green
        'pibttp-ta': '#d62728', # Red
        'sharp': '#9467bd',     # Purple
        'adaptive-sharp': '#17becf',  # Cyan
        'sharp-cpp': '#7f7f7f',  # Gray
        'adaptive-sharp-cpp': '#bcbd22',  # Olive
    }

    # Custom map order
    map_order = ['well-formed', 'narrow-bicon', 'narrow-bicon-de', 'tree']

    # Map name display mapping
    map_display_names = {
        'narrow-bicon': 'narrow-bi',
        'narrow-bicon-de': 'narrow-bi-dead'
    }

    # Function to convert algorithm names for display
    def format_algo_name(algo):
        """Convert algorithm name to display format (uppercase, adaptive-sharp -> A♯)"""
        if algo == 'adaptive-sharp':
            return 'A♯'
        elif algo == 'adaptive-sharp-cpp':
            return 'A♯-CPP'
        else:
            return algo.upper()

    all_maps = df['map_name'].unique()
    maps = [m for m in map_order if m in all_maps]  # Keep only maps that exist in data

    # Only output specific metrics
    allowed_metrics = [
        'metrics_makespan',
        'metrics_response_time',
        'run_wall_time_seconds',
        'metrics_computation_time_seconds',
        'metrics_tasks_completed'
    ]
    metric_columns = [m for m in metric_columns if m in allowed_metrics]

    # Coerce metric columns to numeric to keep plotting code predictable.
    df = df.copy()
    for metric in metric_columns:
        if metric in df.columns:
            if pd.api.types.is_bool_dtype(df[metric]):
                df[metric] = df[metric].astype(float)
            else:
                df[metric] = pd.to_numeric(df[metric], errors='coerce')

    # DISABLED: Individual metric plots (per-map subplots)
    # for metric in metric_columns:
    #     if metric not in df:
    #         continue
    #
    #     series = df[metric]
    #     if series.dropna().empty:
    #         continue
    #
    #     metric_label = metric.replace('metrics_', '').replace('_', ' ').title()
    #
    #     # Create a figure with subplots for each map
    #     num_maps = len(maps)
    #     fig, axes = plt.subplots(num_maps, 3, figsize=(20, 5 * num_maps))
    #
    #     # Ensure axes is 2D even with single map
    #     if num_maps == 1:
    #         axes = axes.reshape(1, -1)
    #
    #     for idx, map_name in enumerate(maps):
    #         map_df = df[df['map_name'] == map_name].copy()
    #
    #         if map_df.empty:
    #             continue
    #
    #         # Boxplot by algorithm
    #         sns.boxplot(data=map_df, x='algorithm', y=metric, order=algos,
    #                    palette=[algo_colors[a] for a in algos], ax=axes[idx, 0])
    #         axes[idx, 0].set_title(f'{metric_label} by Algorithm ({map_name})')
    #         axes[idx, 0].set_xlabel('Algorithm')
    #         axes[idx, 0].set_ylabel(metric_label)
    #         axes[idx, 0].tick_params(axis='x', rotation=45)
    #
    #         # Line plot: metric vs num_agents
    #         trend_agents = (
    #             map_df.groupby(['num_agents', 'algorithm'])[metric]
    #             .mean()
    #             .reset_index()
    #         )
    #         if not trend_agents.empty:
    #             sns.lineplot(data=trend_agents, x='num_agents', y=metric, hue='algorithm',
    #                         hue_order=algos, palette=algo_colors, ax=axes[idx, 1], marker='o')
    #             axes[idx, 1].set_title(f'{metric_label} vs Num Agents ({map_name})')
    #             axes[idx, 1].set_xlabel('Number of Agents')
    #             axes[idx, 1].set_ylabel(metric_label)
    #             axes[idx, 1].legend(title='Algorithm')
    #             axes[idx, 1].grid(True, alpha=0.3)
    #         else:
    #             axes[idx, 1].text(0.5, 0.5, 'Insufficient data', ha='center', va='center')
    #             axes[idx, 1].set_axis_off()
    #
    #         # Heatmap: metric by task_spawn_prob and algorithm
    #         pivot_prob = map_df.pivot_table(values=metric, index='task_spawn_prob', columns='algorithm', aggfunc='mean')
    #         pivot_prob = pivot_prob.reindex(columns=algos)
    #         sns.heatmap(pivot_prob, annot=True, fmt='.2f', cmap='coolwarm', ax=axes[idx, 2])
    #         axes[idx, 2].set_title(f'{metric_label} Heatmap ({map_name})')
    #         axes[idx, 2].set_xlabel('Algorithm')
    #         axes[idx, 2].set_ylabel('Task Spawn Probability')
    #
    #     fig.tight_layout()
    #     output_path = plots_dir / f"{metric}.png"
    #     fig.savefig(output_path, dpi=150)
    #     plt.close(fig)

    # DISABLED: Overall comparison plots across maps
    # for metric in metric_columns:
    #     if metric not in df:
    #         continue
    #
    #     series = df[metric]
    #     if series.dropna().empty:
    #         continue
    #
    #     metric_label = metric.replace('metrics_', '').replace('_', ' ').title()
    #
    #     fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    #
    #     # Overall comparison across all configurations
    #     sns.boxplot(data=df, x='algorithm', y=metric, order=algos,
    #                palette=[algo_colors[a] for a in algos], ax=axes[0])
    #     axes[0].set_title(f'{metric_label} by Algorithm (All Maps)')
    #     axes[0].set_xlabel('Algorithm')
    #     axes[0].set_ylabel(metric_label)
    #     axes[0].tick_params(axis='x', rotation=45)
    #
    #     # Comparison by map
    #     sns.boxplot(data=df, x='map_name', y=metric, hue='algorithm',
    #                hue_order=algos, palette=algo_colors, ax=axes[1])
    #     axes[1].set_title(f'{metric_label} by Map and Algorithm')
    #     axes[1].set_xlabel('Map')
    #     axes[1].set_ylabel(metric_label)
    #     axes[1].tick_params(axis='x', rotation=45)
    #     axes[1].legend(title='Algorithm')
    #
    #     # Success rate comparison (if applicable)
    #     # Use df_full to calculate success rate (not df which may be SUCCESS-only)
    #     df_for_success = df_full if df_full is not None else df
    #     if 'metrics_success' in df_for_success.columns:
    #         # Calculate success rate: count True / total runs per configuration
    #         def calc_success_rate(group):
    #             total = len(group)
    #             # Handle NaN values (from TIMEOUT) as failures
    #             successes = group['metrics_success'].fillna(False).astype(bool).sum()
    #             return successes / total if total > 0 else 0.0
    #
    #         success_rate = df_for_success.groupby(['map_name', 'algorithm'], group_keys=False).apply(calc_success_rate).reset_index()
    #         success_rate.columns = ['map_name', 'algorithm', 'success_rate']
    #         success_rate_pivot = success_rate.pivot(index='map_name', columns='algorithm', values='success_rate')
    #         sns.heatmap(success_rate_pivot, annot=True, fmt='.2f', cmap='RdYlGn', ax=axes[2], vmin=0, vmax=1)
    #         axes[2].set_title('Success Rate by Map and Algorithm')
    #         axes[2].set_xlabel('Algorithm')
    #         axes[2].set_ylabel('Map')
    #     else:
    #         axes[2].text(0.5, 0.5, 'Success rate data not available', ha='center', va='center')
    #         axes[2].set_axis_off()
    #
    #     fig.tight_layout()
    #     output_path = plots_dir / f"{metric}_overall.png"
    #     fig.savefig(output_path, dpi=150)
    #     plt.close(fig)

    # DISABLED: Success rate comparison bar chart
    # print("\nGenerating success rate plot...")
    # if df_full is not None and 'metrics_success' in df_full.columns:
    #     fig, axes = plt.subplots(len(maps), 1, figsize=(25, 5 * len(maps)))
    #     if len(maps) == 1:
    #         axes = [axes]
    #
    #     fig.suptitle('Success Rate by Configuration and Algorithm', fontsize=16, fontweight='bold')
    #
    #     for idx, map_name in enumerate(maps):
    #         map_df = df_full[df_full['map_name'] == map_name]
    #         if map_df.empty:
    #             axes[idx].text(0.5, 0.5, f'No data for {map_name}', ha='center', va='center')
    #             axes[idx].set_axis_off()
    #             continue
    #
    #         # Calculate success rate
    #         def calc_success_rate(group):
    #             total = len(group)
    #             successes = group['metrics_success'].fillna(False).astype(bool).sum()
    #             return successes / total if total > 0 else 0.0
    #
    #         success_rate = map_df.groupby(['num_agents', 'task_spawn_prob', 'algorithm'], group_keys=False).apply(
    #             calc_success_rate
    #         ).reset_index()
    #         success_rate.columns = ['num_agents', 'task_spawn_prob', 'algorithm', 'success_rate']
    #
    #         # Create pivot table for mean
    #         pivot = success_rate.pivot_table(
    #             values='success_rate',
    #             index=['num_agents', 'task_spawn_prob'],
    #             columns='algorithm',
    #             aggfunc='mean'
    #         ).reindex(columns=algos)
    #
    #         # Create pivot table for standard deviation
    #         pivot_std = success_rate.pivot_table(
    #             values='success_rate',
    #             index=['num_agents', 'task_spawn_prob'],
    #             columns='algorithm',
    #             aggfunc='std'
    #         ).reindex(columns=algos)
    #
    #         # Create grouped bar chart
    #         x_labels = [f"A{int(agents)}\nP{prob}" for agents, prob in pivot.index]
    #         x = np.arange(len(x_labels)) * 2.5  # Add spacing between groups
    #         width = 2.0 / len(algos)  # Thicker bars
    #
    #         for i, algo in enumerate(algos):
    #             values = pivot[algo].values * 100  # Convert to percentage
    #             offset = width * (i - len(algos)/2 + 0.5)
    #             
    #             # Calculate error bars (standard deviation)
    #             yerr = None
    #             if SHOW_ERROR_BARS:
    #                 std_values = pivot_std[algo].values * 100
    #                 # Only use yerr if there are valid (non-NaN) values
    #                 if not pd.isna(std_values).all():
    #                     yerr = np.where(pd.isna(std_values), 0, std_values)
    #             
    #             axes[idx].bar(x + offset, values, width, label=algo,
    #                          color=algo_colors[algo], alpha=0.8, yerr=yerr,
    #                          error_kw={'linewidth': 1, 'ecolor': 'black', 'capsize': 3})
    #
    #         axes[idx].set_xlabel('Configuration (Agents / Probability)', fontsize=12)
    #         axes[idx].set_ylabel('Success Rate (%)', fontsize=12)
    #         axes[idx].set_title(f'{map_name}', fontsize=14)
    #         axes[idx].set_xticks(x)
    #         axes[idx].set_xticklabels(x_labels, fontsize=11)
    #         axes[idx].legend(title='Algorithm', loc='upper left', fontsize=10)
    #         axes[idx].grid(True, alpha=0.3, axis='y')
    #         axes[idx].set_ylim(0, 105)  # 0-100% with some margin
    #         
    #         # Remove extra margins on x-axis
    #         if len(x) > 0:
    #             axes[idx].set_xlim(x[0] - width * len(algos), x[-1] + width * len(algos))
    #
    #     fig.tight_layout()
    #     output_path = plots_dir / "success_rate_comparison.png"
    #     fig.savefig(output_path, dpi=150, bbox_inches='tight')
    #     plt.close(fig)
    #     print(f"  - Success rate plot saved to: {output_path}")

    # Create heatmap visualization for success rate
    print("\nGenerating success rate heatmap...")
    if df_full is not None and 'metrics_success' in df_full.columns:
        # Get all unique values for consistent indexing
        all_probs = sorted(df_full['task_spawn_prob'].unique())
        all_agents = sorted(df_full['num_agents'].unique())

        # Make it wider to avoid vertical elongation
        fig, axes = plt.subplots(len(maps), len(algos), figsize=(6 * len(algos), 5 * len(maps)))
        if len(maps) == 1 and len(algos) == 1:
            axes = np.array([[axes]])
        elif len(maps) == 1:
            axes = axes.reshape(1, -1)
        elif len(algos) == 1:
            axes = axes.reshape(-1, 1)

        # fig.suptitle('Success Rate Heatmap (rows=maps, cols=algorithms)', fontsize=22, fontweight='bold')

        for row_idx, map_name in enumerate(maps):
            for col_idx, algo in enumerate(algos):
                ax = axes[row_idx, col_idx]

                # Filter data for this map and algorithm
                map_algo_df = df_full[(df_full['map_name'] == map_name) & (df_full['algorithm'] == algo)]

                if map_algo_df.empty:
                    ax.text(0.5, 0.5, 'No data', ha='center', va='center')
                    ax.set_axis_off()
                    continue

                # Calculate success rate
                def calc_success_rate(group):
                    total = len(group)
                    successes = group['metrics_success'].fillna(False).astype(bool).sum()
                    return successes / total if total > 0 else 0.0

                success_rate = map_algo_df.groupby(['task_spawn_prob', 'num_agents'], group_keys=False).apply(
                    calc_success_rate
                ).reset_index()
                success_rate.columns = ['task_spawn_prob', 'num_agents', 'success_rate']

                # Create pivot table for heatmap with explicit index/columns
                pivot = success_rate.pivot(index='task_spawn_prob', columns='num_agents', values='success_rate')

                # Reindex to ensure all combinations are present
                pivot = pivot.reindex(index=all_probs, columns=all_agents)
                pivot = pivot.sort_index(ascending=False)  # Higher prob at top
                pivot = pivot * 100  # Convert to percentage

                # Draw heatmap
                sns.heatmap(pivot, annot=True, fmt='.0f', cmap='RdYlGn', ax=ax,
                           vmin=0, vmax=100, cbar_kws={'label': 'Success Rate (%)'},
                           mask=pivot.isna(), annot_kws={'fontsize': 18}, square=True)  # Mask missing values
                
                # Adjust colorbar font size
                if ax.collections:
                    cbar = ax.collections[0].colorbar
                    if cbar:
                        cbar.ax.tick_params(labelsize=24)
                        cbar.set_label('Success Rate (%)', size=24)

                # Set title
                if row_idx == 0:
                    ax.set_title(f'{format_algo_name(algo)}', fontweight='bold', color=algo_colors[algo], fontsize=24)
                else:
                    ax.set_title('')

                if col_idx == 0:
                    display_name = map_display_names.get(map_name, map_name)
                    # Use TeX notation to make only the map name bold
                    # Note: hyphens in map names are fine in TeX math mode
                    ax.set_ylabel(r'$\bf{' + display_name + r'}$' + '\nTask Generation Rate', fontsize=24)
                else:
                    ax.set_ylabel('')

                if row_idx == len(maps) - 1:
                    ax.set_xlabel('Number of Agents', fontsize=24)
                else:
                    ax.set_xlabel('')
                
                # Set tick label font sizes
                ax.tick_params(axis='both', labelsize=24)

        # Adjust layout
        fig.tight_layout()
        output_path = plots_dir / "success_rate_heatmap.png"
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  - Success rate heatmap saved to: {output_path}")

    # DISABLED: Tasks completed heatmap
    # print("\nGenerating tasks completed heatmap...")
    # if 'metrics_tasks_completed' in df.columns:
    #     # Get all unique values for consistent indexing
    #     all_probs = sorted(df['task_spawn_prob'].unique())
    #     all_agents = sorted(df['num_agents'].unique())
    #
    #     fig, axes = plt.subplots(len(maps), len(algos), figsize=(4 * len(algos), 4 * len(maps)))
    #     if len(maps) == 1 and len(algos) == 1:
    #         axes = np.array([[axes]])
    #     elif len(maps) == 1:
    #         axes = axes.reshape(1, -1)
    #     elif len(algos) == 1:
    #         axes = axes.reshape(-1, 1)
    #
    #     fig.suptitle('Tasks Completed Heatmap (rows=maps, cols=algorithms)', fontsize=16, fontweight='bold')
    #
    #     for row_idx, map_name in enumerate(maps):
    #         for col_idx, algo in enumerate(algos):
    #             ax = axes[row_idx, col_idx]
    #
    #             # Filter data for this map and algorithm
    #             map_algo_df = df[(df['map_name'] == map_name) & (df['algorithm'] == algo)]
    #
    #             if map_algo_df.empty:
    #                 ax.text(0.5, 0.5, 'No data', ha='center', va='center')
    #                 ax.set_axis_off()
    #                 continue
    #
    #             # Calculate mean tasks completed
    #             tasks_completed = map_algo_df.groupby(['task_spawn_prob', 'num_agents'])['metrics_tasks_completed'].mean().reset_index()
    #
    #             # Create pivot table for heatmap with explicit index/columns
    #             pivot = tasks_completed.pivot(index='task_spawn_prob', columns='num_agents', values='metrics_tasks_completed')
    #
    #             # Reindex to ensure all combinations are present
    #             pivot = pivot.reindex(index=all_probs, columns=all_agents)
    #             pivot = pivot.sort_index(ascending=False)  # Higher prob at top
    #
    #             # Draw heatmap
    #             sns.heatmap(pivot, annot=True, fmt='.0f', cmap='YlGnBu', ax=ax,
    #                        cbar_kws={'label': 'Tasks Completed'},
    #                        mask=pivot.isna())  # Mask missing values
    #
    #             # Set title
    #             if row_idx == 0:
    #                 ax.set_title(f'{algo}', fontweight='bold', color=algo_colors[algo])
    #             else:
    #                 ax.set_title('')
    #
    #             if col_idx == 0:
    #                 ax.set_ylabel(f'{map_name}\nTask Spawn Prob', fontweight='bold')
    #             else:
    #                 ax.set_ylabel('')
    #
    #             if row_idx == len(maps) - 1:
    #                 ax.set_xlabel('Number of Agents')
    #             else:
    #                 ax.set_xlabel('')
    #
    #     fig.tight_layout()
    #     output_path = plots_dir / "tasks_completed_heatmap.png"
    #     fig.savefig(output_path, dpi=150, bbox_inches='tight')
    #     plt.close(fig)
    #     print(f"  - Tasks completed heatmap saved to: {output_path}")

    # Per-configuration plots are disabled to reduce output volume
    # (Uncomment the code in git history if needed)

    # Create summary comparison grid for each metric
    print("\nGenerating metric comparison grids...")
    # CHANGED: Save directly to plots_dir instead of creating comparison_grids subdirectory
    # grid_dir = plots_dir / "comparison_grids"
    # grid_dir.mkdir(exist_ok=True)

    # Only use allowed metrics for grids
    grid_metrics = [m for m in metric_columns if m in allowed_metrics]

    for metric in grid_metrics:
        if metric not in df.columns:
            continue

        metric_label = metric.replace('metrics_', '').replace('_', ' ').title()
        if 'Response Time' in metric_label:
            metric_label = metric_label.replace('Response Time', 'Service Time')

        # Create a grid: rows=maps, cols=configurations
        fig, axes = plt.subplots(len(maps), 1, figsize=(35, 5 * len(maps)))
        axes = np.atleast_1d(axes)

        # fig.suptitle(f'{metric_label} - All Configurations Comparison', fontsize=22, fontweight='bold')

        for idx, map_name in enumerate(maps):
            map_df = df[df['map_name'] == map_name]
            if map_df.empty:
                axes[idx].text(0.5, 0.5, f'No data for {map_name}', ha='center', va='center')
                axes[idx].set_axis_off()
                continue

            # Create pivot table for mean
            pivot = map_df.pivot_table(
                values=metric,
                index=['num_agents', 'task_spawn_prob'],
                columns='algorithm',
                aggfunc='mean'
            ).reindex(columns=algos)

            # Create pivot table for standard deviation
            pivot_std = map_df.pivot_table(
                values=metric,
                index=['num_agents', 'task_spawn_prob'],
                columns='algorithm',
                aggfunc='std'
            ).reindex(columns=algos)

            # Create grouped bar chart
            x_labels = [f"A{int(agents)}\nP{prob}" for agents, prob in pivot.index]
            x = np.arange(len(x_labels)) * 2.5  # Add spacing between groups
            width = 2.0 / len(algos)  # Even thicker bars

            for i, algo in enumerate(algos):
                values = pivot[algo].values
                offset = width * (i - len(algos)/2 + 0.5)
                
                # Calculate error bars (standard deviation)
                yerr = None
                if SHOW_ERROR_BARS:
                    std_values = pivot_std[algo].values
                    # Only use yerr if there are valid (non-NaN) values
                    if not pd.isna(std_values).all():
                        yerr = np.where(pd.isna(std_values), 0, std_values)
                
                axes[idx].bar(x + offset, values, width, label=format_algo_name(algo),
                             color=algo_colors[algo], alpha=0.8, yerr=yerr,
                             error_kw={'linewidth': 1, 'ecolor': 'black', 'capsize': 3})

            axes[idx].set_xlabel('Configuration (Agents / Probability)', fontsize=20)
            axes[idx].set_ylabel(metric_label, fontsize=20)
            display_name = map_display_names.get(map_name, map_name)
            axes[idx].set_title(f'{display_name}', fontsize=24, fontweight='bold')
            axes[idx].set_xticks(x)
            axes[idx].set_xticklabels(x_labels, fontsize=18)
            # axes[idx].legend(title='Algorithm', loc='upper left', fontsize=18, title_fontsize=18)
            axes[idx].grid(True, alpha=0.3, axis='y')
            axes[idx].tick_params(axis='y', labelsize=18)
            
        # Add single legend at the bottom
        # Get handles and labels from the first axis that has data
        handles, labels = [], []
        for ax in axes.flatten():
            h, l = ax.get_legend_handles_labels()
            if h:
                handles, labels = h, l
                break
        
        if handles:
            fig.legend(handles, labels, loc='upper center', ncol=len(algos), fontsize=18, 
                      bbox_to_anchor=(0.5, 0.055), frameon=False)

        # Adjust layout to make room for legend at bottom
        fig.tight_layout(rect=[0, 0.06, 1, 1])
        
        # Rename output file if needed (response_time -> service_time)
        filename_metric = metric
        if 'response_time' in metric:
            filename_metric = metric.replace('response_time', 'service_time')
            
        output_path = plots_dir / f"{filename_metric}_grid.png"
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

    print(f"  - Comparison grid plots saved to: {plots_dir}")
    print(f"\nAll plots saved to: {plots_dir}")


def cliffs_delta(x, y):
    """
    Calculate Cliff's delta effect size for ordinal/continuous data.

    Cliff's delta measures the degree of dominance of one distribution over another.
    δ = (# pairs where x > y - # pairs where x < y) / (n1 * n2)

    Args:
        x: numpy array of values for group 1
        y: numpy array of values for group 2

    Returns:
        delta: Cliff's delta (-1 to 1)
            Positive: x tends to be larger than y
            Negative: x tends to be smaller than y
        interpretation: Effect size interpretation string

    Interpretation (Romano et al., 2006):
        |δ| < 0.147: negligible
        0.147 ≤ |δ| < 0.330: small
        0.330 ≤ |δ| < 0.474: medium
        |δ| ≥ 0.474: large
    """
    n1, n2 = len(x), len(y)

    if n1 == 0 or n2 == 0:
        return 0.0, "undefined"

    # Count dominance relationships
    greater = sum(1 for a in x for b in y if a > b)
    less = sum(1 for a in x for b in y if a < b)

    delta = (greater - less) / (n1 * n2)

    # Interpret effect size (Romano et al., 2006)
    abs_delta = abs(delta)
    if abs_delta < 0.147:
        interpretation = "negligible"
    elif abs_delta < 0.330:
        interpretation = "small"
    elif abs_delta < 0.474:
        interpretation = "medium"
    else:
        interpretation = "large"

    return delta, interpretation


def perform_statistical_tests(df_success_only, stats_df, metric_columns):
    """Perform Friedman test and post-hoc pairwise comparisons.
    
    Tests are only performed on algorithms with 100% success rate for each configuration.
    (I.e., for a given (map, agents, spawn_prob), we include only algorithms that
    succeeded in all runs for that configuration.)
    
    For paired tests (Friedman / Wilcoxon signed-rank), runs are paired by
    `run_index` when available, otherwise `random_seed`. If neither column exists,
    the configuration is skipped.
    
    Args:
        df_success_only: DataFrame with success-only runs
        stats_df: Statistics DataFrame with success_rate column
        metric_columns: List of metrics to test
        
    Returns:
        Dictionary with test results
    """
    
    preferred_order = ['tp', 'pibt', 'pibttp', 'pibttp-ta', 'sharp', 'adaptive-sharp', 'sharp-cpp', 'adaptive-sharp-cpp']
    success_rate_lookup = {}
    if not stats_df.empty and 'success_rate' in stats_df.columns:
        cols = ['map_name', 'num_agents', 'task_spawn_prob', 'algorithm', 'success_rate']
        for row in stats_df[cols].dropna(subset=['map_name', 'algorithm']).itertuples(index=False):
            success_rate_lookup[(row.map_name, row.num_agents, row.task_spawn_prob, row.algorithm)] = row.success_rate
    
    # Only test these metrics
    test_metrics = ['metrics_makespan', 'metrics_service_time']
    test_metrics = [m for m in test_metrics if m in metric_columns]
    
    if not test_metrics:
        print("\nNo testable metrics found (makespan or service_time)")
        return {}
    
    results = {}
    
    print("\n" + "=" * 100)
    print("STATISTICAL SIGNIFICANCE TESTS")
    print("=" * 100)
    print("\nTesting metrics:", test_metrics)
    print("Approach: Friedman test + Wilcoxon signed-rank test with Holm-Bonferroni correction")
    print("\nNote: Tests are only performed on algorithms with 100% success rate for each configuration.")
    
    for map_name in sorted(df_success_only['map_name'].unique()):
        print(f"\n### Map: {map_name}")
        map_df = df_success_only[df_success_only['map_name'] == map_name]
        
        if map_df.empty:
            print("  -> No data available")
            continue

        map_algos = map_df['algorithm'].dropna().unique().tolist()
        ordered_map_algos = [a for a in preferred_order if a in map_algos]
        ordered_map_algos += [a for a in sorted(map_algos) if a not in ordered_map_algos]
        print(f"Algorithms present: {ordered_map_algos}")
        
        # Get all configurations for this map
        configs = map_df.groupby(['num_agents', 'task_spawn_prob']).size().reset_index()[['num_agents', 'task_spawn_prob']]
        
        for _, config_row in configs.iterrows():
            num_agents = config_row['num_agents']
            task_prob = config_row['task_spawn_prob']
            
            config_key = f"{map_name}_a{num_agents}_p{task_prob}"
            results[config_key] = {}
            
            print(f"\n  Configuration: agents={num_agents}, prob={task_prob}")
            
            config_df = map_df[
                (map_df['num_agents'] == num_agents) &
                (map_df['task_spawn_prob'] == task_prob)
            ]

            # Filter algorithms to those that succeeded in all runs for this configuration (if success_rate is known).
            present_algos = config_df['algorithm'].dropna().unique().tolist()
            ordered_present_algos = [a for a in preferred_order if a in present_algos]
            ordered_present_algos += [a for a in sorted(present_algos) if a not in ordered_present_algos]
            if success_rate_lookup:
                allowed_algos = [
                    algo for algo in ordered_present_algos
                    if success_rate_lookup.get((map_name, num_agents, task_prob, algo), 0.0) >= 1.0 - 1e-12
                ]
            else:
                allowed_algos = ordered_present_algos

            if len(allowed_algos) < 2:
                print(f"    -> Skipping (fewer than 2 algorithms with 100% success): {allowed_algos}")
                continue

            # Pairing requirement: run_index or random_seed is REQUIRED
            pairing_key = None
            if 'run_index' in config_df.columns:
                pairing_key = 'run_index'
            elif 'random_seed' in config_df.columns:
                pairing_key = 'random_seed'
            else:
                # No pairing key available - skip statistical tests for this configuration
                print(f"    ⚠️ SKIPPED: No pairing key available")
                print(f"              Paired statistical tests require run_index or random_seed")
                continue

            for metric in test_metrics:
                if metric not in config_df.columns:
                    continue

                # Prepare paired data matrix (rows=runs, cols=algorithms).
                metric_label = metric.replace('metrics_', '')

                # Use pairing key to organize data
                metric_subset = config_df[config_df['algorithm'].isin(allowed_algos)][
                    ['algorithm', metric, pairing_key]
                ].copy()
                metric_subset = metric_subset.dropna(subset=[pairing_key, metric])

                wide = metric_subset.pivot_table(
                    index=pairing_key,
                    columns='algorithm',
                    values=metric,
                    aggfunc='first'
                )

                # Ensure consistent algorithm order, and require complete cases for paired tests
                wide = wide.reindex(columns=[a for a in allowed_algos if a in wide.columns])
                wide = wide.dropna(axis=0, how='any')

                n_algos = wide.shape[1]
                n_samples = wide.shape[0]

                if n_algos < 2:
                    print(f"    {metric_label}: insufficient algorithms with paired data ({n_algos})")
                    continue

                # Sample size check: require n >= 5 for sufficient statistical power
                if n_samples < 5:
                    print(f"    {metric_label}: Skipped (n={n_samples} < 5, insufficient power)")
                    continue

                algo_names = [a for a in allowed_algos if a in wide.columns]
                data_by_algo = {}
                for algo in algo_names:
                    data_by_algo[algo] = wide[algo].to_numpy(dtype=float, copy=False)
                
                # Perform Friedman test (or direct Wilcoxon for 2 algorithms)
                algo_names = [a for a in allowed_algos if a in data_by_algo]
                data_arrays = [data_by_algo[algo] for algo in algo_names]
                
                try:
                    if len(algo_names) == 2:
                        # For exactly 2 algorithms, use Wilcoxon directly
                        a_values = data_by_algo[algo_names[0]]
                        b_values = data_by_algo[algo_names[1]]
                        diffs = a_values - b_values
                        if np.allclose(diffs, 0.0):
                            wilcoxon_stat, wilcoxon_p = 0.0, 1.0
                        else:
                            wilcoxon_stat, wilcoxon_p = stats.wilcoxon(
                                a_values,
                                b_values,
                                alternative='two-sided'
                            )

                        print(f"    {metric_label}: Wilcoxon signed-rank test (2 algorithms, n={n_samples}, pairing={pairing_key})")

                        # Determine which is better
                        mean_a = np.mean(a_values)
                        mean_b = np.mean(b_values)
                        better = algo_names[0] if mean_a < mean_b else algo_names[1]

                        # Calculate effect size
                        delta, delta_interp = cliffs_delta(a_values, b_values)

                        is_sig = wilcoxon_p < 0.05
                        sig_marker = " *SIGNIFICANT*" if is_sig else " (not significant)"

                        print(f"      {algo_names[0]} vs {algo_names[1]}: "
                              f"p={wilcoxon_p:.4e}{sig_marker}, "
                              f"δ={delta:.2f} ({delta_interp})")
                        print(f"        Better algorithm: {better}")

                        # Store results in same format
                        results[config_key][metric] = {
                            'algorithms': algo_names,
                            'test_type': 'wilcoxon_2sample',
                            'pairing_key': pairing_key,
                            'n_samples': int(n_samples),
                            'statistic': wilcoxon_stat,
                            'p_value': wilcoxon_p,
                            'pairwise': {
                                f"{algo_names[0]}_vs_{algo_names[1]}": {
                                    'statistic': wilcoxon_stat,
                                    'p_value': wilcoxon_p,
                                    'significant': is_sig,
                                    'better': better,
                                    'cliffs_delta': delta,
                                    'effect_size': delta_interp
                                }
                            }
                        }
                        
                    elif len(algo_names) >= 3:
                        # For 3+ algorithms, use Friedman test
                        friedman_stat, friedman_p = stats.friedmanchisquare(*data_arrays)
                        
                        print(f"    {metric_label}: Friedman (n={n_samples}, pairing={pairing_key or 'order'}) χ²={friedman_stat:.4f}, p={friedman_p:.4e}", end="")
                        
                        results[config_key][metric] = {
                            'algorithms': algo_names,
                            'test_type': 'friedman',
                            'pairing_key': pairing_key or 'order',
                            'n_samples': int(n_samples),
                            'friedman_statistic': friedman_stat,
                            'friedman_p': friedman_p,
                            'pairwise': {}
                        }
                        
                        if friedman_p < 0.05:
                            print(" *SIGNIFICANT*")

                            # Perform post-hoc pairwise Wilcoxon tests with Holm-Bonferroni correction
                            n_comparisons = len(algo_names) * (len(algo_names) - 1) // 2

                            # Collect p-values and metadata for all comparisons
                            p_values = []
                            comparisons = []
                            stats_list = []

                            for i in range(len(algo_names)):
                                for j in range(i + 1, len(algo_names)):
                                    algo_a = algo_names[i]
                                    algo_b = algo_names[j]

                                    try:
                                        a_values = data_by_algo[algo_a]
                                        b_values = data_by_algo[algo_b]
                                        diffs = a_values - b_values

                                        # Wilcoxon signed-rank test (paired)
                                        if np.allclose(diffs, 0.0):
                                            wilcoxon_stat, wilcoxon_p = 0.0, 1.0
                                        else:
                                            wilcoxon_stat, wilcoxon_p = stats.wilcoxon(
                                                a_values,
                                                b_values,
                                                alternative='two-sided'
                                            )

                                        p_values.append(wilcoxon_p)
                                        comparisons.append((algo_a, algo_b))

                                        # Calculate statistics and effect size
                                        mean_a = np.mean(a_values)
                                        mean_b = np.mean(b_values)
                                        better = algo_a if mean_a < mean_b else algo_b
                                        delta, delta_interp = cliffs_delta(a_values, b_values)

                                        stats_list.append({
                                            'algo_a': algo_a,
                                            'algo_b': algo_b,
                                            'statistic': wilcoxon_stat,
                                            'p_value': wilcoxon_p,
                                            'better': better,
                                            'cliffs_delta': delta,
                                            'effect_size': delta_interp
                                        })

                                    except ValueError as e:
                                        print(f"        {algo_a} vs {algo_b}: test failed ({e})")
                                        p_values.append(1.0)  # Failed tests get p=1.0
                                        comparisons.append((algo_a, algo_b))

                            # Apply Holm-Bonferroni correction
                            reject, p_adjusted, _, _ = multipletests(
                                p_values,
                                alpha=0.05,
                                method='holm'
                            )

                            print(f"      Post-hoc tests (Holm-Bonferroni, {n_comparisons} comparisons):")

                            # Output results with adjusted p-values
                            for idx, s in enumerate(stats_list):
                                is_sig = reject[idx]
                                sig_marker = " *" if is_sig else ""

                                print(f"        {s['algo_a']} vs {s['algo_b']}: "
                                      f"p={s['p_value']:.4e}, p_adj={p_adjusted[idx]:.4e}{sig_marker}, "
                                      f"δ={s['cliffs_delta']:.2f} ({s['effect_size']}), "
                                      f"better: {s['better']}")

                                # Save results
                                results[config_key][metric]['pairwise'][f"{s['algo_a']}_vs_{s['algo_b']}"] = {
                                    'statistic': s['statistic'],
                                    'p_value': s['p_value'],
                                    'p_adjusted': p_adjusted[idx],
                                    'significant': is_sig,
                                    'better': s['better'],
                                    'cliffs_delta': s['cliffs_delta'],
                                    'effect_size': s['effect_size']
                                }
                        else:
                            print(" (not significant)")
                    else:
                        print(f"    {metric_label}: insufficient algorithms ({len(algo_names)})")
                        
                except ValueError as e:
                    print(f"    {metric_label}: statistical test failed ({e})")

    
    return results


def save_statistical_tests_report(test_results, experiment_dir):
    """Save statistical test results to a text file.
    
    Args:
        test_results: Dictionary returned from perform_statistical_tests
        experiment_dir: Path to experiment directory
    """
    
    if not test_results:
        print("\nNo statistical test results to save")
        return
    
    report_path = os.path.join(experiment_dir, 'statistical_tests.txt')
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 100 + "\n")
        f.write("STATISTICAL SIGNIFICANCE TESTS\n")
        f.write("=" * 100 + "\n\n")
        
        f.write("Test Approach:\n")
        f.write("  - Friedman test: Non-parametric test for differences across algorithms\n")
        f.write("  - Post-hoc: Wilcoxon signed-rank test with Holm-Bonferroni correction\n")
        f.write("  - Significance level: α = 0.05\n\n")
        
        f.write("Note: Tests only performed on algorithms with 100% success rate for each configuration.\n\n")
        
        # Group results by map
        configs_by_map = {}
        for config_key, config_results in test_results.items():
            # Parse config_key: "map_name_aXX_pX.X"
            parts = config_key.split('_a')
            if len(parts) < 2:
                continue
            map_name = parts[0]
            if map_name not in configs_by_map:
                configs_by_map[map_name] = []
            configs_by_map[map_name].append((config_key, config_results))
        
        for map_name in sorted(configs_by_map.keys()):
            f.write("=" * 80 + "\n")
            f.write(f"Map: {map_name}\n")
            f.write("=" * 80 + "\n\n")
            
            for config_key, config_results in sorted(configs_by_map[map_name]):
                # Extract configuration details from key
                parts = config_key.split('_')
                agents_part = [p for p in parts if p.startswith('a')]
                prob_part = [p for p in parts if p.startswith('p')]
                
                if agents_part and prob_part:
                    f.write(f"\nConfiguration: {agents_part[0]}, {prob_part[0]}\n")
                    f.write("-" * 60 + "\n")
                
                for metric, results in config_results.items():
                    metric_label = metric.replace('metrics_', '').upper()
                    f.write(f"\n  {metric_label}:\n")
                    f.write(f"    Algorithms tested: {results['algorithms']}\n")
                    if 'n_samples' in results:
                        pairing_key = results.get('pairing_key', 'unknown')
                        f.write(f"    Samples (paired runs): n = {results['n_samples']} (pairing = {pairing_key})\n")
                    if 'friedman_statistic' in results:
                        f.write(f"    Friedman χ² = {results['friedman_statistic']:.4f}, p = {results['friedman_p']:.4e}\n")
                    elif 'statistic' in results:
                        f.write(f"    Wilcoxon statistic = {results['statistic']:.4f}, p = {results['p_value']:.4e}\n")
                    
                    p_value = results.get('friedman_p', results.get('p_value'))
                    if p_value < 0.05:
                        f.write("    Result: SIGNIFICANT DIFFERENCE DETECTED\n\n")
                        
                        if results['pairwise']:
                            f.write("    Post-hoc pairwise comparisons (Holm-Bonferroni):\n")
                            
                            for pair_key, pair_result in sorted(results['pairwise'].items()):
                                algo_a, algo_b = pair_key.replace('_vs_', ' vs ').split(' vs ')
                                sig_marker = " ***" if pair_result['significant'] else ""
                                p_adj = pair_result.get('p_adjusted')
                                if p_adj is None:
                                    f.write(f"      {algo_a} vs {algo_b}: p = {pair_result['p_value']:.4e}{sig_marker}\n")
                                else:
                                    f.write(
                                        f"      {algo_a} vs {algo_b}: p = {pair_result['p_value']:.4e}, "
                                        f"p_adj = {p_adj:.4e}{sig_marker}\n"
                                    )
                                f.write(f"        Better algorithm: {pair_result['better']}\n")
                    else:
                        f.write("    Result: No significant difference\n")
            
            f.write("\n")
        
        f.write("\n" + "=" * 100 + "\n")
        f.write("Legend:\n")
        f.write("  *** = Significant at Holm-Bonferroni-corrected alpha level\n")
        f.write("  'Better' = Algorithm with lower mean value (makespan/time)\n")
        f.write("=" * 100 + "\n")
    
    print(f"\nStatistical test results saved to: {report_path}")


def save_summary_report(stats_df, df, metric_columns, experiment_dir):
    """Create a text report summarizing all metrics."""

    report_path = os.path.join(experiment_dir, 'algo_comparison_report.txt')

    # Fixed algorithm order
    algo_order = ['tp', 'pibt', 'pibttp', 'pibttp-ta', 'sharp', 'adaptive-sharp', 'sharp-cpp', 'adaptive-sharp-cpp']
    algos = [a for a in algo_order if a in df['algorithm'].unique()]

    maps = sorted(df['map_name'].unique())

    def fmt(value, precision=3):
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return "NaN"
        return f"{value:.{precision}f}"

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 100 + "\n")
        f.write("ALGORITHM COMPARISON REPORT\n")
        f.write("=" * 100 + "\n\n")

        f.write(f"Total runs analyzed: {len(df)}\n")
        f.write(f"Algorithms: {algos}\n")
        f.write(f"Maps: {maps}\n\n")

        f.write("=" * 80 + "\n")
        f.write("IMPORTANT: Per-Configuration Analysis\n")
        f.write("=" * 80 + "\n")
        f.write("Overall averages can be misleading due to Simpson's Paradox.\n")
        f.write("Algorithms may succeed in different configurations (e.g., only low task frequency).\n")
        f.write("Each configuration must be analyzed independently.\n\n")

        # Experiment completion rate (including status) - PER CONFIGURATION
        if 'status' in df.columns:
            f.write("## Experiment Completion by Configuration\n\n")
            for map_name in maps:
                f.write(f"### Map: {map_name}\n\n")
                map_df = df[df['map_name'] == map_name]

                # Group by configuration
                for (agents, prob), config_df in map_df.groupby(['num_agents', 'task_spawn_prob']):
                    f.write(f"**Agents={agents}, TaskProb={prob}**\n")
                    for algo in algos:
                        algo_df = config_df[config_df['algorithm'] == algo]
                        if algo_df.empty:
                            f.write(f"  {algo}: No data\n")
                            continue
                        total = len(algo_df)
                        status_counts = algo_df['status'].value_counts()
                        success_count = status_counts.get('SUCCESS', 0)
                        success_rate = (success_count / total * 100) if total > 0 else 0
                        f.write(f"  {algo}: SUCCESS {success_count}/{total} ({fmt(success_rate, 1)}%)")

                        # Show other statuses if present
                        other_statuses = []
                        for status in ['INCOMPLETE', 'TIMEOUT']:
                            count = status_counts.get(status, 0)
                            if count > 0:
                                other_statuses.append(f"{status}={count}")
                        if other_statuses:
                            f.write(f" [{', '.join(other_statuses)}]")
                        f.write("\n")
                    f.write("\n")

        f.write("\n## Success Rate by Configuration\n\n")
        f.write("Success rate is the percentage of runs that completed all tasks within the timeout.\n\n")

        for map_name in maps:
            f.write(f"### {map_name}\n\n")
            map_data = stats_df[stats_df['map_name'] == map_name]

            pivot = map_data.pivot_table(
                values='success_rate',
                index=['num_agents', 'task_spawn_prob'],
                columns='algorithm'
            )
            pivot = pivot.reindex(columns=algos)

            f.write("| Agents | TaskProb | " + " | ".join(algos) + " |\n")
            f.write("|--------|----------|" + "----------|" * len(algos) + "\n")

            for idx in pivot.index:
                row_vals = pivot.loc[idx]
                row_str = f"| {idx[0]} | {idx[1]} |"
                for algo in algos:
                    val = row_vals[algo]
                    if pd.notna(val):
                        row_str += f" {val*100:.1f}% |"
                    else:
                        row_str += " N/A |"
                f.write(row_str + "\n")
            f.write("\n")

        f.write("\n## Average Computation Time (Including Timeouts)\n\n")
        f.write("Average computation time includes all runs (successful and failed/timeout).\n")
        f.write("This reflects the real-world cost of using each algorithm.\n\n")

        for map_name in maps:
            f.write(f"### {map_name}\n\n")
            map_data = stats_df[stats_df['map_name'] == map_name]

            pivot = map_data.pivot_table(
                values='avg_computation_time',
                index=['num_agents', 'task_spawn_prob'],
                columns='algorithm'
            )
            pivot = pivot.reindex(columns=algos)

            f.write("| Agents | TaskProb | " + " | ".join(algos) + " | Best |\n")
            f.write("|--------|----------|" + "----------|" * len(algos) + "------|\n")

            for idx in pivot.index:
                row_vals = pivot.loc[idx]
                row_str = f"| {idx[0]} | {idx[1]} |"
                for algo in algos:
                    val = row_vals[algo]
                    row_str += f" {fmt(val, 2)}s |"

                # Find best (lowest time)
                if not row_vals.isna().all():
                    best_algo = row_vals.idxmin()
                    row_str += f" **{best_algo}** |"
                else:
                    row_str += " - |"
                f.write(row_str + "\n")
            f.write("\n")

        f.write("\n## Per-Configuration Metric Comparison (SUCCESS runs only)\n\n")

        # For each important metric, show best algorithm per configuration
        key_metrics = ['metrics_makespan', 'metrics_service_time', 'metrics_response_time']
        for metric in key_metrics:
            if metric not in metric_columns:
                continue
            mean_col = f"{metric}_mean"
            if mean_col not in stats_df.columns:
                continue

            display_name = metric.replace('metrics_', '').replace('_', ' ').title()
            f.write(f"### {display_name}\n\n")

            for map_name in maps:
                f.write(f"**{map_name}**\n\n")
                map_data = stats_df[stats_df['map_name'] == map_name]

                pivot = map_data.pivot_table(
                    values=mean_col,
                    index=['num_agents', 'task_spawn_prob'],
                    columns='algorithm'
                )
                pivot = pivot.reindex(columns=algos)

                f.write("| Agents | TaskProb | " + " | ".join(algos) + " | Best |\n")
                f.write("|--------|----------|" + "----------|" * len(algos) + "------|\n")

                for idx in pivot.index:
                    row_vals = pivot.loc[idx]
                    row_str = f"| {idx[0]} | {idx[1]} |"
                    for algo in algos:
                        val = row_vals[algo]
                        row_str += f" {fmt(val)} |"

                    # Find best
                    if not row_vals.isna().all():
                        best_algo = row_vals.idxmin() if 'makespan' in metric or 'time' in metric else row_vals.idxmax()
                        row_str += f" **{best_algo}** |"
                    else:
                        row_str += " - |"
                    f.write(row_str + "\n")
                f.write("\n")

        # SHARP-normalized paired improvements (A♯ vs SHARP)
        if 'random_seed' in df.columns and 'status' in df.columns:
            f.write("\n## A♯ vs SHARP: Relative Improvement (Paired by Seed)\n\n")
            f.write("For each configuration and seed, we compute ratio = metric(A♯)/metric(SHARP) and improvement = (1 - ratio) * 100.\n")
            f.write("We summarize improvement (%) over configurations within each map (SUCCESS-only; full-seed configs only).\n\n")

            def summarize_improvement(metric_name: str) -> None:
                if metric_name not in df.columns:
                    return
                config_cols = ['map_name', 'num_agents', 'task_spawn_prob']
                key_cols = config_cols + ['random_seed']

                sharp_df = df[(df['algorithm'] == 'sharp') & (df['status'] == 'SUCCESS')][key_cols + [metric_name]].copy()
                asharp_df = df[(df['algorithm'] == 'adaptive-sharp') & (df['status'] == 'SUCCESS')][key_cols + [metric_name]].copy()
                if sharp_df.empty or asharp_df.empty:
                    return

                merged = asharp_df.merge(sharp_df, on=key_cols, suffixes=('_asharp', '_sharp'))
                expected = sharp_df.groupby(config_cols)['random_seed'].nunique().rename('expected').reset_index()
                actual = merged.groupby(config_cols)['random_seed'].nunique().rename('actual').reset_index()
                merged = merged.merge(expected, on=config_cols, how='left').merge(actual, on=config_cols, how='left')
                merged = merged[merged['actual'] == merged['expected']].copy()
                if merged.empty:
                    return

                merged['ratio'] = merged[f'{metric_name}_asharp'] / merged[f'{metric_name}_sharp']
                config_ratio = merged.groupby(config_cols)['ratio'].mean().reset_index()
                config_ratio['improvement_pct'] = (1.0 - config_ratio['ratio']) * 100.0

                f.write(f"### {metric_name.replace('metrics_', '').replace('_', ' ').title()}\n\n")
                for map_name in maps:
                    map_cfg = config_ratio[config_ratio['map_name'] == map_name].copy()
                    if map_cfg.empty:
                        continue
                    better = int((map_cfg['improvement_pct'] > 0).sum())
                    worse = int((map_cfg['improvement_pct'] < 0).sum())
                    total = int(len(map_cfg))
                    f.write(
                        f"- {map_name}: median={map_cfg['improvement_pct'].median():.2f}%, "
                        f"mean={map_cfg['improvement_pct'].mean():.2f}%, "
                        f"min={map_cfg['improvement_pct'].min():.2f}%, "
                        f"max={map_cfg['improvement_pct'].max():.2f}% "
                        f"(better {better}/{total}, worse {worse}/{total})\n"
                    )
                f.write("\n")

            summarize_improvement('metrics_makespan')
            summarize_improvement('metrics_service_time')

        f.write("\n## WARNING: Overall Averages (USE WITH CAUTION)\n")
        f.write("These averages may be misleading if algorithms succeed in different configurations.\n\n")

        # Keep overall average but with strong warning
        header = "| Metric | " + " | ".join(algos) + " |\n"
        f.write(header)
        f.write("|" + "---|" * (len(algos) + 1) + "\n")

        for metric in metric_columns:
            mean_col = f"{metric}_mean"
            if mean_col not in stats_df.columns:
                continue
            row = [metric.replace('metrics_', '').replace('_', ' ').title()]
            for algo in algos:
                subset = stats_df[stats_df['algorithm'] == algo]
                value = subset[mean_col].mean() if not subset.empty else np.nan
                row.append(fmt(value))
            f.write("| " + " | ".join(row) + " |\n")

        f.write("\nDetailed per-configuration statistics are available in `algo_comparison_statistics.csv`.\n")
        f.write("Plots for each metric are stored in the `plots/` directory inside the experiment folder.\n")

    print(f"\nReport saved to: {report_path}")


def normalize_to_best_baseline(df, metric_col, baseline_algos=None, anchor_field=None, anchor_value=None):
    """Normalize metric values.

    When anchor_field is None: normalize per configuration (map, agents, prob) to the best baseline in that config.
    When anchor_field is provided: for each map, pick anchor_value if provided, else the smallest anchor_field value
    that has a successful baseline, use the best baseline at that anchor as the normalization constant for the entire slice.
    If no baseline succeeds in that slice, normalize to SHARP (sharp-only) if available; otherwise mark NaN.
    """
    if baseline_algos is None:
        baseline_algos = ['tp', 'pibt', 'pibttp-ta']

    def normalize_slice(group):
        # Helper to apply normalization constant to a pre-filtered slice (e.g., one map)
        def anchor_and_apply(anchor_source, anchor_algo_label):
            if anchor_value is not None:
                anchor_val = anchor_value
                anchor_rows = anchor_source[np.isclose(anchor_source[anchor_field], anchor_val)]
                if anchor_rows.empty:
                    return None, None, None
            else:
                anchor_val = anchor_source[anchor_field].min()
                anchor_rows = anchor_source[np.isclose(anchor_source[anchor_field], anchor_val)]
            anchor_means = anchor_rows.groupby('algorithm')[metric_col].mean()
            best_algo = anchor_means.idxmin()
            best_val = anchor_means[best_algo]
            if best_val == 0 or pd.isna(best_val):
                return None, None, None
            group[f'{metric_col}_normalized'] = group[metric_col] / best_val
            group['baseline_algorithm'] = anchor_algo_label if anchor_algo_label else best_algo
            group['baseline_value'] = best_val
            group['baseline_anchor'] = anchor_val
            return best_algo, best_val, anchor_val

        baseline_data = group[(group['algorithm'].isin(baseline_algos)) & (group[metric_col].notna())]
        if anchor_field:
            if not baseline_data.empty:
                res = anchor_and_apply(baseline_data, None)
                if res[0] is not None:
                    return group

            # Fallback to SHARP and/or adaptive-sharp when no baseline succeeds in the slice
            sharp_data = group[(group['algorithm'] == 'sharp') & (group[metric_col].notna())]
            adaptive_sharp_data = group[(group['algorithm'] == 'adaptive-sharp') & (group[metric_col].notna())]

            # If both SHARP and adaptive-sharp are available, use adaptive-sharp (it's better)
            if not sharp_data.empty and not adaptive_sharp_data.empty:
                combined_data = pd.concat([sharp_data, adaptive_sharp_data])
                res = anchor_and_apply(combined_data, 'sharp-and-adaptive-sharp')
                if res[0] is not None:
                    return group
            # If only adaptive-sharp is available
            elif not adaptive_sharp_data.empty:
                res = anchor_and_apply(adaptive_sharp_data, 'adaptive-sharp-only')
                if res[0] is not None:
                    return group
            # If only SHARP is available
            elif not sharp_data.empty:
                res = anchor_and_apply(sharp_data, 'sharp-only')
                if res[0] is not None:
                    return group

            group[f'{metric_col}_normalized'] = np.nan
            group['baseline_algorithm'] = 'none'
            group['baseline_value'] = np.nan
            group['baseline_anchor'] = np.nan
            return group

        # Per-configuration normalization (original behavior)
        baseline_data_cfg = group[(group['algorithm'].isin(baseline_algos)) & (group[metric_col].notna())]
        if baseline_data_cfg.empty:
            sharp_data = group[(group['algorithm'] == 'sharp') & (group[metric_col].notna())]
            adaptive_sharp_data = group[(group['algorithm'] == 'adaptive-sharp') & (group[metric_col].notna())]

            # If both SHARP and adaptive-sharp are available, prefer adaptive-sharp
            if not sharp_data.empty and not adaptive_sharp_data.empty:
                sharp_val = sharp_data[metric_col].mean()
                adaptive_val = adaptive_sharp_data[metric_col].mean()
                # Use the better (lower) value, preferring adaptive-sharp if equal
                best_val = min(sharp_val, adaptive_val)
                if best_val == 0:
                    group[f'{metric_col}_normalized'] = np.nan
                    group['baseline_algorithm'] = 'none'
                    group['baseline_value'] = np.nan
                    return group
                group[f'{metric_col}_normalized'] = group[metric_col] / best_val
                group['baseline_algorithm'] = 'sharp-and-adaptive-sharp'
                group['baseline_value'] = best_val
                return group
            # If only adaptive-sharp is available
            elif not adaptive_sharp_data.empty:
                best_val = adaptive_sharp_data[metric_col].mean()
                if best_val == 0:
                    group[f'{metric_col}_normalized'] = np.nan
                    group['baseline_algorithm'] = 'none'
                    group['baseline_value'] = np.nan
                    return group
                group[f'{metric_col}_normalized'] = group[metric_col] / best_val
                group['baseline_algorithm'] = 'adaptive-sharp-only'
                group['baseline_value'] = best_val
                return group
            # If only SHARP is available
            elif not sharp_data.empty:
                best_val = sharp_data[metric_col].mean()
                if best_val == 0:
                    group[f'{metric_col}_normalized'] = np.nan
                    group['baseline_algorithm'] = 'none'
                    group['baseline_value'] = np.nan
                    return group
                group[f'{metric_col}_normalized'] = group[metric_col] / best_val
                group['baseline_algorithm'] = 'sharp-only'
                group['baseline_value'] = best_val
                return group
            # If neither is available
            else:
                group[f'{metric_col}_normalized'] = np.nan
                group['baseline_algorithm'] = 'none'
                group['baseline_value'] = np.nan
                return group

        baseline_means = baseline_data_cfg.groupby('algorithm')[metric_col].mean()
        best_algo = baseline_means.idxmin()
        best_val = baseline_means[best_algo]
        if best_val == 0:
            group[f'{metric_col}_normalized'] = np.nan
            group['baseline_algorithm'] = 'none'
            group['baseline_value'] = np.nan
            return group

        group[f'{metric_col}_normalized'] = group[metric_col] / best_val
        group['baseline_algorithm'] = best_algo
        group['baseline_value'] = best_val
        return group

    # For anchored mode, normalize per map; otherwise per configuration
    if anchor_field:
        return df.groupby(['map_name'], group_keys=False).apply(normalize_slice)
    return df.groupby(['map_name', 'num_agents', 'task_spawn_prob'], group_keys=False).apply(normalize_slice)

def normalize_to_sharp(df: pd.DataFrame,
                       metric_col: str,
                       baseline_algo: str = "sharp",
                       require_full_success: bool = True) -> pd.DataFrame:
    """Normalize metric values to SHARP (ratio=1) per configuration and (optionally) per seed.

    This helper is intended for fair A♯ vs SHARP comparisons without leaking absolute values.
    If `random_seed` is present, normalization is computed per (map, agents, prob, seed):
      ratio = metric(algo) / metric(SHARP)

    When `require_full_success=True`, algorithms are kept only for configurations where they
    have the same number of SUCCESS runs as SHARP (i.e., no survivorship bias in that config).

    Adds:
      - f"{metric_col}_normalized": ratio to SHARP (SHARP=1)
      - f"{metric_col}_improvement_pct": (1 - ratio) * 100 (positive means better than SHARP)
    """
    if metric_col not in df.columns:
        raise KeyError(f"Metric column not found: {metric_col}")

    required_cols = {"map_name", "num_agents", "task_spawn_prob", "algorithm"}
    missing = required_cols.difference(df.columns)
    if missing:
        raise KeyError(f"Missing required columns for normalization: {sorted(missing)}")

    config_cols = ["map_name", "num_agents", "task_spawn_prob"]
    pairing_cols = list(config_cols)
    if "random_seed" in df.columns:
        pairing_cols.append("random_seed")

    base = df[df["algorithm"] == baseline_algo][pairing_cols + [metric_col]].copy()
    normalized = df.copy()
    normalized_col = f"{metric_col}_normalized"
    improvement_col = f"{metric_col}_improvement_pct"

    if base.empty:
        normalized[normalized_col] = np.nan
        normalized[improvement_col] = np.nan
        normalized["baseline_algorithm"] = baseline_algo
        return normalized

    base = base.rename(columns={metric_col: f"{metric_col}_{baseline_algo}"})
    normalized = normalized.merge(base, on=pairing_cols, how="left", validate="many_to_one")
    baseline_metric = f"{metric_col}_{baseline_algo}"
    normalized[normalized_col] = normalized[metric_col] / normalized[baseline_metric]
    normalized[improvement_col] = (1.0 - normalized[normalized_col]) * 100.0
    normalized["baseline_algorithm"] = baseline_algo

    if require_full_success and "random_seed" in df.columns:
        base_counts = (
            df[df["algorithm"] == baseline_algo]
            .groupby(config_cols)["random_seed"]
            .nunique()
            .rename("baseline_runs")
            .reset_index()
        )
        algo_counts = (
            df.groupby(config_cols + ["algorithm"])["random_seed"]
            .nunique()
            .rename("algo_runs")
            .reset_index()
        )
        normalized = normalized.merge(base_counts, on=config_cols, how="left")
        normalized = normalized.merge(algo_counts, on=config_cols + ["algorithm"], how="left")
        normalized = normalized[normalized["algo_runs"] == normalized["baseline_runs"]].copy()

    return normalized


def normalize_to_sharp_anchor(df: pd.DataFrame,
                              metric_col: str,
                              anchor_num_agents: Optional[int] = None,
                              anchor_task_spawn_prob: Optional[float] = None,
                              baseline_algo: str = "sharp",
                              require_full_success: bool = True) -> pd.DataFrame:
    """Normalize metric values to SHARP at a single anchor configuration per map.

    This is intended for trend plots: SHARP is NOT forced to 1.0 at every x-value; instead,
    values are divided by the SHARP mean at the anchor configuration (per map), so trends
    across agent counts / task rates remain visible.

    Anchor selection:
      - If `anchor_num_agents` is set: anchor rows are filtered by that value.
      - If `anchor_task_spawn_prob` is set: anchor rows are filtered by that value (np.isclose).

    When `require_full_success=True`, algorithms are kept only for configurations where they
    have the same number of SUCCESS runs as SHARP (prevents survivorship bias per config).
    """
    if metric_col not in df.columns:
        raise KeyError(f"Metric column not found: {metric_col}")

    required_cols = {"map_name", "num_agents", "task_spawn_prob", "algorithm"}
    missing = required_cols.difference(df.columns)
    if missing:
        raise KeyError(f"Missing required columns for normalization: {sorted(missing)}")

    normalized = df.copy()

    anchor = normalized[normalized["algorithm"] == baseline_algo].copy()
    if anchor_num_agents is not None:
        anchor = anchor[anchor["num_agents"] == anchor_num_agents]
    if anchor_task_spawn_prob is not None:
        anchor = anchor[np.isclose(anchor["task_spawn_prob"], anchor_task_spawn_prob)]

    baseline_by_map = (
        anchor.groupby("map_name")[metric_col]
        .mean()
        .rename("baseline_value")
        .reset_index()
    )

    normalized = normalized.merge(baseline_by_map, on="map_name", how="left")
    normalized_col = f"{metric_col}_normalized"
    normalized[normalized_col] = normalized[metric_col] / normalized["baseline_value"]
    normalized["baseline_algorithm"] = f"{baseline_algo}@anchor"

    if require_full_success and "random_seed" in df.columns:
        config_cols = ["map_name", "num_agents", "task_spawn_prob"]
        base_counts = (
            df[df["algorithm"] == baseline_algo]
            .groupby(config_cols)["random_seed"]
            .nunique()
            .rename("baseline_runs")
            .reset_index()
        )
        algo_counts = (
            df.groupby(config_cols + ["algorithm"])["random_seed"]
            .nunique()
            .rename("algo_runs")
            .reset_index()
        )
        normalized = normalized.merge(base_counts, on=config_cols, how="left")
        normalized = normalized.merge(algo_counts, on=config_cols + ["algorithm"], how="left")
        normalized = normalized[normalized["algo_runs"] == normalized["baseline_runs"]].copy()

    return normalized


def create_trend_plots(df, experiment_dir):
    """Generate 2x2 grid trend plots using Grouped Bar Charts.
    
    1. Service Time / Makespan vs Task Generation Rate (Fixed Agents=30)
    2. Service Time / Makespan vs Number of Agents (Fixed Rate=3.0)
    
    Structure:
    - Top-Left: Well-Formed
    - Top-Right: Narrow-Biconnected
    - Bottom-Left: Narrow-Biconnected-Deadend
    - Bottom-Right: Tree
    """
    plots_dir = Path(experiment_dir).parent / "plots"
    plots_dir.mkdir(exist_ok=True)
    
    sns.set_theme(style="whitegrid")
    
    # Common Configuration
    metrics = {
        'metrics_service_time': 'Service Time',
        'metrics_makespan': 'Makespan'
    }
    
    # Map order for 2x2 grid
    map_grid = [
        ['well-formed', 'narrow-bicon'],
        ['narrow-bicon-de', 'tree']
    ]
    
    map_display_names = {
        'narrow-bicon': 'narrow-bi',
        'narrow-bicon-de': 'narrow-bi-dead'
    }
    
    algo_colors = {
        'tp': '#1f77b4',       # Blue
        'pibt': '#ff7f0e',     # Orange
        'pibttp': '#2ca02c',   # Green
        'pibttp-ta': '#d62728', # Red
        'sharp': '#9467bd',     # Purple
        'adaptive-sharp': '#17becf',  # Cyan
        'sharp-cpp': '#7f7f7f',  # Gray
        'adaptive-sharp-cpp': '#bcbd22',  # Olive
    }
    baseline_algos = ['tp', 'pibt', 'pibttp-ta']  # kept for backward compatibility (unused in SHARP-normalized plots)

    # Function to convert algorithm names for display
    def format_algo_name(algo):
        """Convert algorithm name to display format (uppercase, adaptive-sharp -> A♯)"""
        if algo == 'adaptive-sharp':
            return 'A♯'
        elif algo == 'adaptive-sharp-cpp':
            return 'A♯-CPP'
        else:
            return algo.upper()

    # Optimized Font sizes for Single Column (figsize 12x12)
    TITLE_SIZE = 30
    LABEL_SIZE = 26
    TICK_SIZE = 22
    LEGEND_SIZE = 24
    LINE_WIDTH = 4
    MARKER_SIZE = 12

    # --- Plot Type 1: vs Task Generation Rate (Fixed Agents=30) ---
    fixed_agents = 30
    anchor_prob = 3.0
    df_prob = df[df['num_agents'] == fixed_agents].copy()
    
    if not df_prob.empty:
        for metric_col, metric_name in metrics.items():
            if metric_col not in df_prob.columns:
                continue

            df_prob_norm = normalize_to_sharp_anchor(
                df_prob,
                metric_col,
                anchor_num_agents=fixed_agents,
                anchor_task_spawn_prob=anchor_prob,
                baseline_algo='sharp',
                require_full_success=True,
            )
            normalized_col = f"{metric_col}_normalized"
                
            # Square-ish aspect ratio (12x12) for single column
            fig, axes = plt.subplots(2, 2, figsize=(16, 10))
            
            # Collect handles/labels for single legend
            for r in range(2):
                for c in range(2):
                    ax = axes[r, c]
                    map_name = map_grid[r][c]
                    map_data = df_prob_norm[df_prob_norm['map_name'] == map_name].copy()
                    
                    if map_data.empty:
                        ax.text(0.5, 0.5, f'No data for {map_name}', ha='center', va='center', fontsize=LABEL_SIZE)
                        continue

                    map_data_plot = map_data[map_data[normalized_col].notna()].copy()
                    if map_data_plot.empty:
                        ax.text(0.5, 0.5, 'No baseline\n(success)', ha='center', va='center',
                                fontsize=LABEL_SIZE, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
                        continue
                    
                    # Use seaborn barplot for easy grouping
                    # We need to ensure order of algorithms
                    algo_order = [a for a in algo_colors.keys() if a in map_data_plot['algorithm'].unique()]
                    
                    sns.barplot(
                        data=map_data_plot,
                        x='task_spawn_prob',
                        y=normalized_col,
                        hue='algorithm',
                        hue_order=algo_order,
                        palette=algo_colors,
                        ax=ax,
                        errorbar='sd' if SHOW_ERROR_BARS else None,
                        capsize=0.1
                    )
                    
                    # Remove individual legends
                    if ax.get_legend():
                        ax.get_legend().remove()

                    ax.set_title(map_display_names.get(map_name, map_name), fontsize=TITLE_SIZE, fontweight='bold', pad=20)
                    ax.set_xlabel('Task Generation Rate', fontsize=LABEL_SIZE, labelpad=15)
                    ax.set_ylabel(f"{metric_name}", fontsize=LABEL_SIZE, labelpad=4)
                    ax.tick_params(axis='both', which='major', labelsize=TICK_SIZE, width=3, length=10)
                    ax.grid(True, axis='y', linestyle='--', alpha=0.7, linewidth=2)

            # Create a single legend from the last plot's handles (assuming all algos present somewhere)
            # Or manually construct it to ensure all algos are shown
            legend_algos = df_prob_norm.loc[df_prob_norm[normalized_col].notna(), 'algorithm'].unique()
            legend_elements = [plt.Rectangle((0,0),1,1, color=algo_colors[algo], label=format_algo_name(algo))
                               for algo in algo_colors.keys() if algo in legend_algos]
            
            # Single legend at the bottom, tighter layout
            if legend_elements:
                fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 0.08),
                          ncol=len(legend_elements), fontsize=LEGEND_SIZE, frameon=True, borderpad=0.5)
            
            # Adjust layout to leave space at bottom for legend.
            # NOTE: `bbox_inches="tight"` makes the final PNG size sensitive to layout.
            # We keep the historical pixel size (4698x3009) by slightly tightening the
            # right margin for the Service Time vs. rate plot.
            rect_right = 0.9878 if metric_col == "metrics_service_time" else 1.0
            plt.tight_layout(rect=[0, 0.08, rect_right, 1])
            output_path = plots_dir / f"trend_{metric_name.lower().replace(' ', '_')}_grid.png"
            fig.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close(fig)
            print(f"Generated trend plot (vs Rate): {output_path}")

    # --- Plot Type 2: vs Number of Agents (Fixed Rate=3.0) ---
    fixed_prob = 3.0
    anchor_agents = 5
    df_agents = df[np.isclose(df['task_spawn_prob'], fixed_prob)].copy()
    
    if not df_agents.empty:
        for metric_col, metric_name in metrics.items():
            if metric_col not in df_agents.columns:
                continue

            df_agents_norm = normalize_to_sharp_anchor(
                df_agents,
                metric_col,
                anchor_num_agents=anchor_agents,
                anchor_task_spawn_prob=fixed_prob,
                baseline_algo='sharp',
                require_full_success=True,
            )
            normalized_col = f"{metric_col}_normalized"
                
            # Square-ish aspect ratio (12x12) for single column
            fig, axes = plt.subplots(2, 2, figsize=(16, 10))
            
            for r in range(2):
                for c in range(2):
                    ax = axes[r, c]
                    map_name = map_grid[r][c]
                    map_data = df_agents_norm[df_agents_norm['map_name'] == map_name].copy()
                    
                    if map_data.empty:
                        ax.text(0.5, 0.5, f'No data for {map_name}', ha='center', va='center', fontsize=LABEL_SIZE)
                        continue

                    map_data_plot = map_data[map_data[normalized_col].notna()].copy()
                    if map_data_plot.empty:
                        ax.text(0.5, 0.5, 'No baseline\n(success)', ha='center', va='center',
                                fontsize=LABEL_SIZE, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
                        continue
                    
                    algo_order = [a for a in algo_colors.keys() if a in map_data_plot['algorithm'].unique()]
                    
                    sns.barplot(
                        data=map_data_plot,
                        x='num_agents',
                        y=normalized_col,
                        hue='algorithm',
                        hue_order=algo_order,
                        palette=algo_colors,
                        ax=ax,
                        errorbar='sd' if SHOW_ERROR_BARS else None,
                        capsize=0.1
                    )
                    
                    if ax.get_legend():
                        ax.get_legend().remove()

                    ax.set_title(map_display_names.get(map_name, map_name), fontsize=TITLE_SIZE, fontweight='bold', pad=20)
                    ax.set_xlabel('Number of Agents', fontsize=LABEL_SIZE, labelpad=15)
                    ax.set_ylabel(f"{metric_name}", fontsize=LABEL_SIZE, labelpad=4)
                    ax.tick_params(axis='both', which='major', labelsize=TICK_SIZE, width=3, length=10)
                    ax.grid(True, axis='y', linestyle='--', alpha=0.7, linewidth=2)

            legend_algos = df_agents_norm.loc[df_agents_norm[normalized_col].notna(), 'algorithm'].unique()
            legend_elements = [plt.Rectangle((0,0),1,1, color=algo_colors[algo], label=format_algo_name(algo))
                               for algo in algo_colors.keys() if algo in legend_algos]
            
            # Single legend at the bottom, tighter layout
            if legend_elements:
                fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 0.08),
                          ncol=len(legend_elements), fontsize=LEGEND_SIZE, frameon=True, borderpad=0.5)
            
            # Adjust layout to leave space at bottom for legend, but minimize gap
            plt.tight_layout(rect=[0, 0.08, 1, 1])
            output_path = plots_dir / f"trend_{metric_name.lower().replace(' ', '_')}_agents_grid.png"
            fig.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close(fig)
            print(f"Generated trend plot (vs Agents): {output_path}")

def main():
    parser = argparse.ArgumentParser(description='Analyze algorithm comparison experiment results')
    parser.add_argument('experiment_dir', nargs='?', default=None, help='Path to experiment directory')
    parser.add_argument('--csv', type=str, help='Path to all_results.csv file (alternative to experiment_dir)')
    parser.add_argument('--txt', type=str, help='Path to summary.txt file with pre-aggregated data (fastest option)')
    parser.add_argument('--output-dir', type=str, help='Output directory for plots and reports (used with --csv or --txt)')
    parser.add_argument('--no-plots', action='store_true', help='Skip generating plots')
    parser.add_argument('--max-runs', type=int, default=None,
                       help='Maximum number of runs to analyze per configuration (analyzes first N runs)')
    args = parser.parse_args()

    # Determine input source
    if args.txt:
        # Summary mode: load pre-aggregated data
        summary_path = Path(args.txt)
        if not summary_path.exists():
            print(f"Error: Summary file {args.txt} does not exist")
            sys.exit(1)

        print(f"Loading pre-aggregated summary from: {args.txt}")
        df_full, df_success_only, metric_columns, stats_df, success_rate_df = load_summary_txt(summary_path)

        # Determine output directory
        if args.output_dir:
            experiment_dir = args.output_dir
        else:
            experiment_dir = str(summary_path.parent)

        Path(experiment_dir).mkdir(parents=True, exist_ok=True)

        skip_map_visualization = True
        use_precomputed_stats = True

    elif args.csv:
        csv_path = Path(args.csv)
        if not csv_path.exists():
            print(f"Error: CSV file {args.csv} does not exist")
            sys.exit(1)

        print(f"Loading results from CSV: {args.csv}")
        df_raw = pd.read_csv(csv_path)

        # Determine output directory
        if args.output_dir:
            experiment_dir = args.output_dir
        else:
            # Use CSV file's parent directory as output directory
            experiment_dir = str(csv_path.parent)

        # Create output directory if it doesn't exist
        Path(experiment_dir).mkdir(parents=True, exist_ok=True)

        skip_map_visualization = True
        use_precomputed_stats = False
    else:
        # Traditional mode: read from experiment directory
        if not args.experiment_dir:
            print("Error: Either experiment_dir, --csv, or --txt must be specified")
            parser.print_help()
            sys.exit(1)

        experiment_dir = args.experiment_dir

        if not os.path.exists(experiment_dir):
            print(f"Error: Directory {experiment_dir} does not exist")
            sys.exit(1)

        print(f"Loading results from: {experiment_dir}")
        df_raw = load_json_results(experiment_dir)
        skip_map_visualization = False
        use_precomputed_stats = False
    # Skip data loading and preparation when using pre-computed stats
    if not use_precomputed_stats:
        if isinstance(df_raw, pd.DataFrame):
            df = df_raw
        else:
            df = pd.DataFrame(df_raw)

        if df.empty:
            print("No result files found in the experiment directory")
            sys.exit(1)

        print(f"Loaded {len(df)} result rows")

        # Filter to maximum number of runs if specified
        if args.max_runs is not None:
            print(f"\nLimiting analysis to first {args.max_runs} runs per configuration...")

            # If run_index column exists, use it for filtering
            if 'run_index' in df.columns:
                df = df[df['run_index'] <= args.max_runs].copy()
            # Otherwise, group and take first N runs per configuration
            else:
                filtered_dfs = []
                for _, group in df.groupby(['map_name', 'num_agents', 'task_spawn_prob', 'algorithm']):
                    filtered_dfs.append(group.head(args.max_runs))
                if filtered_dfs:
                    df = pd.concat(filtered_dfs, ignore_index=True)
                else:
                    df = pd.DataFrame()
            print(f"Analyzing {len(df)} result rows after filtering")

        df_full, df_success_only, metric_columns = prepare_dataframe(df)

    # DISABLED: Map structure visualization
    # Skip map visualization when using --csv option
    # if not skip_map_visualization:
    #     map_names_for_plot = df_full['map_name'].dropna().unique() if not df_full.empty else df['map_name'].dropna().unique()
    #     visualize_map_structures(map_names_for_plot)
    # else:
    #     print("\n=== Skipping map structure visualization (--csv/--txt mode) ===")

    if df_full.empty or not metric_columns:
        print("No numeric metrics available for analysis")
        sys.exit(1)

    # Compute statistics if not using pre-computed data
    if not use_precomputed_stats:
        print("\nData distribution (SUCCESS only for fair comparison):")
        config_counts = df_success_only.groupby(['map_name', 'num_agents', 'task_spawn_prob', 'algorithm']).size()
        for config, count in config_counts.items():
            print(f"  Map={config[0]}, Agents={config[1]}, SpawnProb={config[2]}, Algo={config[3]}: {count} runs")

        # Compute success rate and average performance (including failures) for each configuration
        print("\n=== Computing success rate and overall performance (including failures) ===")
        def compute_success_rate(group):
            total = len(group)
            if 'metrics_success' in group.columns:
                successes = group['metrics_success'].fillna(False).astype(bool).sum()
            else:
                successes = (group['status'] == 'SUCCESS').sum()
            return successes / total if total > 0 else 0.0

        success_rate_df = df_full.groupby(['map_name', 'num_agents', 'task_spawn_prob', 'algorithm'], group_keys=False).apply(
            compute_success_rate
        ).reset_index()
        success_rate_df.columns = ['map_name', 'num_agents', 'task_spawn_prob', 'algorithm', 'success_rate']

        # Compute average computation time using only successful runs for fair comparison
        if 'metrics_computation_time_seconds' in df_success_only.columns and not df_success_only.empty:
            avg_comp_time_df = (
                df_success_only
                .groupby(['map_name', 'num_agents', 'task_spawn_prob', 'algorithm'])['metrics_computation_time_seconds']
                .mean()
                .reset_index()
            )
            avg_comp_time_df.columns = ['map_name', 'num_agents', 'task_spawn_prob', 'algorithm', 'avg_computation_time']
        else:
            avg_comp_time_df = success_rate_df[['map_name', 'num_agents', 'task_spawn_prob', 'algorithm']].copy()
            avg_comp_time_df['avg_computation_time'] = np.nan

        # Merge with success rate
        overall_perf_df = success_rate_df.merge(avg_comp_time_df, on=['map_name', 'num_agents', 'task_spawn_prob', 'algorithm'])

        print("\nSuccess Rate and Average Computation Time (including timeouts):")
        for _, row in overall_perf_df.iterrows():
            print(f"  Map={row['map_name']}, Agents={row['num_agents']}, Prob={row['task_spawn_prob']}, "
                  f"Algo={row['algorithm']}: SuccessRate={row['success_rate']:.2%}, AvgCompTime={row['avg_computation_time']:.2f}s")

        print("\n=== Computing statistics (using SUCCESS-only data for comparative metrics) ===")
        stats_df = compute_statistics(df_success_only, metric_columns)

        # Add success rate to stats_df
        stats_df = stats_df.merge(overall_perf_df, on=['map_name', 'num_agents', 'task_spawn_prob', 'algorithm'], how='left')
    else:
        # Use pre-computed statistics from summary file
        print("\n=== Using pre-computed statistics from summary file ===")

    print_metric_tables(stats_df, metric_columns)

    print("\n=== Performing statistical significance tests ===")
    test_results = perform_statistical_tests(df_success_only, stats_df, metric_columns)
    save_statistical_tests_report(test_results, experiment_dir)

    if not args.no_plots:
        print("\n=== Generating plots (using SUCCESS-only data) ===")
        create_metric_visualizations(df_success_only, metric_columns, experiment_dir, df_full=df_full)
        create_trend_plots(df_success_only, experiment_dir)

    print("\n=== Generating report (includes all run statuses) ===")
    save_summary_report(stats_df, df_full, metric_columns, experiment_dir)

    stats_path = os.path.join(experiment_dir, 'algo_comparison_statistics.csv')
    stats_df.to_csv(stats_path, index=False)
    print(f"\nAggregated statistics (SUCCESS only) saved to: {stats_path}")

    raw_path = os.path.join(experiment_dir, 'algo_comparison_runs_success_only.csv')
    df_success_only.to_csv(raw_path, index=False)
    print(f"SUCCESS-only run data saved to: {raw_path}")

    raw_full_path = os.path.join(experiment_dir, 'algo_comparison_runs_all.csv')
    df_full.to_csv(raw_full_path, index=False)
    print(f"All valid run data saved to: {raw_full_path}")

if __name__ == "__main__":
    main()
