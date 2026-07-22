#!/usr/bin/env python3
"""Reproduce the SHARP/A-sharp effect-summary table in the paper.

The script operates on the per-run CSV used by the authors.  For the
prespecified primary SHARP versus adaptive-sharp comparison, it pairs runs by
random seed, applies a two-sided Wilcoxon signed-rank test in each
configuration, and applies Holm correction across all 138 configurations
separately for makespan and service time.

Configurations without a Haven surplus (|A| < |H|) are excluded from the
paper summary.
The configuration-level relative change is computed from the two 100-seed
means as 100 * (SHARP - adaptive-SHARP) / SHARP.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats


PRIMARY_ALGORITHMS = ["sharp", "adaptive-sharp"]
METRICS = {
    "makespan": "metrics_makespan",
    "service time": "metrics_service_time",
}
DISPLAY_MAPS = {
    "well-formed": "well-formed",
    "narrow-bicon": "narrow-bi",
    "narrow-bicon-de": "narrow-bi-dead",
    "tree": "tree",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        default="results/algo_comparison_runs_all.csv",
        help="Released per-run results CSV.",
    )
    parser.add_argument(
        "--map-dir",
        default="map",
        help="Directory containing the paper's ASCII maps.",
    )
    parser.add_argument(
        "--output",
        default="results/paper_effect_summary.csv",
        help="Destination for configuration-level results.",
    )
    return parser.parse_args()


def haven_counts(map_dir: Path) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for path in sorted(map_dir.glob("*.txt")):
        counts[path.stem] = path.read_text(encoding="utf-8").count("S")
    missing = set(DISPLAY_MAPS) - set(counts)
    if missing:
        raise ValueError(f"Missing map files for: {sorted(missing)}")
    return counts


def holm_adjust(p_values: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Return Holm reject decisions and adjusted p-values at alpha=0.05."""
    raw = np.asarray(p_values, dtype=float)
    order = np.argsort(raw)
    sorted_p = raw[order]
    adjusted_sorted = np.maximum.accumulate(
        (len(sorted_p) - np.arange(len(sorted_p))) * sorted_p
    )
    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    return adjusted <= 0.05, adjusted


def signed_rank(a: np.ndarray, b: np.ndarray) -> float:
    if np.allclose(a - b, 0.0):
        return 1.0
    return float(
        stats.wilcoxon(
            a,
            b,
            alternative="two-sided",
            zero_method="wilcox",
            correction=False,
            method="auto",
        ).pvalue
    )


def compare_configuration(
    config: pd.DataFrame, metric: str
) -> Tuple[str, float, float, int]:
    primary = config[config["algorithm"].isin(PRIMARY_ALGORITHMS)]
    for algorithm in PRIMARY_ALGORITHMS:
        runs = primary[primary["algorithm"] == algorithm]
        if len(runs) != 100 or not bool(runs["metrics_success"].all()):
            raise ValueError(f"{algorithm} lacks 100 successful paired runs")

    wide = primary.pivot(
        index="random_seed", columns="algorithm", values=metric
    )
    wide = wide.reindex(columns=PRIMARY_ALGORITHMS).dropna()
    if len(wide) != 100:
        raise ValueError(f"Expected 100 complete paired runs, found {len(wide)}")

    sharp = wide["sharp"].to_numpy(dtype=float)
    adaptive = wide["adaptive-sharp"].to_numpy(dtype=float)
    delta = 100.0 * (float(np.mean(sharp)) - float(np.mean(adaptive))) / float(np.mean(sharp))
    better = "adaptive-sharp" if np.mean(adaptive) < np.mean(sharp) else "sharp"
    return better, delta, signed_rank(sharp, adaptive), len(wide)


def load_results(path: Path) -> pd.DataFrame:
    columns = [
        "map_name",
        "num_agents",
        "task_spawn_prob",
        "algorithm",
        "random_seed",
        "metrics_success",
        *METRICS.values(),
    ]
    frame = pd.read_csv(path, usecols=columns)
    if len(frame) != 72_000:
        raise ValueError(f"Expected 72,000 runs, found {len(frame):,}")
    return frame


def main() -> int:
    args = parse_args()
    results_path = Path(args.csv)
    map_dir = Path(args.map_dir)
    output_path = Path(args.output)
    counts = haven_counts(map_dir)
    frame = load_results(results_path)

    rows: List[dict] = []
    grouped = frame.groupby(
        ["map_name", "num_agents", "task_spawn_prob"], sort=True
    )
    for (map_name, num_agents, task_rate), config in grouped:
        if map_name not in counts:
            raise ValueError(f"No Haven count is available for map {map_name!r}")
        if int(num_agents) >= counts[map_name]:
            continue
        for metric_label, metric_column in METRICS.items():
            better, delta, raw_p, paired_runs = compare_configuration(
                config, metric_column
            )
            rows.append(
                {
                    "map_name": map_name,
                    "paper_map_name": DISPLAY_MAPS[map_name],
                    "num_agents": int(num_agents),
                    "task_spawn_prob": float(task_rate),
                    "metric": metric_label,
                    "paired_runs": paired_runs,
                    "algorithms_with_100pct_success": ";".join(PRIMARY_ALGORITHMS),
                    "delta_percent": delta,
                    "raw_p": raw_p,
                    "better": better,
                }
            )

    detail = pd.DataFrame(rows)
    detail["holm_adjusted_p"] = np.nan
    detail["outcome"] = "not significant"
    for metric_label in METRICS:
        mask = detail["metric"] == metric_label
        reject, adjusted = holm_adjust(detail.loc[mask, "raw_p"].to_numpy())
        detail.loc[mask, "holm_adjusted_p"] = adjusted
        significant_indices = detail.index[mask][reject]
        detail.loc[significant_indices, "outcome"] = detail.loc[
            significant_indices, "better"
        ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    detail.to_csv(output_path, index=False)

    summary = (
        detail.groupby(["map_name", "paper_map_name", "metric"], sort=False)
        .agg(
            configs=("delta_percent", "size"),
            median_delta=("delta_percent", "median"),
            adaptive_wins=("outcome", lambda x: int((x == "adaptive-sharp").sum())),
            sharp_wins=("outcome", lambda x: int((x == "sharp").sum())),
            not_significant=("outcome", lambda x: int((x == "not significant").sum())),
        )
        .reset_index()
    )
    map_order = {name: index for index, name in enumerate(DISPLAY_MAPS)}
    metric_order = {name: index for index, name in enumerate(METRICS)}
    summary = summary.sort_values(
        by=["map_name", "metric"],
        key=lambda series: series.map(map_order if series.name == "map_name" else metric_order),
    )

    print("| Map | Metric | Configs | Median delta | Sig. A-sharp / SHARP / not sig. |")
    print("|---|---:|---:|---:|---:|")
    for row in summary.itertuples(index=False):
        delta_text = (
            "0.0%" if abs(row.median_delta) < 0.05 else f"{row.median_delta:+.1f}%"
        )
        print(
            f"| {row.paper_map_name} | {row.metric} | {row.configs} | "
            f"{delta_text} | {row.adaptive_wins} / "
            f"{row.sharp_wins} / {row.not_significant} |"
        )
    print(f"\nWrote {len(detail)} configuration-metric rows to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
