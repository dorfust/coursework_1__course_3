from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ALGORITHM_ORDER = ["GLR", "TBR", "CGR", "TSR"]


def save_all_figures(
    metrics_by_interruption: pd.DataFrame,
    metrics_by_scale: pd.DataFrame,
    computational_cost: pd.DataFrame,
    figures_dir: str | Path,
    interruption_delay_metric: str = "avg_effective_delay_s",
    scale_delay_metric: str = "avg_delay_s",
    cost_metric: str = "avg_cost_proxy_units",
    save_diagnostic_figures: bool = False,
) -> None:
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    _plot_interruption_delay(metrics_by_interruption, figures_dir, interruption_delay_metric)
    _plot_interruption_drop(metrics_by_interruption, figures_dir)
    _plot_scale_delay(metrics_by_scale, figures_dir, scale_delay_metric)
    _plot_scale_cost(computational_cost, figures_dir, cost_metric)
    if save_diagnostic_figures:
        _plot_scale_delay(
            metrics_by_scale,
            figures_dir,
            "avg_effective_delay_s",
            output_name="diagnostic_effective_delay_vs_scale",
        )
        _plot_scale_cost(
            computational_cost,
            figures_dir,
            "avg_wall_time_s",
            output_name="diagnostic_wall_clock_vs_scale",
        )


def _plot_interruption_delay(df: pd.DataFrame, figures_dir: Path, delay_metric: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    metric = delay_metric if delay_metric in df.columns else "avg_delay_s"
    for algorithm in ALGORITHM_ORDER:
        subset = df[df["algorithm"] == algorithm].sort_values("interruption_probability")
        if subset.empty:
            continue
        ax.plot(
            subset["interruption_probability"] * 100.0,
            subset[metric],
            marker="o",
            label=algorithm,
        )
    ax.set_xlabel("Interruption probability (%)")
    ax.set_ylabel(_delay_label(metric))
    ax.grid(True, alpha=0.3)
    ax.legend()
    _save(fig, figures_dir / "fig3a_delay_vs_interruption")


def _plot_interruption_drop(df: pd.DataFrame, figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for algorithm in ALGORITHM_ORDER:
        subset = df[df["algorithm"] == algorithm].sort_values("interruption_probability")
        if subset.empty:
            continue
        ax.plot(
            subset["interruption_probability"] * 100.0,
            subset["packet_drop_rate"],
            marker="o",
            label=algorithm,
        )
    ax.set_xlabel("Interruption probability (%)")
    ax.set_ylabel("Packet drop rate")
    ax.set_ylim(bottom=0.0)
    ax.grid(True, alpha=0.3)
    ax.legend()
    _save(fig, figures_dir / "fig3b_drop_vs_interruption")


def _plot_scale_delay(
    df: pd.DataFrame,
    figures_dir: Path,
    delay_metric: str,
    output_name: str = "fig4_delay_vs_scale",
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    metric = delay_metric if delay_metric in df.columns else "avg_delay_s"
    _grouped_bars(ax, df, metric)
    ax.set_xlabel("Number of satellites")
    ax.set_ylabel(_delay_label(metric))
    ax.grid(True, alpha=0.3)
    ax.legend()
    _save(fig, figures_dir / output_name)


def _plot_scale_cost(
    df: pd.DataFrame,
    figures_dir: Path,
    cost_metric: str,
    output_name: str = "fig5_computational_cost_vs_scale",
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    metric = cost_metric if cost_metric in df.columns else "avg_wall_time_s"
    _grouped_bars(ax, df, metric)
    ax.set_xlabel("Number of satellites")
    ax.set_ylabel(_cost_label(metric))
    ax.grid(True, alpha=0.3)
    ax.legend()
    _save(fig, figures_dir / output_name)


def _grouped_bars(ax: plt.Axes, df: pd.DataFrame, metric: str) -> None:
    satellites = sorted(df["satellites"].unique())
    x = np.arange(len(satellites), dtype=float)
    width = 0.18
    offsets = np.linspace(
        -width * (len(ALGORITHM_ORDER) - 1) / 2,
        width * (len(ALGORITHM_ORDER) - 1) / 2,
        len(ALGORITHM_ORDER),
    )
    for offset, algorithm in zip(offsets, ALGORITHM_ORDER):
        values = []
        for satellites_count in satellites:
            subset = df[(df["algorithm"] == algorithm) & (df["satellites"] == satellites_count)]
            values.append(float(subset[metric].iloc[0]) if not subset.empty else np.nan)
        ax.bar(x + offset, values, width=width, label=algorithm)
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(value)) for value in satellites])


def _save(fig: plt.Figure, base_path: Path) -> None:
    fig.tight_layout()
    fig.savefig(base_path.with_suffix(".png"), dpi=200)
    fig.savefig(base_path.with_suffix(".pdf"))
    plt.close(fig)


def _delay_label(metric: str) -> str:
    if metric == "avg_effective_delay_s":
        return "Average effective delay incl. drops (s)"
    return "Average successful end-to-end delay (s)"


def _cost_label(metric: str) -> str:
    if metric == "avg_cost_proxy_units":
        return "Average computational cost (proxy units)"
    return "Average routing wall-clock time (s)"
