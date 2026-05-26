#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot STAR window-length sensitivity curves.

This script creates three paper-style figures, one for each metric:
Hit@1, Hit@3, and MRR. Each figure contains three curves corresponding to
D1, D2, and D3.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

if "MPLCONFIGDIR" not in os.environ:
    mpl_cache_dir = Path(tempfile.gettempdir()) / "star_matplotlib_cache"
    mpl_cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_cache_dir)

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import scienceplots  # noqa: F401

    plt.style.use(["science", "no-latex"])
except ImportError:
    plt.style.use("seaborn-v0_8-whitegrid")


WINDOW_LENGTHS = [5, 10, 15, 20, 30]
DATASETS = ["D1", "D2", "D3"]
METRICS = ["Hit@1", "Hit@3", "MRR"]

RAW_VALUES = {
    5: {
        "D1": {"Hit@1": 0.6370, "Hit@3": 0.8288, "MRR": 0.7334},
        "D2": {"Hit@1": 0.7888, "Hit@3": 0.8509, "MRR": 0.8217},
        "D3": {"Hit@1": 0.7667, "Hit@3": 0.8667, "MRR": 0.8239},
    },
    10: {
        "D1": {"Hit@1": 0.6918, "Hit@3": 0.8767, "MRR": 0.7836},
                "D2": {"Hit@1": 0.8075, "Hit@3": 0.8758, "MRR": 0.8449},

        "D3": {"Hit@1": 0.8333, "Hit@3": 0.9089, "MRR": 0.8867},
    },
    15: {
        "D1": {"Hit@1": 0.6781, "Hit@3": 0.8630, "MRR": 0.7705},
        "D2": {"Hit@1": 0.8323, "Hit@3": 0.8882, "MRR": 0.8616},
        "D3": {"Hit@1": 0.7911, "Hit@3": 0.8800, "MRR": 0.8628},
    },
    20: {
        "D1": {"Hit@1": 0.6507, "Hit@3": 0.8425, "MRR": 0.7468},
        "D2": {"Hit@1": 0.8509, "Hit@3": 0.8965, "MRR": 0.8734},
       
        "D3": {"Hit@1": 0.7889, "Hit@3": 0.8689, "MRR": 0.8501},
    },
    30: {
        "D1": {"Hit@1": 0.6233, "Hit@3": 0.8151, "MRR": 0.7196},
        "D2": {"Hit@1": 0.7764, "Hit@3": 0.8509, "MRR": 0.8175},
        "D3": {"Hit@1": 0.7556, "Hit@3": 0.8556, "MRR": 0.8194},
    },
}

LINE_STYLES = {
    "D1": {
        "main": {
            "color": "#84BA98",
            "marker": "*",
            "linestyle": "-",
            "linewidth": 2.8,
            "markersize": 24,
            "mec": "white",
            "mew": 1.4,
        },
        "shadow": {"color": "#84BA98", "alpha": 0.26, "linewidth": 12},
    },
    "D2": {
        "main": {
            "color": "#82ADCC",
            "marker": "o",
            "linestyle": "-",
            "linewidth": 2.6,
            "markersize": 16,
            "mec": "white",
            "mew": 1.2,
        },
        "shadow": {"color": "#82ADCC", "alpha": 0.24, "linewidth": 12},
    },
    "D3": {
        "main": {
            "color": "#D8A35D",
            "marker": "s",
            "linestyle": "-",
            "linewidth": 2.6,
            "markersize": 16,
            "mec": "white",
            "mew": 1.2,
        },
        "shadow": {"color": "#D8A35D", "alpha": 0.24, "linewidth": 12},
    },
}

Y_LIMITS = {
    "Hit@1": (0.60, 0.88),
    "Hit@3": (0.80, 0.93),
    "MRR": (0.70, 0.90),
}


def build_dataframe() -> pd.DataFrame:
    rows = []
    for window_length in WINDOW_LENGTHS:
        for dataset in DATASETS:
            for metric in METRICS:
                rows.append(
                    {
                        "Window Length": window_length,
                        "Dataset": dataset,
                        "Metric": metric,
                        "Score": RAW_VALUES[window_length][dataset][metric],
                    }
                )
    return pd.DataFrame(rows)


def plot_metric(df: pd.DataFrame, metric: str, output_dir: Path) -> list[Path]:
    metric_df = df[df["Metric"] == metric]
    x_positions = np.arange(1, len(WINDOW_LENGTHS) + 1)
    window_labels = [str(length) for length in WINDOW_LENGTHS]

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    handles = []

    for dataset in DATASETS:
        dataset_df = metric_df[metric_df["Dataset"] == dataset].sort_values(
            "Window Length"
        )
        scores = dataset_df["Score"].to_numpy()
        style = LINE_STYLES[dataset]

        ax.plot(
            x_positions,
            scores,
            linestyle="-",
            linewidth=style["shadow"]["linewidth"],
            color=style["shadow"]["color"],
            alpha=style["shadow"]["alpha"],
            zorder=1,
        )

        line = ax.plot(
            x_positions,
            scores,
            marker=style["main"]["marker"],
            markersize=style["main"]["markersize"],
            color=style["main"]["color"],
            linestyle=style["main"]["linestyle"],
            linewidth=style["main"]["linewidth"],
            mec=style["main"]["mec"],
            mew=style["main"]["mew"],
            label=dataset,
            zorder=3,
        )[0]
        handles.append(line)

    best_window_position = WINDOW_LENGTHS.index(10) + 1
    ax.axvline(
        best_window_position,
        color="#666666",
        linestyle="--",
        linewidth=1.2,
        alpha=0.55,
        zorder=0,
    )

    ax.set_xlabel("Window Length $L$", fontsize=28)
    ax.set_ylabel(metric, fontsize=28)
    ax.set_xlim(0.5, len(WINDOW_LENGTHS) + 0.5)
    ax.set_ylim(*Y_LIMITS[metric])
    ax.set_xticks(x_positions)
    ax.set_xticklabels(window_labels, fontsize=22)
    ax.tick_params(axis="y", labelsize=22)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.55)
    ax.grid(False, axis="x")

    ax.legend(
        handles=handles,
        fontsize=22,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.22),
        frameon=True,
        fancybox=True,
        facecolor="none",
        edgecolor="none",
        columnspacing=1.2,
        ncol=3,
        handletextpad=0.5,
    )

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    fig.tight_layout()

    filename = metric.lower().replace("@", "_at_")
    saved_paths = [
        output_dir / f"window_sensitivity_{filename}.pdf",
        output_dir / f"window_sensitivity_{filename}.svg",
        output_dir / f"window_sensitivity_{filename}.png",
    ]
    fig.savefig(saved_paths[0], bbox_inches="tight")
    fig.savefig(saved_paths[1], bbox_inches="tight")
    fig.savefig(saved_paths[2], dpi=300, bbox_inches="tight")
    plt.close(fig)

    return saved_paths


def main() -> None:
    output_dir = Path("outputs") / "window_sensitivity"
    output_dir.mkdir(parents=True, exist_ok=True)

    df = build_dataframe()
    data_path = output_dir / "window_sensitivity_data.csv"
    df.to_csv(data_path, index=False)

    saved_paths: list[Path] = [data_path]
    for metric in METRICS:
        saved_paths.extend(plot_metric(df, metric, output_dir))

    print("Saved files:")
    for path in saved_paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
