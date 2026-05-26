import os
import tempfile
from pathlib import Path

if "MPLCONFIGDIR" not in os.environ:
    mpl_cache_dir = Path(tempfile.gettempdir()) / "star_matplotlib_cache"
    mpl_cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_cache_dir)

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

try:
    import scienceplots  # noqa: F401

    plt.style.use(["science", "no-latex"])
except ImportError:
    plt.style.use("seaborn-v0_8-whitegrid")


VARIANTS = [
    "Linear Skill only",
    "STAR w/o Temporal Agent",
    "STAR w/o Spatio Agent",
    "STAR w/o Judge Agent",
    "STAR (full model)",
]

DATASETS = ["D1", "D2", "D3"]

DATA = {
    "Hit@1": {
        "D1": [0.5411, 0.6096, 0.6233, 0.6507,0.6918],
        "D2": [0.6708, 0.7826, 0.7950, 0.8199, 0.8509],
        "D3": [0.6556, 0.7556, 0.7667, 0.8000, 0.8333],
    },
    "Hit@3": {
        "D1": [0.7603, 0.8014, 0.8151, 0.8425, 0.8767],
        "D2": [0.8012, 0.8509, 0.8571, 0.8758, 0.8965],
        "D3": [0.8000, 0.8556, 0.8667, 0.8889, 0.9089],
    },
    "MRR": {
        "D1": [0.6449, 0.7056, 0.7198, 0.7453, 0.7836],
        "D2": [0.7463, 0.8198, 0.8296, 0.8514, 0.8734],
        "D3": [0.7392, 0.8116, 0.8234, 0.8549, 0.8867],
    },
}

COLORS = [
    "#5B8FF9",  # Linear Skill only
    "#61DDAA",  # STAR w/o Temporal Agent
    "#F6BD16",  # STAR w/o Spatio Agent
    "#E8684A",  # STAR w/o Judge Agent
]


def text_rotation(angle):
    """Keep polar labels readable around the full circle."""
    degrees = np.degrees(angle)
    if 90 < degrees < 270:
        return degrees + 180, "right"
    return degrees, "left"


def plot_metric(metric, dataset_values, output_dir):
    fig = plt.figure(figsize=(9, 9))
    ax = plt.subplot(111, polar=True)

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.spines["polar"].set_visible(False)
    ax.set_xticks([])

    inner_radius = 0.72
    max_height = 1.0
    ax.set_ylim(0, inner_radius + max_height + 0.42)

    grid_values = np.arange(0.2, 1.01, 0.2)
    ax.set_yticks(inner_radius + grid_values)
    ax.set_yticklabels([f"{v:.1f}" for v in grid_values], fontsize=8, color="#6B7280")
    ax.yaxis.grid(True, linestyle="--", linewidth=0.55, color="#D1D5DB", alpha=0.9)
    ax.xaxis.grid(False)

    group_width = 2 * np.pi / len(DATASETS)
    group_gap = 0.34
    group_inner_width = group_width - group_gap
    bar_gap = 0.025
    bar_width = (group_inner_width - bar_gap * (len(VARIANTS) - 1)) / len(VARIANTS)

    for group_idx, dataset in enumerate(DATASETS):
        group_center = group_idx * group_width
        group_start = group_center - group_inner_width / 2

        for variant_idx, value in enumerate(dataset_values[dataset]):
            angle = group_start + variant_idx * (bar_width + bar_gap) + bar_width / 2

            ax.bar(
                angle,
                value,
                width=bar_width,
                bottom=inner_radius,
                color=COLORS[variant_idx],
                edgecolor="white",
                linewidth=1.2,
                alpha=0.92,
            )

            rotation, ha = text_rotation(angle)
            ax.text(
                angle,
                inner_radius + value + 0.045,
                f"{value:.3f}",
                ha=ha,
                va="center",
                fontsize=8,
                rotation=rotation,
                rotation_mode="anchor",
                color="#111827",
            )

        ax.text(
            group_center,
            inner_radius - 0.18,
            dataset,
            ha="center",
            va="center",
            fontsize=18,
            fontweight="bold",
            color="#111827",
            zorder=8,
        )

    center_circle = Circle(
        (0, 0),
        inner_radius - 0.08,
        transform=ax.transData._b,
        color="white",
        ec="#FFFFFF",
        lw=2,
        zorder=6,
    )
    ax.add_artist(center_circle)

    ax.text(
        0,
        0,
        metric,
        ha="center",
        va="center",
        fontsize=24,
        fontweight="bold",
        color="#111827",
        zorder=7,
    )

    legend_handles = [
        plt.Line2D([0], [0], color=color, lw=8, solid_capstyle="round")
        for color in COLORS
    ]
    ax.legend(
        legend_handles,
        VARIANTS,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=2,
        frameon=False,
        fontsize=11,
        handlelength=1.8,
        columnspacing=1.8,
    )

    fig.tight_layout()
    filename = metric.lower().replace("@", "_at_").replace(" ", "_")
    png_path = output_dir / f"ablation_{filename}_circular_bar.png"
    pdf_path = output_dir / f"ablation_{filename}_circular_bar.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    return png_path, pdf_path


def main():
    output_dir = Path("figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_files = []
    for metric, dataset_values in DATA.items():
        saved_files.extend(plot_metric(metric, dataset_values, output_dir))

    print("Saved figures:")
    for path in saved_files:
        print(f"  {path}")


if __name__ == "__main__":
    main()
