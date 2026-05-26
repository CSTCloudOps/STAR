#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate a K8s microservice RCA motivation case.

The case mimics a Google Online Boutique style call chain:

    frontend -> checkout -> currency

A network-delay fault is injected into ``currency``. The resulting synthetic
latency series are designed to show temporally ordered fault propagation, which
is useful for a paper motivation section.
"""

from __future__ import annotations

import argparse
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


RANDOM_SEED = 2026
N_POINTS = 1000
INJECTION_START = 120
INJECTION_END = 220

CORE_SERVICES = ["currency", "checkout", "frontend"]
BACKGROUND_SERVICES = [
    "productcatalog",
    "cart",
    "payment",
    "shipping",
    "email",
    "recommendation",
    "ad",
    "redis-cart",
]
SERVICES = CORE_SERVICES + BACKGROUND_SERVICES

SERVICE_COLORS = {
    "currency": "#E598C7",
    "checkout": "#1F77B4",
    "frontend": "#1F77B4",
}
BACKGROUND_COLOR = "#000000"

BASE_LATENCIES_MS = {
    "frontend": 43.0,
    "checkout": 32.0,
    "currency": 34.0,
    "productcatalog": 38.0,
    "cart": 42.0,
    "payment": 51.0,
    "shipping": 48.0,
    "email": 31.0,
    "recommendation": 45.0,
    "ad": 28.0,
    "redis-cart": 19.0,
}


def sigmoid(x: np.ndarray, sharpness: float = 3.0) -> np.ndarray:
    """A smooth step used to avoid perfectly rectangular anomalies."""
    return 1.0 / (1.0 + np.exp(-x / sharpness))


def smooth_fault_window(
    t: np.ndarray,
    start: int,
    end: int,
    rise_sharpness: float,
    fall_sharpness: float,
) -> np.ndarray:
    """Return a smooth pulse that rises near start and decays after end."""
    rise = sigmoid(t - start, rise_sharpness)
    fall = sigmoid(t - end, fall_sharpness)
    return np.clip(rise - fall, 0.0, 1.0)


def make_baseline_latency(
    service: str,
    t: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate service-specific normal latency with noise and mild seasonality."""
    base = BASE_LATENCIES_MS[service]
    service_idx = SERVICES.index(service)
    phase = 0.53 * service_idx

    if service in CORE_SERVICES:
        shared_amplitude = 1.25
        primary_amplitude = 2.0
        secondary_amplitude = 0.95
        local_amplitude = 1.0
        drift_scale = 0.0015
        noise_scale = 0.75 + base * 0.008
    else:
        shared_amplitude = 0.45
        primary_amplitude = 0.85
        secondary_amplitude = 0.45
        local_amplitude = 0.45
        drift_scale = 0.0004
        noise_scale = 0.45 + base * 0.004

    shared_traffic = shared_amplitude * (
        0.65 * np.sin(2 * np.pi * t / 280.0 + 0.2)
        + 0.35 * np.sin(2 * np.pi * t / 117.0 + 1.1)
    )
    primary_period = 150.0 + 23.0 * ((service_idx * 5) % 7)
    secondary_period = 43.0 + 9.0 * ((service_idx * 3) % 8)
    primary_cycle = primary_amplitude * np.sin(2 * np.pi * t / primary_period + phase)
    secondary_cycle = secondary_amplitude * np.sin(
        2 * np.pi * t / secondary_period + 1.7 * phase
    )
    local_center = 300 + (service_idx * 83) % 520
    local_width = 45 + (service_idx * 11) % 55
    local_wave = local_amplitude * np.exp(-0.5 * ((t - local_center) / local_width) ** 2)
    slow_drift = drift_scale * t
    noise = rng.normal(0.0, noise_scale, size=len(t))
    noise = np.clip(noise, -2.1 * noise_scale, 2.1 * noise_scale)

    return (
        base
        + shared_traffic
        + primary_cycle
        + secondary_cycle
        + local_wave
        + slow_drift
        + noise
    )


def generate_latency_data(seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Create long-form latency metrics for all services."""
    rng = np.random.default_rng(seed)
    t = np.arange(N_POINTS)
    rows: list[pd.DataFrame] = []

    currency_fault = smooth_fault_window(
        t,
        start=INJECTION_START,
        end=INJECTION_END,
        rise_sharpness=3.5,
        fall_sharpness=8.0,
    )
    checkout_fault = smooth_fault_window(
        t,
        start=INJECTION_START + 32,
        end=INJECTION_END + 25,
        rise_sharpness=3.0,
        fall_sharpness=10.0,
    )
    frontend_fault = smooth_fault_window(
        t,
        start=INJECTION_START + 50,
        end=INJECTION_END + 40,
        rise_sharpness=3.5,
        fall_sharpness=14.0,
    )

    for service in SERVICES:
        latency = make_baseline_latency(service, t, rng)

        if service == "currency":
            latency += 66.0 * currency_fault
            latency += rng.normal(0.0, 1.8, size=len(t)) * currency_fault
        elif service == "checkout":
            latency += 52.0 * checkout_fault
            latency += rng.normal(0.0, 2.1, size=len(t)) * checkout_fault
        elif service == "frontend":
            # Frontend faces users and aggregates downstream symptoms, so it can
            # show the largest wave and the noisiest tail.
            latency += 96.0 * frontend_fault
            latency += rng.normal(0.0, 4.2, size=len(t)) * frontend_fault
        else:
            small_jitter = rng.normal(0.0, 5.28, size=len(t))
            tiny_coupling = rng.uniform(0.0, 0.8) * currency_fault
            latency += np.clip(small_jitter, -0.6, 0.6) + tiny_coupling
            pre_fault_threshold = (
                latency[:INJECTION_START].mean()
                + 3.0 * latency[:INJECTION_START].std()
            )
            latency = np.minimum(latency, pre_fault_threshold - 0.2)

        latency = np.clip(latency, 1.0, None)
        timestamp = pd.Timestamp("2026-05-01 00:00:00") + pd.to_timedelta(t, unit="min")
        is_root = service == "currency"
        injection_type = np.where(
            is_root & (t >= INJECTION_START) & (t <= INJECTION_END),
            "network_delay",
            "none",
        )

        rows.append(
            pd.DataFrame(
                {
                    "timestamp": t,
                    "datetime": timestamp,
                    "service": service,
                    "latency_ms": np.round(latency, 3),
                    "is_injection_root": is_root,
                    "injection_type": injection_type,
                }
            )
        )

    return pd.concat(rows, ignore_index=True)


def compute_abnormal_table(data: pd.DataFrame) -> pd.DataFrame:
    """Compute first abnormal time by a pre-injection mean + 3 std threshold."""
    records = []

    for service in SERVICES:
        service_data = data[data["service"] == service].sort_values("timestamp")
        pre_fault = service_data[service_data["timestamp"] < INJECTION_START]
        threshold = pre_fault["latency_ms"].mean() + 3.0 * pre_fault["latency_ms"].std()
        post_start = service_data[service_data["timestamp"] >= INJECTION_START]
        abnormal = post_start[post_start["latency_ms"] > threshold]

        first_abnormal_time = (
            int(abnormal["timestamp"].iloc[0]) if not abnormal.empty else np.nan
        )

        records.append(
            {
                "service": service,
                "first_abnormal_time": first_abnormal_time,
                "threshold_ms": round(float(threshold), 3),
                "peak_latency": round(float(service_data["latency_ms"].max()), 3),
                "is_injection_root": service == "currency",
            }
        )

    table = pd.DataFrame(records)
    table["first_abnormal_time"] = table["first_abnormal_time"].astype("Int64")
    rank_source = table["first_abnormal_time"].astype("float64").fillna(np.inf)
    table["root_cause_rank_by_time"] = (
        rank_source.rank(method="min", ascending=True).replace(np.inf, np.nan)
    )
    table.loc[table["first_abnormal_time"].isna(), "root_cause_rank_by_time"] = np.nan
    table["root_cause_rank_by_time"] = table["root_cause_rank_by_time"].astype("Int64")

    return (
        table.sort_values(
            ["first_abnormal_time", "peak_latency"],
            ascending=[True, False],
            na_position="last",
        )
        .reset_index(drop=True)
    )


def plot_latency_case(data: pd.DataFrame, output_dir: Path) -> tuple[Path, Path]:
    """Plot paper-style latency propagation figure."""
    fig, ax = plt.subplots(figsize=(10.5, 4.8))

    core_styles = {
        "currency": {"color": SERVICE_COLORS["currency"], "linewidth": 3.0, "zorder": 6},
        "checkout": {"color": SERVICE_COLORS["checkout"], "linewidth": 2.8, "zorder": 5},
        "frontend": {"color": SERVICE_COLORS["frontend"], "linewidth": 3.2, "zorder": 7},
    }

    ax.axvspan(
        INJECTION_START,
        INJECTION_END,
        color="#F2B880",
        alpha=0.23,
        lw=0,
        label="Fault injection interval",
        zorder=0,
    )

    for idx, service in enumerate(BACKGROUND_SERVICES):
        service_data = data[data["service"] == service]
        ax.plot(
            service_data["timestamp"],
            service_data["latency_ms"],
            color=BACKGROUND_COLOR,
            linewidth=0.85,
            linestyle="-",
            alpha=0.34,
            label="background services" if idx == 0 else None,
            zorder=1,
        )

    for service in ["currency", "checkout", "frontend"]:
        service_data = data[data["service"] == service]
        ax.plot(
            service_data["timestamp"],
            service_data["latency_ms"],
            label=service,
            **core_styles[service],
        )

    ax.axvline(INJECTION_START, color="#8C4A19", linewidth=0.9, alpha=0.8)
    ax.axvline(INJECTION_END, color="#8C4A19", linewidth=0.9, alpha=0.8)
    ax.text(
        (INJECTION_START + INJECTION_END) / 2,
        ax.get_ylim()[1] * 0.96,
        "network delay injected into currency",
        ha="center",
        va="top",
        fontsize=10,
        color="#5C351C",
    )

    ax.set_xlim(0, N_POINTS - 1)
    # ax.set_xlabel("Time index")
    # ax.set_ylabel("Latency (ms)")
    # ax.set_title("RCA motivation case: temporal propagation of network delay")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.55)
    ax.grid(False, axis="x")
    ax.legend(loc="upper right", frameon=True, fontsize=9, ncol=1)
    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    fig.tight_layout()
    pdf_path = output_dir / "rca_motivation_latency_case.pdf"
    svg_path = output_dir / "rca_motivation_latency_case.svg"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)

    return pdf_path, svg_path


def plot_individual_service_pdfs(data: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Save one PDF latency plot for each service."""
    service_dir = output_dir / "service_pdfs"
    service_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []
    y_min = max(0.0, float(data["latency_ms"].min()) - 5.0)
    y_max = float(data["latency_ms"].max()) + 8.0

    for service in SERVICES:
        service_data = data[data["service"] == service]
        color = SERVICE_COLORS.get(service, BACKGROUND_COLOR)
        linewidth = 1 if service in CORE_SERVICES else 1
        alpha = 0.95 if service in CORE_SERVICES else 0.82

        fig, ax = plt.subplots(figsize=(7.2, 3.2))
        ax.axvspan(
            INJECTION_START,
            INJECTION_END,
            color="#F2B880",
            alpha=0.13,
            lw=0,
            label="Fault injection interval",
            zorder=0,
        )
        ax.plot(
            service_data["timestamp"],
            service_data["latency_ms"],
            color=color,
            linewidth=linewidth,
            alpha=alpha,
            label=service,
            zorder=3,
        )
        ax.axvline(INJECTION_START, color="#8C4A19", linewidth=0.8, alpha=0.75)
        ax.axvline(INJECTION_END, color="#8C4A19", linewidth=0.8, alpha=0.75)

        ax.set_xlim(0, N_POINTS - 1)
        ax.set_ylim(y_min, y_max)
        ax.set_xticks([])
        ax.set_yticks([])
        # ax.set_xlabel("Time index")
        # ax.set_ylabel("Latency (ms)")
        # ax.set_title(f"{service} latency")
        ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.55)
        ax.grid(False, axis="x")
        ax.legend(loc="upper right", frameon=True, fontsize=8)

        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)

        fig.tight_layout()
        safe_service = service.replace("/", "_").replace(" ", "_")
        pdf_path = service_dir / f"rca_motivation_latency_{safe_service}.pdf"
        fig.savefig(pdf_path, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(pdf_path)

    return saved_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and visualize a K8s RCA motivation case."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for CSV, summary table, PDF, and SVG outputs.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help="Random seed for reproducible synthetic metrics.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    data = generate_latency_data(seed=args.seed)
    table = compute_abnormal_table(data)

    data_path = output_dir / "rca_motivation_latency_timeseries.csv"
    table_path = output_dir / "rca_motivation_first_abnormal_table.csv"
    pdf_path, svg_path = plot_latency_case(data, output_dir)
    service_pdf_paths = plot_individual_service_pdfs(data, output_dir)

    data[
        [
            "timestamp",
            "service",
            "latency_ms",
            "is_injection_root",
            "injection_type",
        ]
    ].to_csv(data_path, index=False)
    table[
        [
            "service",
            "first_abnormal_time",
            "peak_latency",
            "root_cause_rank_by_time",
        ]
    ].to_csv(table_path, index=False)

    print("Saved outputs:")
    print(f"  Time series CSV: {data_path}")
    print(f"  RCA table CSV:   {table_path}")
    print(f"  Figure PDF:      {pdf_path}")
    print(f"  Figure SVG:      {svg_path}")
    print(f"  Service PDFs:    {output_dir / 'service_pdfs'} ({len(service_pdf_paths)} files)")
    print()
    print("First abnormal time table:")
    print(
        table[
            [
                "service",
                "first_abnormal_time",
                "peak_latency",
                "root_cause_rank_by_time",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
