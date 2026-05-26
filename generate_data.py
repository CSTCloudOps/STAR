#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 STAR 论文风格的工业多模态 RCA 合成数据集。

数据是压缩后的时间窗级遥测，不试图复刻原始海量记录；原始规模会保存在
metadata.json 中，便于论文表格引用。所有随机过程都由固定 seed 控制。
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


RANDOM_SEED = 2026

METRIC_NAMES = [
    "latency",
    "error_rate",
    "throughput",
    "cpu",
    "memory",
    "disk_io",
    "network_rx",
    "network_tx",
]

DATASET_CONFIGS = {
    "D1": {
        "num_instances": 46,
        "num_failures": 146,
        "time_span_days": 5,
        "num_types": 5,
        "record_counts": {
            "trace": 44_858_388,
            "metric": 20_917_746,
            "logs": "available",
        },
        "scenario": (
            "cloud-deployed e-commerce simulation with realistic business "
            "traffic patterns and replayed failure scenarios"
        ),
        "architecture": "46 nodes, including 40 microservices and 6 VMs",
        "failure_types": [
            "Container Hardware",
            "Network",
            "CPU",
            "Memory",
            "Disk",
        ],
    },
    "D2": {
        "num_instances": 41,
        "num_failures": 161,
        "time_span_days": 11,
        "num_types": 7,
        "record_counts": {
            "trace": 74_060_870,
            "metric": 11_368_258,
            "logs": "available",
        },
        "scenario": (
            "production-grade microservice system deployed on cloud "
            "infrastructure of a top-tier commercial bank"
        ),
        "architecture": "41 production service and infrastructure instances",
        "failure_types": [
            "CPU Anomaly",
            "Memory Exhaustion",
            "Service Interruption",
            "Storage Capacity",
            "I/O Contention",
            "Network Delay",
            "Service Timeout",
        ],
    },
    "D3": {
        "num_instances": 10,
        "num_failures": 90,
        "time_span_days": 20,
        "num_types": 9,
        "record_counts": {
            "trace": 91_237_629,
            "metric": 30_337_763,
            "logs": "available",
        },
        "scenario": "GoogleOnlineBoutique deployed on Kubernetes",
        "architecture": "10 Kubernetes service instances",
        "monitoring_stack": ["Prometheus", "Elastic", "DeepFlow", "Jaeger"],
        "fault_injection": "ChaosMesh",
        "failure_types": [
            "CPU stress",
            "memory stress",
            "network delay",
            "network loss",
            "pod kill",
            "container restart",
            "disk pressure",
            "I/O stress",
            "service unavailable",
        ],
    },
}


def make_instances(dataset_name: str, num_instances: int) -> list[str]:
    """构造实例 ID，尽量贴合每个数据集的场景。"""
    if dataset_name == "D1":
        return [f"service_{i:02d}" for i in range(40)] + [
            f"vm_{i:02d}" for i in range(6)
        ]
    if dataset_name == "D2":
        services = [f"bank_svc_{i:02d}" for i in range(32)]
        infra = [f"db_{i:02d}" for i in range(4)]
        mq = [f"mq_{i:02d}" for i in range(2)]
        cache = [f"cache_{i:02d}" for i in range(3)]
        return services + infra + mq + cache
    if dataset_name == "D3":
        return [
            "frontend",
            "checkout",
            "cart",
            "productcatalog",
            "currency",
            "payment",
            "shipping",
            "email",
            "recommendation",
            "redis-cart",
        ]
    return [f"instance_{i:02d}" for i in range(num_instances)]


def make_topology(
    dataset_name: str, instances: list[str], rng: np.random.Generator
) -> pd.DataFrame:
    """生成 caller -> callee 的调用拓扑，并按 callee 归一化边权。"""
    edges: set[tuple[str, str]] = set()

    if dataset_name == "D3":
        fixed_edges = [
            ("frontend", "checkout"),
            ("frontend", "cart"),
            ("frontend", "recommendation"),
            ("frontend", "productcatalog"),
            ("checkout", "payment"),
            ("checkout", "shipping"),
            ("checkout", "email"),
            ("checkout", "currency"),
            ("cart", "redis-cart"),
            ("recommendation", "productcatalog"),
            ("recommendation", "cart"),
            ("shipping", "currency"),
            ("payment", "currency"),
            ("frontend", "currency"),
            ("checkout", "cart"),
        ]
        edges.update(fixed_edges)
    else:
        services = [x for x in instances if "svc" in x or "service" in x]
        infra = [x for x in instances if x not in services]

        # 让每个服务尽量至少有 2 个上游调用者，便于模拟空间传播。
        for callee in services:
            candidates = [x for x in services if x != callee]
            caller_count = int(rng.integers(2, 5))
            for caller in rng.choice(candidates, size=caller_count, replace=False):
                edges.add((str(caller), callee))

        # 业务服务调用底层 VM/DB/MQ/Cache，使基础设施节点也可作为根因。
        for service in services:
            for callee in rng.choice(infra, size=min(2, len(infra)), replace=False):
                edges.add((service, str(callee)))

        # 少量横向依赖制造真实系统中的复杂性。
        for _ in range(max(10, len(services) // 2)):
            caller, callee = rng.choice(instances, size=2, replace=False)
            edges.add((str(caller), str(callee)))

    rows = []
    raw_weights = defaultdict(list)
    for caller, callee in sorted(edges):
        raw_weights[callee].append((caller, float(rng.uniform(0.4, 1.0))))

    for callee, items in raw_weights.items():
        total = sum(weight for _, weight in items)
        for caller, weight in items:
            rows.append(
                {
                    "caller": caller,
                    "callee": callee,
                    "weight": round(weight / max(total, 1e-9), 4),
                }
            )

    return pd.DataFrame(rows).sort_values(["caller", "callee"]).reset_index(drop=True)


def choose_window_count(num_failures: int, days: int, scale_factor: float) -> int:
    """选择压缩后的时间窗数量。

    scale_factor=0.001 作为推荐实验规模：每 5 分钟一个时间窗，同时保证
    每个 incident 周围有足够上下文。
    """
    density = float(np.clip(scale_factor / 0.001, 0.4, 3.0))
    five_min_windows = int(days * 24 * 12 * density)
    incident_minimum = num_failures * 12
    return max(five_min_windows, incident_minimum)


def make_timestamps(days: int, n_windows: int) -> np.ndarray:
    start = pd.Timestamp("2024-01-01 00:00:00")
    step_seconds = max(60, int(days * 24 * 3600 / n_windows))
    times = start + pd.to_timedelta(np.arange(n_windows) * step_seconds, unit="s")
    return pd.Series(times).dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy()


def make_base_metrics(
    instances: list[str], timestamps: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """生成带日周期的基础指标矩阵，shape=(instance, time, metric)。"""
    n_instances = len(instances)
    n_windows = len(timestamps)
    n_metrics = len(METRIC_NAMES)
    metrics = np.zeros((n_instances, n_windows, n_metrics), dtype=np.float32)

    # 业务流量具有日周期和轻微随机扰动。
    phase = np.linspace(0, 2 * np.pi * max(1, n_windows // 288), n_windows)
    daily = 1.0 + 0.25 * np.sin(phase - 0.8) + 0.08 * np.sin(2 * phase)
    daily = np.clip(daily, 0.65, 1.35)

    instance_scale = rng.uniform(0.75, 1.35, size=n_instances)
    for i in range(n_instances):
        noise = rng.normal(0, 1.0, size=(n_windows, n_metrics))
        scale = instance_scale[i]
        metrics[i, :, 0] = 45 * scale * daily + 3.5 * noise[:, 0]  # latency
        metrics[i, :, 1] = 0.008 + 0.003 * rng.random(n_windows)  # error_rate
        metrics[i, :, 2] = 120 * scale * daily + 8.0 * noise[:, 2]  # throughput
        metrics[i, :, 3] = 0.28 + 0.18 * daily + 0.03 * noise[:, 3]  # cpu
        metrics[i, :, 4] = 0.38 + 0.12 * daily + 0.025 * noise[:, 4]  # memory
        metrics[i, :, 5] = 25 * scale * daily + 4.0 * noise[:, 5]  # disk_io
        metrics[i, :, 6] = 35 * scale * daily + 4.5 * noise[:, 6]  # network_rx
        metrics[i, :, 7] = 32 * scale * daily + 4.2 * noise[:, 7]  # network_tx

    return clip_metrics(metrics)


def clip_metrics(metrics: np.ndarray) -> np.ndarray:
    metrics[:, :, 0] = np.clip(metrics[:, :, 0], 1, None)
    metrics[:, :, 1] = np.clip(metrics[:, :, 1], 0, 0.95)
    metrics[:, :, 2] = np.clip(metrics[:, :, 2], 1, None)
    metrics[:, :, 3] = np.clip(metrics[:, :, 3], 0, 1)
    metrics[:, :, 4] = np.clip(metrics[:, :, 4], 0, 1)
    metrics[:, :, 5:] = np.clip(metrics[:, :, 5:], 0, None)
    return metrics


def failure_profile(failure_type: str) -> str:
    name = failure_type.lower()
    if "cpu" in name or "container" in name or "pod" in name:
        return "cpu"
    if "memory" in name:
        return "memory"
    if "disk" in name or "storage" in name or "i/o" in name or "io" in name:
        return "disk"
    if "network" in name or "timeout" in name or "delay" in name or "loss" in name:
        return "network"
    return "service"


def apply_metric_effect(
    metrics: np.ndarray,
    node_idx: int,
    times: np.ndarray,
    severity: float,
    failure_type: str,
) -> None:
    """将某类故障注入到节点指标中，severity 越大异常越明显。"""
    if len(times) == 0:
        return

    profile = np.linspace(1.0, 0.75, len(times), dtype=np.float32)
    sev = severity * profile
    kind = failure_profile(failure_type)

    # 通用症状：延迟/错误率上升，吞吐下降。
    metrics[node_idx, times, 0] *= 1.0 + 0.22 * sev
    metrics[node_idx, times, 1] += 0.012 * sev
    metrics[node_idx, times, 2] *= np.clip(1.0 - 0.055 * sev, 0.25, 1.0)

    if kind == "cpu":
        metrics[node_idx, times, 3] += 0.12 * sev
        metrics[node_idx, times, 0] *= 1.0 + 0.08 * sev
    elif kind == "memory":
        metrics[node_idx, times, 4] += 0.13 * sev
        metrics[node_idx, times, 1] += 0.006 * sev
    elif kind == "disk":
        metrics[node_idx, times, 5] *= 1.0 + 0.28 * sev
        metrics[node_idx, times, 0] *= 1.0 + 0.10 * sev
    elif kind == "network":
        metrics[node_idx, times, 6] *= 1.0 + 0.22 * sev
        metrics[node_idx, times, 7] *= 1.0 + 0.20 * sev
        metrics[node_idx, times, 0] *= 1.0 + 0.15 * sev
    else:
        metrics[node_idx, times, 1] += 0.018 * sev
        metrics[node_idx, times, 0] *= 1.0 + 0.12 * sev


def add_log_effect(
    log_counts: np.ndarray,
    node_idx: int,
    times: np.ndarray,
    template_idx: int,
    severity: float,
    rng: np.random.Generator,
) -> None:
    if len(times) == 0:
        return
    extra = rng.poisson(1.0 + 2.0 * severity, size=len(times)).astype(np.int16)
    log_counts[node_idx, times, template_idx] += extra
    log_counts[node_idx, times, -1] += np.maximum(1, extra // 2)


def build_callers(topology: pd.DataFrame, instance_to_idx: dict[str, int]) -> dict[int, list[int]]:
    callers: dict[int, list[int]] = defaultdict(list)
    for row in topology.itertuples(index=False):
        callers[instance_to_idx[row.callee]].append(instance_to_idx[row.caller])
    return callers


def schedule_incidents(
    n_failures: int, n_windows: int, rng: np.random.Generator
) -> list[tuple[int, int]]:
    spacing = max(8, n_windows // n_failures)
    duration = int(np.clip(spacing - 3, 6, 12))
    base_starts = np.linspace(4, n_windows - duration - 2, n_failures)
    incidents = []
    for base in base_starts:
        jitter = int(rng.integers(-max(1, spacing // 4), max(2, spacing // 4 + 1)))
        start = int(np.clip(round(base) + jitter, 2, n_windows - duration - 2))
        incidents.append((start, start + duration))
    return incidents


def inject_incidents(
    dataset_name: str,
    config: dict,
    instances: list[str],
    timestamps: np.ndarray,
    topology: pd.DataFrame,
    metrics: np.ndarray,
    log_counts: np.ndarray,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, dict]:
    """注入 temporal/spatial/ambiguous 三类 incident。"""
    instance_to_idx = {name: i for i, name in enumerate(instances)}
    callers = build_callers(topology, instance_to_idx)
    root_pool = [i for i in range(len(instances)) if len(callers.get(i, [])) >= 2]
    if not root_pool:
        root_pool = list(range(len(instances)))

    mode_counts = {"temporal": 0, "spatial": 0, "ambiguous": 0}
    incident_rows = []
    windows = schedule_incidents(config["num_failures"], len(timestamps), rng)

    for incident_id, (start, end) in enumerate(windows, start=1):
        mode = str(rng.choice(["temporal", "spatial", "ambiguous"], p=[0.45, 0.35, 0.20]))
        mode_counts[mode] += 1
        root_idx = int(rng.choice(root_pool))
        failure_type = str(rng.choice(config["failure_types"]))
        template_idx = 1 + (config["failure_types"].index(failure_type) % (log_counts.shape[2] - 2))
        incident_times = np.arange(start, end + 1)

        if mode == "temporal":
            root_sev, caller_sev, delay_low, delay_high = 4.3, 1.35, 2, 5
        elif mode == "spatial":
            root_sev, caller_sev, delay_low, delay_high = 1.15, 3.35, 1, 3
        else:
            root_sev, caller_sev, delay_low, delay_high = 2.45, 2.25, 0, 2

        # 根因节点先发生异常；空间型中本地症状较弱，但仍保留可观测信号。
        apply_metric_effect(metrics, root_idx, incident_times, root_sev, failure_type)
        add_log_effect(log_counts, root_idx, incident_times, template_idx, root_sev, rng)

        # 故障从 callee 向 caller 延迟传播。
        for caller_idx in callers.get(root_idx, []):
            delay = int(rng.integers(delay_low, delay_high + 1))
            propagated = incident_times + delay
            propagated = propagated[propagated < len(timestamps)]
            apply_metric_effect(metrics, caller_idx, propagated, caller_sev, failure_type)
            add_log_effect(log_counts, caller_idx, propagated, template_idx, caller_sev, rng)

            # 二跳传播更弱，制造系统级扰动但不掩盖主路径。
            if mode != "temporal":
                for caller2_idx in callers.get(caller_idx, [])[:2]:
                    propagated2 = propagated + int(rng.integers(1, 3))
                    propagated2 = propagated2[propagated2 < len(timestamps)]
                    apply_metric_effect(metrics, caller2_idx, propagated2, 0.8, failure_type)

        # ambiguous incident 中加入近同时异常的干扰节点。
        if mode == "ambiguous":
            distractors = [i for i in range(len(instances)) if i != root_idx]
            for node_idx in rng.choice(distractors, size=2, replace=False):
                offset = int(rng.integers(0, 2))
                times = incident_times + offset
                times = times[times < len(timestamps)]
                apply_metric_effect(metrics, int(node_idx), times, 1.8, failure_type)
                add_log_effect(log_counts, int(node_idx), times, template_idx, 1.4, rng)

        incident_rows.append(
            {
                "incident_id": f"{dataset_name}_INC_{incident_id:04d}",
                "start_time": timestamps[start],
                "end_time": timestamps[end],
                "root_cause_instance": instances[root_idx],
                "failure_type": failure_type,
            }
        )

    return pd.DataFrame(incident_rows), mode_counts


def make_logs(
    n_instances: int, n_windows: int, rng: np.random.Generator, n_templates: int = 12
) -> np.ndarray:
    """模拟 Drain-like 日志模板计数。template_00 是正常业务模板。"""
    log_counts = np.zeros((n_instances, n_windows, n_templates), dtype=np.int16)
    log_counts[:, :, 0] = rng.poisson(2.0, size=(n_instances, n_windows)).astype(np.int16)
    # 少量背景模板频率，避免日志只有正常/异常两类。
    for template_idx in range(1, min(5, n_templates - 1)):
        mask = rng.random((n_instances, n_windows)) < 0.08
        log_counts[:, :, template_idx] = (
            mask * rng.poisson(1.0, size=(n_instances, n_windows))
        ).astype(np.int16)
    return log_counts


def make_traces(
    topology: pd.DataFrame,
    instances: list[str],
    timestamps: np.ndarray,
    metrics: np.ndarray,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """根据 callee 的指标生成 trace 聚合记录。callee 异常时调用延迟上升。"""
    instance_to_idx = {name: i for i, name in enumerate(instances)}
    n_edges = len(topology)
    n_windows = len(timestamps)

    caller_arr = topology["caller"].to_numpy()
    callee_arr = topology["callee"].to_numpy()
    weights = topology["weight"].to_numpy(dtype=np.float32)
    callee_idx = np.array([instance_to_idx[x] for x in callee_arr], dtype=np.int32)

    trace_count = rng.poisson(10 + 80 * weights[:, None], size=(n_edges, n_windows)) + 1
    callee_latency = metrics[callee_idx, :, 0]
    trace_latency = callee_latency * rng.uniform(0.75, 1.15, size=(n_edges, 1))
    trace_latency += rng.normal(0, 2.0, size=(n_edges, n_windows))
    trace_latency = np.clip(trace_latency, 1, None)

    error_rate = metrics[callee_idx, :, 1]
    status = np.where(rng.random((n_edges, n_windows)) < np.clip(error_rate * 1.8, 0, 0.9), "ERROR", "OK")

    timestamps_flat = np.tile(timestamps, n_edges)
    return pd.DataFrame(
        {
            "timestamp": timestamps_flat,
            "caller": np.repeat(caller_arr, n_windows),
            "callee": np.repeat(callee_arr, n_windows),
            "latency": trace_latency.reshape(-1).round(4),
            "status": status.reshape(-1),
            "trace_count": trace_count.reshape(-1).astype(int),
        }
    )


def write_metrics(
    output_dir: Path,
    instances: list[str],
    timestamps: np.ndarray,
    metrics: np.ndarray,
) -> int:
    n_instances, n_windows, n_metrics = metrics.shape
    metric_df = pd.DataFrame(
        {
            "timestamp": np.tile(np.repeat(timestamps, n_metrics), n_instances),
            "instance_id": np.repeat(instances, n_windows * n_metrics),
            "metric_name": np.tile(METRIC_NAMES, n_instances * n_windows),
            "value": metrics.reshape(-1).round(6),
        }
    )
    metric_df.to_csv(output_dir / "metrics.csv", index=False)
    return len(metric_df)


def write_logs(
    output_dir: Path,
    instances: list[str],
    timestamps: np.ndarray,
    log_counts: np.ndarray,
) -> int:
    inst_idx, time_idx, template_idx = np.nonzero(log_counts)
    log_df = pd.DataFrame(
        {
            "timestamp": timestamps[time_idx],
            "instance_id": np.array(instances, dtype=object)[inst_idx],
            "template_id": [f"template_{i:02d}" for i in template_idx],
            "count": log_counts[inst_idx, time_idx, template_idx].astype(int),
        }
    )
    log_df.to_csv(output_dir / "logs.csv", index=False)
    return len(log_df)


def generate_dataset(
    dataset_name: str,
    config: dict,
    output_root: Path,
    scale_factor: float,
    rng: np.random.Generator,
) -> dict:
    output_dir = output_root / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)

    instances = make_instances(dataset_name, config["num_instances"])
    topology = make_topology(dataset_name, instances, rng)
    n_windows = choose_window_count(config["num_failures"], config["time_span_days"], scale_factor)
    timestamps = make_timestamps(config["time_span_days"], n_windows)

    metrics = make_base_metrics(instances, timestamps, rng)
    log_counts = make_logs(len(instances), len(timestamps), rng)
    incidents, mode_counts = inject_incidents(
        dataset_name,
        config,
        instances,
        timestamps,
        topology,
        metrics,
        log_counts,
        rng,
    )
    metrics = clip_metrics(metrics)
    traces = make_traces(topology, instances, timestamps, metrics, rng)

    topology.to_csv(output_dir / "topology.csv", index=False)
    incidents.to_csv(output_dir / "incidents.csv", index=False)
    metric_rows = write_metrics(output_dir, instances, timestamps, metrics)
    log_rows = write_logs(output_dir, instances, timestamps, log_counts)
    traces.to_csv(output_dir / "traces.csv", index=False)

    metadata = {
        "dataset": dataset_name,
        "synthetic": True,
        "seed": RANDOM_SEED,
        "scale_factor": scale_factor,
        "num_instances": config["num_instances"],
        "num_failures": config["num_failures"],
        "time_span_days": config["time_span_days"],
        "num_types": config["num_types"],
        "failure_types": config["failure_types"],
        "scenario": config["scenario"],
        "architecture": config["architecture"],
        "record_counts_original": config["record_counts"],
        "generated_time_windows": len(timestamps),
        "generated_records": {
            "metric": metric_rows,
            "log": log_rows,
            "trace": len(traces),
        },
        "topology_direction": "caller -> callee",
        "incident_mode_counts": mode_counts,
    }
    if "monitoring_stack" in config:
        metadata["monitoring_stack"] = config["monitoring_stack"]
        metadata["fault_injection"] = config["fault_injection"]

    with (output_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 STAR RCA 合成数据集")
    parser.add_argument("--output_dir", default="data", help="输出目录，默认 data")
    parser.add_argument(
        "--scale_factor",
        type=float,
        default=0.001,
        help="时间窗压缩比例，推荐 0.001；数值越大生成越密",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="随机种子")
    args = parser.parse_args()

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    summaries = []
    for dataset_name, config in DATASET_CONFIGS.items():
        metadata = generate_dataset(dataset_name, config, output_root, args.scale_factor, rng)
        summaries.append(
            {
                "dataset": dataset_name,
                "instances": metadata["num_instances"],
                "incidents": metadata["num_failures"],
                "windows": metadata["generated_time_windows"],
                "metric_rows": metadata["generated_records"]["metric"],
                "log_rows": metadata["generated_records"]["log"],
                "trace_rows": metadata["generated_records"]["trace"],
            }
        )

    print("\n数据生成完成：")
    print(pd.DataFrame(summaries).to_string(index=False))
    print(f"\n输出目录：{output_root.resolve()}")


if __name__ == "__main__":
    main()
