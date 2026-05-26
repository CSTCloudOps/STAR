#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""STAR: Spatio-Temporal Agent Orchestration for Root Cause Analysis.

该文件实现一个轻量、确定性、可复现实验版本：
- Telemetry construction: 对齐 Metric/Log/Trace 时间窗特征。
- Linear Skill: 用线性自回归预测当前窗口，MSE 作为异常分数。
- Temporal Agent: 根据最早异常时间排序。
- Spatio Agent: 沿 caller -> callee 反向聚合上游异常证据。
- Judge Agent: 规则化证据仲裁，不调用任何外部 LLM API。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


EPS = 1e-9
INF_TIME = 10**9


@dataclass
class TelemetryData:
    dataset_name: str
    dataset_dir: Path
    metadata: dict[str, Any]
    instances: list[str]
    instance_to_idx: dict[str, int]
    timestamps: list[str]
    time_to_idx: dict[str, int]
    metric_names: list[str]
    log_templates: list[str]
    trace_feature_names: list[str]
    features: np.ndarray
    metric_z: np.ndarray
    raw_metric_scores: np.ndarray
    anomaly_scores: np.ndarray
    thresholds: np.ndarray
    raw_thresholds: np.ndarray
    topology: pd.DataFrame
    incidents: pd.DataFrame
    callers_by_callee: dict[int, list[tuple[int, float]]]

    @property
    def feature_dim(self) -> int:
        return int(self.features.shape[2])


def robust_zscore(values: np.ndarray) -> np.ndarray:
    """按实例和特征做稳健标准化，降低少量异常对尺度估计的影响。"""
    median = np.median(values, axis=1, keepdims=True)
    mad = np.median(np.abs(values - median), axis=1, keepdims=True)
    scale = 1.4826 * mad + 1e-6
    return np.clip((values - median) / scale, -8.0, 8.0)


def robust_threshold(scores: np.ndarray, scale: float = 3.0) -> np.ndarray:
    """为每个实例给出异常阈值：median + scale * MAD。"""
    median = np.median(scores, axis=1)
    mad = np.median(np.abs(scores - median[:, None]), axis=1)
    return median + scale * 1.4826 * mad + 1e-6


def normalize_vector(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    lo, hi = np.nanmin(values), np.nanmax(values)
    if hi - lo < EPS:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


class LinearSkill:
    """轻量线性自回归：用前 K 个窗口预测当前窗口。

    对每个特征独立拟合：
        x_t ~= b + sum_i w_i * x_{t-i}
    异常分数是预测窗口和观测窗口之间的均方误差：
        a_{v,t} = mean((X_{v,t} - Xhat_{v,t})^2)
    """

    def __init__(self, k: int = 3, ridge: float = 1e-3) -> None:
        self.k = k
        self.ridge = ridge

    def score(self, features: np.ndarray) -> np.ndarray:
        n_instances, n_windows, n_features = features.shape
        if n_windows <= self.k:
            return np.mean(features**2, axis=2)

        pred = np.zeros_like(features, dtype=np.float32)
        pred[:, : self.k, :] = features[:, : self.k, :]
        eye = np.eye(self.k + 1, dtype=np.float64)
        eye[-1, -1] = 0.0

        for feature_idx in range(n_features):
            lag_columns = [
                features[:, self.k - lag : n_windows - lag, feature_idx].reshape(-1)
                for lag in range(1, self.k + 1)
            ]
            design = np.vstack(lag_columns + [np.ones(n_instances * (n_windows - self.k))]).T
            target = features[:, self.k :, feature_idx].reshape(-1)
            lhs = design.T @ design + self.ridge * eye
            rhs = design.T @ target
            weights = np.linalg.solve(lhs, rhs)
            y_hat = design @ weights
            pred[:, self.k :, feature_idx] = y_hat.reshape(n_instances, n_windows - self.k)

        scores = np.mean((features - pred) ** 2, axis=2)
        # 前 K 个窗口没有完整历史，使用第 K 个窗口的分数填充，避免人为低分。
        scores[:, : self.k] = scores[:, self.k : self.k + 1]
        return scores.astype(np.float32)


def _load_metrics(
    dataset_dir: Path,
) -> tuple[pd.DataFrame, list[str], list[str], dict[str, int], dict[str, int], dict[str, int]]:
    metrics = pd.read_csv(dataset_dir / "metrics.csv")
    timestamps = sorted(metrics["timestamp"].unique().tolist())
    instances = sorted(metrics["instance_id"].unique().tolist())
    metric_names = sorted(metrics["metric_name"].unique().tolist())
    time_to_idx = {value: i for i, value in enumerate(timestamps)}
    instance_to_idx = {value: i for i, value in enumerate(instances)}
    metric_to_idx = {value: i for i, value in enumerate(metric_names)}
    return metrics, timestamps, instances, time_to_idx, instance_to_idx, metric_to_idx


def _build_metric_array(
    metrics: pd.DataFrame,
    n_instances: int,
    n_windows: int,
    n_metrics: int,
    time_to_idx: dict[str, int],
    instance_to_idx: dict[str, int],
    metric_to_idx: dict[str, int],
) -> np.ndarray:
    metric_array = np.zeros((n_instances, n_windows, n_metrics), dtype=np.float32)
    vi = metrics["instance_id"].map(instance_to_idx).to_numpy(dtype=np.int32)
    ti = metrics["timestamp"].map(time_to_idx).to_numpy(dtype=np.int32)
    mi = metrics["metric_name"].map(metric_to_idx).to_numpy(dtype=np.int32)
    metric_array[vi, ti, mi] = metrics["value"].to_numpy(dtype=np.float32)
    return metric_array


def _build_log_array(
    dataset_dir: Path,
    n_instances: int,
    n_windows: int,
    time_to_idx: dict[str, int],
    instance_to_idx: dict[str, int],
) -> tuple[np.ndarray, list[str]]:
    logs = pd.read_csv(dataset_dir / "logs.csv")
    templates = sorted(logs["template_id"].unique().tolist())
    template_to_idx = {value: i for i, value in enumerate(templates)}
    log_array = np.zeros((n_instances, n_windows, len(templates)), dtype=np.float32)
    vi = logs["instance_id"].map(instance_to_idx).to_numpy(dtype=np.int32)
    ti = logs["timestamp"].map(time_to_idx).to_numpy(dtype=np.int32)
    li = logs["template_id"].map(template_to_idx).to_numpy(dtype=np.int32)
    log_array[vi, ti, li] = logs["count"].to_numpy(dtype=np.float32)
    return np.log1p(log_array), templates


def _build_trace_array(
    dataset_dir: Path,
    n_instances: int,
    n_windows: int,
    time_to_idx: dict[str, int],
    instance_to_idx: dict[str, int],
) -> tuple[np.ndarray, list[str]]:
    traces = pd.read_csv(dataset_dir / "traces.csv")
    trace_features = np.zeros((n_instances, n_windows, 4), dtype=np.float32)

    ti = traces["timestamp"].map(time_to_idx).to_numpy(dtype=np.int32)
    caller_idx = traces["caller"].map(instance_to_idx).to_numpy(dtype=np.int32)
    callee_idx = traces["callee"].map(instance_to_idx).to_numpy(dtype=np.int32)
    latency = traces["latency"].to_numpy(dtype=np.float32)
    count = traces["trace_count"].to_numpy(dtype=np.float32)
    is_error = (traces["status"].to_numpy() != "OK").astype(np.float32)

    incoming_latency_sum = np.zeros((n_instances, n_windows), dtype=np.float32)
    incoming_count = np.zeros((n_instances, n_windows), dtype=np.float32)
    incoming_error = np.zeros((n_instances, n_windows), dtype=np.float32)
    outgoing_latency_sum = np.zeros((n_instances, n_windows), dtype=np.float32)
    outgoing_count = np.zeros((n_instances, n_windows), dtype=np.float32)

    np.add.at(incoming_latency_sum, (callee_idx, ti), latency * count)
    np.add.at(incoming_count, (callee_idx, ti), count)
    np.add.at(incoming_error, (callee_idx, ti), is_error * count)
    np.add.at(outgoing_latency_sum, (caller_idx, ti), latency * count)
    np.add.at(outgoing_count, (caller_idx, ti), count)

    trace_features[:, :, 0] = incoming_latency_sum / np.maximum(incoming_count, 1.0)
    trace_features[:, :, 1] = outgoing_latency_sum / np.maximum(outgoing_count, 1.0)
    trace_features[:, :, 2] = incoming_error / np.maximum(incoming_count, 1.0)
    trace_features[:, :, 3] = np.log1p(incoming_count)
    names = ["trace_in_latency", "trace_out_latency", "trace_error_rate", "trace_in_count"]
    return trace_features, names


def _build_callers(
    topology: pd.DataFrame, instance_to_idx: dict[str, int]
) -> dict[int, list[tuple[int, float]]]:
    callers_by_callee: dict[int, list[tuple[int, float]]] = {}
    for row in topology.itertuples(index=False):
        caller = instance_to_idx[row.caller]
        callee = instance_to_idx[row.callee]
        callers_by_callee.setdefault(callee, []).append((caller, float(row.weight)))
    return callers_by_callee


def load_dataset(dataset_dir: str | Path, linear_k: int = 3) -> TelemetryData:
    """读取一个数据集目录，并构造 STAR 所需的对齐特征和异常分数。"""
    dataset_dir = Path(dataset_dir)
    with (dataset_dir / "metadata.json").open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    metrics, timestamps, instances, time_to_idx, instance_to_idx, metric_to_idx = _load_metrics(dataset_dir)
    metric_names = sorted(metric_to_idx, key=metric_to_idx.get)
    metric_array = _build_metric_array(
        metrics,
        len(instances),
        len(timestamps),
        len(metric_names),
        time_to_idx,
        instance_to_idx,
        metric_to_idx,
    )

    logs, log_templates = _build_log_array(dataset_dir, len(instances), len(timestamps), time_to_idx, instance_to_idx)
    traces, trace_feature_names = _build_trace_array(
        dataset_dir, len(instances), len(timestamps), time_to_idx, instance_to_idx
    )

    metric_z = robust_zscore(metric_array)
    log_z = robust_zscore(logs)
    trace_z = robust_zscore(traces)
    features = np.concatenate([metric_z, log_z, trace_z], axis=2).astype(np.float32)

    raw_metric_scores = np.mean(np.abs(metric_z), axis=2).astype(np.float32)
    raw_thresholds = robust_threshold(raw_metric_scores, scale=2.8)
    anomaly_scores = LinearSkill(k=linear_k).score(features)
    thresholds = robust_threshold(anomaly_scores, scale=3.0)

    topology = pd.read_csv(dataset_dir / "topology.csv")
    incidents = pd.read_csv(dataset_dir / "incidents.csv")
    callers_by_callee = _build_callers(topology, instance_to_idx)

    return TelemetryData(
        dataset_name=str(metadata["dataset"]),
        dataset_dir=dataset_dir,
        metadata=metadata,
        instances=instances,
        instance_to_idx=instance_to_idx,
        timestamps=timestamps,
        time_to_idx=time_to_idx,
        metric_names=metric_names,
        log_templates=log_templates,
        trace_feature_names=trace_feature_names,
        features=features,
        metric_z=metric_z,
        raw_metric_scores=raw_metric_scores,
        anomaly_scores=anomaly_scores,
        thresholds=thresholds,
        raw_thresholds=raw_thresholds,
        topology=topology,
        incidents=incidents,
        callers_by_callee=callers_by_callee,
    )


def incident_window(data: TelemetryData, incident: pd.Series | dict[str, Any]) -> tuple[int, int]:
    start = data.time_to_idx[str(incident["start_time"])]
    end = data.time_to_idx[str(incident["end_time"])]
    return start, end


class TemporalAgent:
    """基于最早异常时间的时序证据 Agent。"""

    def __init__(self, top_k: int = 5) -> None:
        self.top_k = top_k

    def run(
        self,
        data: TelemetryData,
        incident: pd.Series | dict[str, Any],
        anomaly_scores: np.ndarray | None = None,
        thresholds: np.ndarray | None = None,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        scores = data.anomaly_scores if anomaly_scores is None else anomaly_scores
        th = data.thresholds if thresholds is None else thresholds
        start, end = incident_window(data, incident)
        top_k = self.top_k if top_k is None else top_k

        window_scores = scores[:, start : end + 1]
        local_score = np.max(window_scores, axis=1)
        abnormal = window_scores > th[:, None]
        tau_idx = np.full(len(data.instances), INF_TIME, dtype=np.int64)
        for i in range(len(data.instances)):
            positions = np.flatnonzero(abnormal[i])
            if len(positions) > 0:
                tau_idx[i] = start + int(positions[0])

        if np.all(tau_idx >= INF_TIME):
            order = np.argsort(-local_score)
        else:
            order = np.lexsort((-local_score, tau_idx))

        margin = self._temporal_margin(order, tau_idx, local_score, start, end)
        cards = []
        for rank, idx in enumerate(order[:top_k], start=1):
            tau = None if tau_idx[idx] >= INF_TIME else data.timestamps[int(tau_idx[idx])]
            cards.append(
                {
                    "candidate": data.instances[int(idx)],
                    "tau": tau,
                    "tau_index": None if tau_idx[idx] >= INF_TIME else int(tau_idx[idx]),
                    "local_score": float(local_score[idx]),
                    "temporal_rank": rank,
                    "temporal_margin": float(margin if rank == 1 else 0.0),
                }
            )

        return {
            "ranking": [data.instances[int(i)] for i in order],
            "cards": cards,
            "local_score": local_score,
            "tau_idx": tau_idx,
            "margin": float(margin),
        }

    @staticmethod
    def _temporal_margin(
        order: np.ndarray,
        tau_idx: np.ndarray,
        local_score: np.ndarray,
        start: int,
        end: int,
    ) -> float:
        if len(order) < 2 or tau_idx[order[0]] >= INF_TIME:
            return 0.0
        first, second = int(order[0]), int(order[1])
        duration = max(1, end - start + 1)
        second_tau = tau_idx[second] if tau_idx[second] < INF_TIME else end + duration + 1
        time_gap = max(0.0, (second_tau - tau_idx[first]) / duration)
        score_gap = max(0.0, (local_score[first] - local_score[second]) / (abs(local_score[first]) + EPS))
        return float(np.clip(0.8 * time_gap + 0.2 * score_gap, 0.0, 1.0))


class SpatioAgent:
    """沿调用方向反向聚合异常证据的空间 Agent。

    拓扑方向是 caller -> callee。若 callee 是根因，异常会传播给 caller，
    因此需要把 caller 的异常分数加回 callee：
        s_v = local_v + alpha * sum_{u calls v} weight_{u,v} * local_u
    """

    def __init__(self, alpha: float = 0.75, top_k: int = 5) -> None:
        self.alpha = alpha
        self.top_k = top_k

    def run(
        self,
        data: TelemetryData,
        incident: pd.Series | dict[str, Any],
        anomaly_scores: np.ndarray | None = None,
        thresholds: np.ndarray | None = None,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        scores = data.anomaly_scores if anomaly_scores is None else anomaly_scores
        th = data.thresholds if thresholds is None else thresholds
        top_k = self.top_k if top_k is None else top_k
        start, end = incident_window(data, incident)

        local_score = np.max(scores[:, start : end + 1], axis=1)
        spatial_score = local_score.copy()
        support_map: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(data.instances))}

        for callee_idx, callers in data.callers_by_callee.items():
            for caller_idx, weight in callers:
                contribution = self.alpha * weight * local_score[caller_idx]
                spatial_score[callee_idx] += contribution
                if local_score[caller_idx] > th[caller_idx]:
                    support_map[callee_idx].append(
                        {
                            "caller": data.instances[caller_idx],
                            "score": float(local_score[caller_idx]),
                            "weight": float(weight),
                            "contribution": float(contribution),
                        }
                    )

        order = np.argsort(-spatial_score)
        margin = self._spatial_margin(spatial_score, order)
        cards = []
        for rank, idx in enumerate(order[:top_k], start=1):
            supports = sorted(
                support_map[int(idx)],
                key=lambda item: item["contribution"],
                reverse=True,
            )[:5]
            cards.append(
                {
                    "candidate": data.instances[int(idx)],
                    "spatial_score": float(spatial_score[idx]),
                    "local_score": float(local_score[idx]),
                    "spatial_rank": rank,
                    "supporting_callers": supports,
                    "spatial_margin": float(margin if rank == 1 else 0.0),
                }
            )

        return {
            "ranking": [data.instances[int(i)] for i in order],
            "cards": cards,
            "local_score": local_score,
            "spatial_score": spatial_score,
            "margin": float(margin),
        }

    @staticmethod
    def _spatial_margin(spatial_score: np.ndarray, order: np.ndarray) -> float:
        if len(order) < 2:
            return 0.0
        first, second = spatial_score[order[0]], spatial_score[order[1]]
        return float(np.clip((first - second) / (abs(first) + EPS), 0.0, 1.0))


class JudgeAgent:
    """确定性规则 Judge，模拟“证据约束仲裁”。"""

    def __init__(
        self,
        temporal_margin_threshold: float = 0.06,
        spatial_margin_threshold: float = 0.0,
    ) -> None:
        self.temporal_margin_threshold = temporal_margin_threshold
        self.spatial_margin_threshold = spatial_margin_threshold

    def judge(
        self,
        data: TelemetryData,
        temporal_cards: list[dict[str, Any]],
        spatial_cards: list[dict[str, Any]],
        fallback_ranking: list[str],
    ) -> dict[str, Any]:
        if not temporal_cards and not spatial_cards:
            return {
                "ranking": fallback_ranking,
                "confidence": 0.2,
                "explanation": "没有可用证据卡，退化为本地异常分数排序。",
                "evidence_size": 0,
            }

        temporal_rank = {card["candidate"]: card["temporal_rank"] for card in temporal_cards}
        spatial_rank = {card["candidate"]: card["spatial_rank"] for card in spatial_cards}
        candidates = list(dict.fromkeys([c["candidate"] for c in temporal_cards + spatial_cards]))

        temporal_top = temporal_cards[0] if temporal_cards else None
        spatial_top = spatial_cards[0] if spatial_cards else None
        preferred: str | None = None
        confidence = 0.55

        if temporal_top and spatial_top and temporal_top["candidate"] == spatial_top["candidate"]:
            preferred = temporal_top["candidate"]
            confidence = 0.92
            explanation = "Temporal 与 Spatio 的 Top-1 一致，Judge 直接提升该候选。"
        elif temporal_top and self._has_strong_temporal_support(temporal_top, spatial_top):
            preferred = temporal_top["candidate"]
            confidence = 0.78
            explanation = "Temporal 证据显示根因异常显著更早，Judge 信任时序路径。"
        elif spatial_top and self._has_strong_spatial_support(spatial_top):
            preferred = spatial_top["candidate"]
            confidence = 0.78
            explanation = "Spatio 证据有多个异常上游调用者，Judge 信任空间传播路径。"
        else:
            explanation = "Temporal 与 Spatio 证据不完全一致，Judge 使用归一化秩融合。"

        fused = self._rank_fusion(candidates, temporal_rank, spatial_rank)
        if preferred is not None:
            fused[preferred] = fused.get(preferred, 0.0) + 2.0

        ordered = sorted(candidates, key=lambda name: (-fused.get(name, 0.0), fallback_ranking.index(name)))
        seen = set(ordered)
        ordered.extend([name for name in fallback_ranking if name not in seen])

        return {
            "ranking": ordered,
            "confidence": confidence,
            "explanation": explanation,
            "evidence_size": len(temporal_cards) + len(spatial_cards),
            "fused_score": fused,
        }

    def _has_strong_spatial_support(self, spatial_top: dict[str, Any]) -> bool:
        return (
            spatial_top["spatial_margin"] >= self.spatial_margin_threshold
            and len(spatial_top.get("supporting_callers", [])) >= 2
        )

    def _has_strong_temporal_support(
        self,
        temporal_top: dict[str, Any],
        spatial_top: dict[str, Any] | None,
    ) -> bool:
        if temporal_top["temporal_margin"] < self.temporal_margin_threshold:
            return False
        if temporal_top["temporal_margin"] >= 0.32:
            return True
        # 当空间证据的异常上游不足时，较小的时间领先也值得信任。
        if spatial_top is None:
            return True
        return len(spatial_top.get("supporting_callers", [])) < 2

    @staticmethod
    def _rank_fusion(
        candidates: list[str],
        temporal_rank: dict[str, int],
        spatial_rank: dict[str, int],
    ) -> dict[str, float]:
        fused: dict[str, float] = {}
        for name in candidates:
            score = 0.0
            if name in temporal_rank:
                score += 1.0 / temporal_rank[name]
            if name in spatial_rank:
                score += 1.0 / spatial_rank[name]
            fused[name] = score
        return fused


def fixed_rank_fusion(
    temporal_result: dict[str, Any],
    spatial_result: dict[str, Any],
    fallback_ranking: list[str],
) -> list[str]:
    """无 Judge 的固定秩融合，用于基线和消融。"""
    temporal_rank = {name: rank for rank, name in enumerate(temporal_result["ranking"], start=1)}
    spatial_rank = {name: rank for rank, name in enumerate(spatial_result["ranking"], start=1)}
    candidates = list(dict.fromkeys(temporal_result["ranking"] + spatial_result["ranking"]))
    score = {
        name: (1.0 / temporal_rank.get(name, len(candidates) + 1))
        + (1.0 / spatial_rank.get(name, len(candidates) + 1))
        for name in candidates
    }
    ordered = sorted(candidates, key=lambda name: (-score[name], fallback_ranking.index(name)))
    return ordered


class STARSystem:
    """STAR 编排器，将 Linear Skill、Temporal、Spatio、Judge 串联起来。"""

    def __init__(self, data: TelemetryData, top_k: int = 5, alpha: float = 0.75) -> None:
        self.data = data
        self.top_k = top_k
        self.temporal_agent = TemporalAgent(top_k=top_k)
        self.spatio_agent = SpatioAgent(alpha=alpha, top_k=top_k)
        self.judge_agent = JudgeAgent()

    def diagnose(
        self,
        incident: pd.Series | dict[str, Any],
        anomaly_scores: np.ndarray | None = None,
        thresholds: np.ndarray | None = None,
        use_temporal: bool = True,
        use_spatio: bool = True,
        use_judge: bool = True,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        scores = self.data.anomaly_scores if anomaly_scores is None else anomaly_scores
        th = self.data.thresholds if thresholds is None else thresholds
        top_k = self.top_k if top_k is None else top_k
        start, end = incident_window(self.data, incident)
        local_score = np.max(scores[:, start : end + 1], axis=1)
        fallback_order = np.argsort(-local_score)
        fallback_ranking = [self.data.instances[int(i)] for i in fallback_order]

        temporal_result = (
            self.temporal_agent.run(self.data, incident, scores, th, top_k=top_k)
            if use_temporal
            else {"ranking": fallback_ranking, "cards": [], "local_score": local_score, "margin": 0.0}
        )
        spatial_result = (
            self.spatio_agent.run(self.data, incident, scores, th, top_k=top_k)
            if use_spatio
            else {"ranking": fallback_ranking, "cards": [], "local_score": local_score, "margin": 0.0}
        )

        if use_judge and use_temporal and use_spatio:
            judged = self.judge_agent.judge(
                self.data,
                temporal_result["cards"],
                spatial_result["cards"],
                fallback_ranking,
            )
            ranking = judged["ranking"]
            explanation = judged["explanation"]
            evidence_size = judged["evidence_size"]
            confidence = judged["confidence"]
        elif use_temporal and not use_spatio:
            ranking = temporal_result["ranking"]
            explanation = "关闭 Spatio Agent，使用 Temporal Agent 排序。"
            evidence_size = len(temporal_result["cards"])
            confidence = 0.55
        elif use_spatio and not use_temporal:
            ranking = spatial_result["ranking"]
            explanation = "关闭 Temporal Agent，使用 Spatio Agent 排序。"
            evidence_size = len(spatial_result["cards"])
            confidence = 0.55
        else:
            ranking = fixed_rank_fusion(temporal_result, spatial_result, fallback_ranking)
            explanation = "关闭 Judge Agent，使用固定秩融合。"
            evidence_size = len(temporal_result["cards"]) + len(spatial_result["cards"])
            confidence = 0.45

        # 不真实等待，只模拟诊断耗时：STAR 只读取 top-k 证据卡，延迟随证据卡线性增长。
        latency_ms = 8.0 + 1.4 * evidence_size + 0.03 * len(self.data.instances)

        return {
            "ranking": ranking,
            "explanation": explanation,
            "confidence": confidence,
            "latency_ms": float(latency_ms),
            "evidence_size": int(evidence_size),
            "temporal_cards": temporal_result["cards"],
            "spatial_cards": spatial_result["cards"],
            "temporal_margin": float(temporal_result.get("margin", 0.0)),
            "spatial_margin": float(spatial_result.get("margin", 0.0)),
        }
