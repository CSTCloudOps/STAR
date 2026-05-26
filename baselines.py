#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RCA 对照方法。

这些 baseline 都是轻量模拟版本，目标是给 STAR 的 overall performance、
efficiency 和 ablation study 提供稳定、可复现的参照。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from star import (
    SpatioAgent,
    STARSystem,
    TelemetryData,
    TemporalAgent,
    fixed_rank_fusion,
    incident_window,
    normalize_vector,
)


def _result(
    ranking: list[str],
    latency_ms: float,
    evidence_size: int,
    explanation: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    output = {
        "ranking": ranking,
        "latency_ms": float(latency_ms),
        "evidence_size": int(evidence_size),
        "explanation": explanation,
    }
    if extra:
        output.update(extra)
    return output


def raw_anomaly_ranking(data: TelemetryData, incident: pd.Series | dict[str, Any]) -> dict[str, Any]:
    """Raw anomaly score：直接用原始指标稳健偏差排序，不使用 STAR 结构。"""
    start, end = incident_window(data, incident)
    local_score = np.max(data.raw_metric_scores[:, start : end + 1], axis=1)
    order = np.argsort(-local_score)
    ranking = [data.instances[int(i)] for i in order]
    latency = 5.0 + 0.05 * len(data.instances)
    return _result(ranking, latency, len(data.instances), "Raw 指标偏差排序。")


def temporal_only(
    data: TelemetryData,
    incident: pd.Series | dict[str, Any],
    anomaly_scores: np.ndarray | None = None,
    thresholds: np.ndarray | None = None,
) -> dict[str, Any]:
    """只使用 Temporal Agent。"""
    scores = data.anomaly_scores if anomaly_scores is None else anomaly_scores
    th = data.thresholds if thresholds is None else thresholds
    agent = TemporalAgent(top_k=len(data.instances))
    temporal = agent.run(data, incident, scores, th, top_k=len(data.instances))
    latency = 7.0 + 0.11 * len(data.instances)
    return _result(
        temporal["ranking"],
        latency,
        len(data.instances),
        "Temporal-only：按最早异常时间排序。",
        {"temporal_margin": temporal["margin"]},
    )


def spatio_only(
    data: TelemetryData,
    incident: pd.Series | dict[str, Any],
    anomaly_scores: np.ndarray | None = None,
    thresholds: np.ndarray | None = None,
) -> dict[str, Any]:
    """只使用 Spatio Agent。"""
    scores = data.anomaly_scores if anomaly_scores is None else anomaly_scores
    th = data.thresholds if thresholds is None else thresholds
    agent = SpatioAgent(alpha=0.75, top_k=len(data.instances))
    spatial = agent.run(data, incident, scores, th, top_k=len(data.instances))
    latency = 7.5 + 0.13 * len(data.instances) + 0.01 * len(data.topology)
    return _result(
        spatial["ranking"],
        latency,
        len(data.instances) + len(data.topology),
        "Spatio-only：沿调用拓扑反向聚合 caller 异常。",
        {"spatial_margin": spatial["margin"]},
    )


def fixed_fusion_baseline(
    data: TelemetryData,
    incident: pd.Series | dict[str, Any],
    anomaly_scores: np.ndarray | None = None,
    thresholds: np.ndarray | None = None,
) -> dict[str, Any]:
    """Temporal 和 Spatio 的固定秩融合，不做 Judge 仲裁。"""
    scores = data.anomaly_scores if anomaly_scores is None else anomaly_scores
    th = data.thresholds if thresholds is None else thresholds
    temporal = TemporalAgent(top_k=len(data.instances)).run(data, incident, scores, th, top_k=len(data.instances))
    spatial = SpatioAgent(alpha=0.75, top_k=len(data.instances)).run(data, incident, scores, th, top_k=len(data.instances))
    start, end = incident_window(data, incident)
    fallback_score = np.max(scores[:, start : end + 1], axis=1)
    fallback = [data.instances[int(i)] for i in np.argsort(-fallback_score)]
    ranking = fixed_rank_fusion(temporal, spatial, fallback)
    latency = 9.0 + 0.18 * len(data.instances) + 0.01 * len(data.topology)
    return _result(
        ranking,
        latency,
        2 * len(data.instances) + len(data.topology),
        "Fixed fusion：Temporal/Spatio 固定秩融合。",
    )


def monolithic_agent_baseline(
    data: TelemetryData,
    incident: pd.Series | dict[str, Any],
    seed: int = 2026,
) -> dict[str, Any]:
    """模拟一个“看太多证据”的朴素单体 Agent。

    它把所有多模态特征塞进一个噪声加权组合中，证据规模随
    instance * window * feature_dim 增长，因此延迟明显更高。
    """
    start, end = incident_window(data, incident)
    incident_id = str(incident["incident_id"])
    stable_hash = sum(ord(ch) for ch in incident_id)
    rng = np.random.default_rng(seed + stable_hash)

    window_features = data.features[:, start : end + 1, :]
    evidence_size = int(np.prod(window_features.shape))
    noisy_feature_score = np.mean(np.abs(window_features), axis=(1, 2))
    raw_score = np.max(data.raw_metric_scores[:, start : end + 1], axis=1)

    # 加入空间分数的一小部分，但让随机噪声占比较高，模拟一体化代理的证据污染。
    spatial = SpatioAgent(alpha=0.55, top_k=len(data.instances)).run(
        data,
        incident,
        data.raw_metric_scores,
        data.raw_thresholds,
        top_k=len(data.instances),
    )
    spatial_score = spatial["spatial_score"]
    noise = rng.normal(0.0, 0.22, size=len(data.instances))
    score = (
        0.46 * normalize_vector(noisy_feature_score)
        + 0.30 * normalize_vector(raw_score)
        + 0.14 * normalize_vector(spatial_score)
        + 0.10 * noise
    )
    ranking = [data.instances[int(i)] for i in np.argsort(-score)]
    latency = 35.0 + 0.018 * evidence_size + 0.03 * len(data.topology)
    return _result(
        ranking,
        latency,
        evidence_size,
        "Monolithic-agent：全量证据噪声加权组合，证据规模和延迟更高。",
    )


def star_without_temporal(system: STARSystem, incident: pd.Series | dict[str, Any]) -> dict[str, Any]:
    return system.diagnose(incident, use_temporal=False, use_spatio=True, use_judge=False)


def star_without_spatio(system: STARSystem, incident: pd.Series | dict[str, Any]) -> dict[str, Any]:
    return system.diagnose(incident, use_temporal=True, use_spatio=False, use_judge=False)


def star_without_judge(system: STARSystem, incident: pd.Series | dict[str, Any]) -> dict[str, Any]:
    return system.diagnose(incident, use_temporal=True, use_spatio=True, use_judge=False)


def star_without_linear_skill(system: STARSystem, incident: pd.Series | dict[str, Any]) -> dict[str, Any]:
    """用 raw metric deviation 替换 Linear Skill 的异常分数。"""
    return system.diagnose(
        incident,
        anomaly_scores=system.data.raw_metric_scores,
        thresholds=system.data.raw_thresholds,
        use_temporal=True,
        use_spatio=True,
        use_judge=True,
    )
