#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""运行 STAR RCA 模拟实验，并导出论文画表所需 CSV。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from baselines import (
    fixed_fusion_baseline,
    monolithic_agent_baseline,
    raw_anomaly_ranking,
    spatio_only,
    star_without_judge,
    star_without_linear_skill,
    star_without_spatio,
    star_without_temporal,
    temporal_only,
)
from star import STARSystem, load_dataset


DATASETS = ["D1", "D2", "D3"]


def evaluate_one(ranking: list[str], root: str) -> dict[str, float]:
    """计算单个 incident 的 Hit@K 与 MRR。"""
    if root in ranking:
        rank = ranking.index(root) + 1
    else:
        rank = 10**9
    return {
        "rank": float(rank),
        "hit@1": float(rank <= 1),
        "hit@3": float(rank <= 3),
        "hit@5": float(rank <= 5),
        "mrr": 0.0 if rank >= 10**9 else 1.0 / rank,
    }


def aggregate(rows: list[dict[str, Any]] | pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    metrics = (
        df.groupby(group_cols)
        .agg(
            incidents=("incident_id", "count"),
            hit_at_1=("hit@1", "mean"),
            hit_at_3=("hit@3", "mean"),
            hit_at_5=("hit@5", "mean"),
            mrr=("mrr", "mean"),
            avg_rank=("rank", "mean"),
        )
        .reset_index()
    )
    for col in ["hit_at_1", "hit_at_3", "hit_at_5", "mrr", "avg_rank"]:
        metrics[col] = metrics[col].round(4)
    return metrics


def aggregate_efficiency(rows: list[dict[str, Any]] | pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    metrics = (
        df.groupby(group_cols)
        .agg(
            incidents=("incident_id", "count"),
            avg_latency_ms=("latency_ms", "mean"),
            avg_evidence_size=("evidence_size", "mean"),
        )
        .reset_index()
    )
    metrics["avg_latency_ms"] = metrics["avg_latency_ms"].round(3)
    metrics["avg_evidence_size"] = metrics["avg_evidence_size"].round(2)
    return metrics


def append_prediction_row(
    rows: list[dict[str, Any]],
    dataset: str,
    experiment_type: str,
    method: str,
    incident: pd.Series,
    result: dict[str, Any],
    ablation: str = "",
) -> None:
    """保存单条 incident 的根因排名结果。

    这里不计算 Hit@K/MRR，评估指标统一从落盘后的 root_cause_results_*.csv
    再读取计算，保证“先保存根因结果，再计算评估效果”。
    """
    root = str(incident["root_cause_instance"])
    ranking = [str(x) for x in result["ranking"]]
    row = {
        "dataset": dataset,
        "experiment_type": experiment_type,
        "method": method,
        "ablation": ablation,
        "incident_id": incident["incident_id"],
        "start_time": incident["start_time"],
        "end_time": incident["end_time"],
        "root_cause_instance": root,
        "failure_type": incident["failure_type"],
        "predicted_root_cause": ranking[0] if ranking else "",
        "top3_candidates": json.dumps(ranking[:3], ensure_ascii=False),
        "top5_candidates": json.dumps(ranking[:5], ensure_ascii=False),
        "ranked_candidates": json.dumps(ranking, ensure_ascii=False),
        "latency_ms": result["latency_ms"],
        "evidence_size": result["evidence_size"],
        "confidence": result.get("confidence", ""),
        "explanation": result.get("explanation", ""),
    }
    rows.append(row)


def parse_ranking(value: Any) -> list[str]:
    """从 CSV 字符串中恢复候选排名列表。"""
    if isinstance(value, list):
        return [str(x) for x in value]
    if pd.isna(value):
        return []
    parsed = json.loads(str(value))
    return [str(x) for x in parsed]


def build_eval_rows(predictions: pd.DataFrame) -> pd.DataFrame:
    """从已保存的根因排名结果计算单 incident 评估明细。"""
    rows: list[dict[str, Any]] = []
    for _, row in predictions.iterrows():
        ranking = parse_ranking(row["ranked_candidates"])
        root = str(row["root_cause_instance"])
        eval_metrics = evaluate_one(ranking, root)
        rows.append(
            {
                "dataset": row["dataset"],
                "experiment_type": row["experiment_type"],
                "method": row["method"],
                "ablation": row.get("ablation", ""),
                "incident_id": row["incident_id"],
                "root_cause_instance": root,
                "failure_type": row["failure_type"],
                "latency_ms": float(row["latency_ms"]),
                "evidence_size": float(row["evidence_size"]),
                "top1": row["predicted_root_cause"],
                **eval_metrics,
            }
        )
    return pd.DataFrame(rows)


def require_data(data_root: Path) -> None:
    missing = [
        name
        for name in DATASETS
        if not (data_root / name / "metrics.csv").exists()
        or not (data_root / name / "incidents.csv").exists()
    ]
    if missing:
        names = ", ".join(missing)
        raise FileNotFoundError(
            f"缺少数据集 {names}。请先运行：python generate_data.py --scale_factor 0.001"
        )


def run_dataset(dataset_dir: Path, top_k: int, seed: int) -> tuple[list[dict], list[dict]]:
    data = load_dataset(dataset_dir)
    system = STARSystem(data, top_k=top_k, alpha=0.75)

    prediction_rows: list[dict[str, Any]] = []
    case_studies: list[dict[str, Any]] = []

    methods: list[tuple[str, Callable[[pd.Series], dict[str, Any]]]] = [
        ("STAR", lambda inc: system.diagnose(inc)),
        ("Raw anomaly ranking", lambda inc: raw_anomaly_ranking(data, inc)),
        ("Temporal-only", lambda inc: temporal_only(data, inc)),
        ("Spatio-only", lambda inc: spatio_only(data, inc)),
        ("Fixed rank fusion", lambda inc: fixed_fusion_baseline(data, inc)),
        ("Monolithic-agent simulation", lambda inc: monolithic_agent_baseline(data, inc, seed=seed)),
    ]

    ablations: list[tuple[str, Callable[[pd.Series], dict[str, Any]]]] = [
        ("STAR full", lambda inc: system.diagnose(inc)),
        ("STAR w/o Temporal Agent", lambda inc: star_without_temporal(system, inc)),
        ("STAR w/o Spatio Agent", lambda inc: star_without_spatio(system, inc)),
        ("STAR w/o Judge Agent", lambda inc: star_without_judge(system, inc)),
        ("STAR w/o Linear Skill", lambda inc: star_without_linear_skill(system, inc)),
    ]

    for idx, incident in data.incidents.iterrows():
        star_result_for_case: dict[str, Any] | None = None

        for method_name, method_fn in methods:
            result = method_fn(incident)
            append_prediction_row(
                prediction_rows,
                data.dataset_name,
                "overall",
                method_name,
                incident,
                result,
            )
            if method_name == "STAR":
                star_result_for_case = result

        for ablation_name, ablation_fn in ablations:
            result = ablation_fn(incident)
            append_prediction_row(
                prediction_rows,
                data.dataset_name,
                "ablation",
                ablation_name,
                incident,
                result,
                ablation=ablation_name,
            )

        # 每个数据集保留前 3 个 case study，包含 Judge 解释和证据卡。
        if idx < 3 and star_result_for_case is not None:
            case_studies.append(
                {
                    "dataset": data.dataset_name,
                    "incident_id": incident["incident_id"],
                    "root_cause_instance": incident["root_cause_instance"],
                    "failure_type": incident["failure_type"],
                    "star_top5": star_result_for_case["ranking"][:5],
                    "explanation": star_result_for_case["explanation"],
                    "confidence": round(float(star_result_for_case["confidence"]), 4),
                    "temporal_margin": round(float(star_result_for_case["temporal_margin"]), 4),
                    "spatial_margin": round(float(star_result_for_case["spatial_margin"]), 4),
                    "temporal_cards": star_result_for_case["temporal_cards"],
                    "spatial_cards": star_result_for_case["spatial_cards"],
                }
            )

    return prediction_rows, case_studies


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 STAR RCA 实验")
    parser.add_argument("--data_dir", default="data", help="数据目录，默认 data")
    parser.add_argument("--results_dir", default="results", help="结果目录，默认 results")
    parser.add_argument("--top_k", type=int, default=5, help="Judge Agent 使用的证据卡数量")
    parser.add_argument("--seed", type=int, default=2026, help="随机基线使用的 seed")
    args = parser.parse_args()

    data_root = Path(args.data_dir)
    results_root = Path(args.results_dir)
    results_root.mkdir(parents=True, exist_ok=True)
    require_data(data_root)

    prediction_files: list[Path] = []
    all_case_studies: list[dict[str, Any]] = []

    for dataset_name in DATASETS:
        print(f"加载并运行 {dataset_name} ...")
        predictions, cases = run_dataset(data_root / dataset_name, args.top_k, args.seed)
        prediction_path = results_root / f"root_cause_results_{dataset_name}.csv"
        pd.DataFrame(predictions).to_csv(prediction_path, index=False)
        prediction_files.append(prediction_path)
        print(f"已保存 {dataset_name} 根因结果：{prediction_path}")
        all_case_studies.extend(cases)

    # 第二阶段：从已经保存的 D1/D2/D3 根因结果文件读取，再计算评估指标。
    all_predictions = pd.concat([pd.read_csv(path) for path in prediction_files], ignore_index=True)
    all_predictions.to_csv(results_root / "root_cause_results.csv", index=False)
    eval_rows = build_eval_rows(all_predictions)

    overall_rows = eval_rows[eval_rows["experiment_type"] == "overall"].copy()
    ablation_rows = eval_rows[eval_rows["experiment_type"] == "ablation"].copy()

    overall_results = aggregate(overall_rows, ["dataset", "method"])
    efficiency_results = aggregate_efficiency(overall_rows, ["dataset", "method"])
    ablation_results = aggregate(ablation_rows, ["dataset", "ablation"])

    # 增加 overall 平均，方便直接画总表。
    overall_mean = aggregate(overall_rows, ["method"])
    overall_mean.insert(0, "dataset", "ALL")
    efficiency_mean = aggregate_efficiency(overall_rows, ["method"])
    efficiency_mean.insert(0, "dataset", "ALL")
    ablation_mean = aggregate(ablation_rows, ["ablation"])
    ablation_mean.insert(0, "dataset", "ALL")

    overall_results = pd.concat([overall_results, overall_mean], ignore_index=True)
    efficiency_results = pd.concat([efficiency_results, efficiency_mean], ignore_index=True)
    ablation_results = pd.concat([ablation_results, ablation_mean], ignore_index=True)

    overall_results.to_csv(results_root / "overall_results.csv", index=False)
    efficiency_results.to_csv(results_root / "efficiency_results.csv", index=False)
    ablation_results.to_csv(results_root / "ablation_results.csv", index=False)
    with (results_root / "case_studies.json").open("w", encoding="utf-8") as f:
        json.dump(all_case_studies, f, ensure_ascii=False, indent=2)

    print("\nOverall performance（ALL）：")
    print(
        overall_results[overall_results["dataset"] == "ALL"]
        .sort_values("hit_at_1", ascending=False)
        .to_string(index=False)
    )

    print("\nEfficiency（ALL）：")
    print(
        efficiency_results[efficiency_results["dataset"] == "ALL"]
        .sort_values("avg_latency_ms")
        .to_string(index=False)
    )

    print("\nAblation study（ALL）：")
    print(
        ablation_results[ablation_results["dataset"] == "ALL"]
        .sort_values("hit_at_1", ascending=False)
        .to_string(index=False)
    )

    print(f"\n结果已保存到：{results_root.resolve()}")


if __name__ == "__main__":
    main()
