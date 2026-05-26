# STAR: Spatio-Temporal Agent Orchestration for Root Cause Analysis

This repository provides a lightweight, deterministic, and reproducible implementation for the paper **“STAR: Spatio-Temporal Agent Orchestration for Root Cause Analysis in Large-Scale Industrial Systems.”**

STAR targets root cause analysis (RCA) in large-scale industrial software systems. In production environments, monitoring platforms continuously generate massive metrics, logs, and traces. Meanwhile, failures propagate along service dependencies, making downstream symptoms appear more salient than the true root cause. STAR follows a simple principle: instead of asking one monolithic agent to read all raw telemetry, first compress heterogeneous telemetry into compact anomaly evidence, then orchestrate specialized agents for temporal reasoning, spatial reasoning, and final judgment.

This codebase is a local reproducible simulation of the STAR workflow. It does not call external LLM APIs. Agent behavior is implemented with deterministic evidence-ranking rules so experiments can be repeated and paper tables/figures can be generated locally.

## Motivation

Industrial RCA must satisfy three practical requirements:

- **Fast**: incidents must be diagnosed quickly to reduce business loss and cascading impact.
- **Accurate**: operators need the true root cause, not propagated symptoms.
- **Explainable**: diagnosis should be grounded in concrete temporal, spatial, and telemetry evidence.

The STAR paper identifies three key challenges:

- **Telemetry information explosion**: metrics, logs, and traces are too large and noisy to feed directly into a general-purpose agent.
- **Temporal ambiguity**: downstream symptoms may be more severe, but root causes usually occur earlier.
- **Spatial propagation**: failures propagate through directed service dependencies, so RCA must reason over topology.

STAR addresses these challenges through evidence-constrained spatio-temporal agent orchestration.

## Method Overview

The STAR workflow implemented in this repository follows the paper design:

```text
Metrics / Logs / Traces
        |
        v
Telemetry construction
        |
        v
Linear Skill
        |
        v
Compact anomaly evidence
        |
        +-------------------+
        |                   |
        v                   v
Temporal Agent        Spatio Agent
        |                   |
        +---------+---------+
                  v
              Judge Agent
                  |
                  v
Root-cause ranking + explanation
```

Main components:

- **Telemetry Construction**: aligns metrics, logs, and traces into unified time-window features.
- **Linear Skill**: predicts the current observation window from historical windows and uses prediction error as anomaly evidence.
- **Temporal Agent**: ranks candidates by first abnormal time, capturing the principle that causes usually precede symptoms.
- **Spatio Agent**: aggregates anomaly evidence backward along the `caller -> callee` service topology to model failure propagation.
- **Judge Agent**: arbitrates between temporal and spatial evidence and returns a root-cause ranking with explanation cards.

## Repository Structure

```text
.
├── STAR.pdf                         # STAR paper draft
├── README.md                        # Project documentation
├── generate_data.py                 # Synthetic industrial RCA dataset generator
├── star.py                          # Core STAR implementation
├── baselines.py                     # Baselines and ablation variants
├── run_experiments.py               # Main experiment runner
├── plot_ablation_circular_bars.py   # Ablation figure script
├── generate_rca_motivation_case.py  # K8s motivation case data and figures
├── plot_window_sensitivity.py       # Window-length sensitivity figures
├── data/                            # Generated D1/D2/D3 datasets
├── results/                         # Experiment CSV/JSON outputs
├── figures/                         # Ablation figures
└── outputs/                         # Motivation and sensitivity figures
```

## Environment

Recommended Python version: **Python 3.9+**.

Install common dependencies:

```bash
pip install numpy pandas matplotlib scienceplots
```

`scienceplots` is optional. If it is unavailable, the plotting scripts fall back to a standard Matplotlib style.

## Quick Start

Generate synthetic RCA datasets:

```bash
python3 generate_data.py --scale_factor 0.001
```

Run STAR, baselines, and ablation experiments:

```bash
python3 run_experiments.py
```

Generate paper-style figures:

```bash
python3 plot_ablation_circular_bars.py
python3 generate_rca_motivation_case.py
python3 plot_window_sensitivity.py
```

If `python` already points to Python 3 on your machine, `python` can be used instead of `python3`.

## Datasets

`generate_data.py` creates three synthetic RCA datasets aligned with the experimental setting in the paper:

- **D1**: cloud-deployed e-commerce simulation with 46 instances.
- **D2**: production-grade banking microservice system with 41 instances.
- **D3**: Google Online Boutique style Kubernetes microservice system with 10 instances.

Each dataset directory contains:

- `metrics.csv`: time-window metric values.
- `logs.csv`: log-template counts.
- `traces.csv`: caller-callee trace latency, status, and count.
- `incidents.csv`: incident windows and ground-truth root causes.
- `topology.csv`: directed service dependency graph.
- `metadata.json`: dataset scale, scenario, and failure-type metadata.

These datasets are synthetic local experiment data. They preserve the RCA structure used in the paper, but they are not raw production telemetry.

## Experiments

`run_experiments.py` compares STAR with:

- Raw anomaly ranking
- Temporal-only
- Spatio-only
- Fixed rank fusion
- Monolithic-agent simulation
- STAR ablation variants

The script writes:

- `results/root_cause_results_D1.csv`
- `results/root_cause_results_D2.csv`
- `results/root_cause_results_D3.csv`
- `results/root_cause_results.csv`
- `results/overall_results.csv`
- `results/efficiency_results.csv`
- `results/ablation_results.csv`
- `results/case_studies.json`

Evaluation metrics:

- **Hit@1**
- **Hit@3**
- **Hit@5**
- **MRR**
- **Average Rank**
- **Average diagnostic latency**
- **Average evidence size**

## Figure Scripts

This repository includes several paper-style plotting scripts:

- `plot_ablation_circular_bars.py`: draws circular bar figures for STAR ablation results.
- `generate_rca_motivation_case.py`: generates a Kubernetes microservice motivation case. In this case, `currency` receives an injected network-delay fault, while `checkout` and `frontend` show delayed propagated latency symptoms.
- `plot_window_sensitivity.py`: draws window-length sensitivity curves for Hit@1, Hit@3, and MRR.

Typical outputs:

- `figures/ablation_*_circular_bar.pdf`
- `outputs/rca_motivation_latency_case.pdf`
- `outputs/service_pdfs/*.pdf`
- `outputs/window_sensitivity/*.pdf`

## Reproducible Outputs

The current workspace contains:

- `data/D1/`
- `data/D2/`
- `data/D3/`
- `results/overall_results.csv`
- `results/ablation_results.csv`
- `results/efficiency_results.csv`
- paper-ready figures under `figures/` and `outputs/`

Use `results/*.csv` as the source for paper tables, and use PDF/SVG files under `figures/` and `outputs/` as paper figures.

## Notes

- This repository reproduces the STAR paper workflow and experimental organization.
- The current implementation is a lightweight simulation and does not require external LLM APIs or API keys.
- Synthetic data generation uses fixed random seeds by default.
- Generated telemetry is compact time-window data, not full raw production logs or traces.
- Plotting scripts are decoupled from the core RCA logic so figure styles can be adjusted independently.

## Citation

If you use this repository, please cite the STAR paper:

```bibtex
@inproceedings{cui2026star,
  title     = {STAR: Spatio-Temporal Agent Orchestration for Root Cause Analysis in Large-Scale Industrial Systems},
  author    = {Cui, Hang and Wang, Zexin and Pei, Changhua and Hu, Cenjie and Si, Haotian and Hu, Juncheng and Pei, Dan and Li, Jingjing and Xie, Gaogang},
  booktitle = {Proceedings of the ACM/IEEE International Conference on Automated Software Engineering},
  year      = {2026}
}
```
