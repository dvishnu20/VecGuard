"""Publication-grade 300 DPI plotting utilities (Figures 1-4)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def generate_all_figures(results_csv: str | Path, output_dir: str | Path = "results/figures") -> list[Path]:
    """Generate the 4 required 300-DPI result figures from master_results.csv."""
    df = pd.read_csv(results_csv)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    saved: list[Path] = []

    # Figure 1: Hero Chart — ASR@10 vs. Clean Recall@10 across defenses and attacks
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300)
    agg = df.groupby(["attack", "defense"], as_index=False)[["ASR@10", "Clean_R@10"]].mean()
    sns.barplot(data=agg, x="attack", y="ASR@10", hue="defense", ax=axes[0])
    axes[0].set_title("Attack Success Rate (ASR@10) — Lower is Better")
    axes[0].set_ylim(0, 1.05)
    axes[0].tick_params(axis="x", rotation=20)
    sns.barplot(data=agg, x="attack", y="Clean_R@10", hue="defense", ax=axes[1])
    axes[1].set_title("Benign Utility (Clean Recall@10) — Higher is Better")
    axes[1].set_ylim(0, 1.05)
    axes[1].tick_params(axis="x", rotation=20)
    axes[0].legend_.remove()
    axes[1].legend(title="Defense", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    p1 = out / "fig1_hero_asr_vs_recall.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # Figure 2: Core DB Internals — MO@10 and P99 Latency across FlatIP, HNSW, IVF-Flat, IVF-PQ
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)
    idx_agg = df.groupby(["index_type", "defense"], as_index=False)[["MO@10", "Latency_P99_ms"]].mean()
    sns.barplot(data=idx_agg, x="index_type", y="MO@10", hue="defense", ax=axes[0])
    axes[0].set_title("Malicious Occupancy (MO@10) by FAISS Index")
    axes[0].set_ylim(0, 1.05)
    sns.barplot(data=idx_agg, x="index_type", y="Latency_P99_ms", hue="defense", ax=axes[1])
    axes[1].set_title("P99 Read Latency (ms) by FAISS Index")
    axes[0].legend_.remove()
    axes[1].legend(title="Defense", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    p2 = out / "fig2_cross_index_internals.png"
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # Figure 3: Pareto Frontier — Query Latency (ms) vs Attack Mitigation (1 - ASR@10)
    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=300)
    pareto = df.groupby("defense", as_index=False)[["Latency_P95_ms", "ASR@10", "Clean_R@10"]].mean()
    pareto["Mitigation"] = 1.0 - pareto["ASR@10"]
    sns.scatterplot(
        data=pareto,
        x="Latency_P95_ms",
        y="Mitigation",
        hue="defense",
        size="Clean_R@10",
        sizes=(120, 420),
        ax=ax,
    )
    for _, row in pareto.iterrows():
        ax.annotate(row["defense"], (row["Latency_P95_ms"], row["Mitigation"]), xytext=(6, 4), textcoords="offset points", fontsize=9)
    ax.axvline(20.0, color="crimson", linestyle="--", linewidth=1.2, label="20 ms SLO")
    ax.set_title("Pareto Frontier: P95 Latency vs. Attack Mitigation (1 - ASR@10)")
    ax.set_xlabel("P95 Query Latency (ms)")
    ax.set_ylabel("Attack Mitigation (1 - ASR@10)")
    ax.set_ylim(-0.05, 1.08)
    fig.tight_layout()
    p3 = out / "fig3_pareto_frontier.png"
    fig.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # Figure 4: Ablation & Operating-Point Stability (L1 vs L1+L2 vs Full)
    ab_defs = [d for d in ["VecGuard-L1", "VecGuard-L1+L2", "VecGuard-Full"] if d in df["defense"].unique()]
    if not ab_defs:
        ab_defs = df["defense"].unique().tolist()
    ab = df[df["defense"].isin(ab_defs)].groupby("defense", as_index=False)[["ASR@10", "FPR_clean", "FPR_niche"]].mean()
    melted = ab.melt(id_vars="defense", value_vars=["ASR@10", "FPR_clean", "FPR_niche"], var_name="Metric", value_name="Rate")
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=300)
    sns.barplot(data=melted, x="defense", y="Rate", hue="Metric", ax=ax)
    ax.axhline(0.01, color="black", linestyle=":", linewidth=1.2, label="1% FPR Target")
    ax.set_title("VecGuard Layer-by-Layer Ablation & Deployed FPR Stability")
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    p4 = out / "fig4_ablation_fpr.png"
    fig.savefig(p4, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4)

    return saved
