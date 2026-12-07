"""Module 5 — three-panel results dashboard (FR-5.1 to FR-5.3).

Every panel is drawn from a saved module output (never hard-coded):
  A  ROC curve          <- outputs/test_predictions.csv + model_metrics.json
  B  attention heatmap  <- outputs/attention_result.npz
  C  latency bars       <- outputs/latency_log.csv
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, roc_curve

from attention import load_attention
from config import FIGURES_DIR, LATENCY_LOG_PATH, TEST_PREDICTIONS_PATH, ensure_dirs
from risk_model import MODEL_LABELS, load_metrics

STAGE_LABELS = {"rag_query": "RAG retrieval", "llm_report": "Report generation"}


def latency_summary() -> pd.DataFrame:
    if not LATENCY_LOG_PATH.exists():
        return pd.DataFrame(columns=["stage", "mean_s", "n"])
    log = pd.read_csv(LATENCY_LOG_PATH)
    s = log.groupby("stage")["latency_s"].agg(["mean", "count"]).reset_index()
    s.columns = ["stage", "mean_s", "n"]
    order = {k: i for i, k in enumerate(STAGE_LABELS)}
    return s.sort_values("stage", key=lambda c: c.map(order).fillna(99)).reset_index(drop=True)


def build_dashboard(save_path=None, dpi: int = 150):
    ensure_dirs()
    save_path = save_path or FIGURES_DIR / "dashboard.png"
    metrics = load_metrics()
    best = metrics["selected_model"]
    preds = pd.read_csv(TEST_PREDICTIONS_PATH)
    sequence, weights = load_attention()
    lat = latency_summary()

    fig, axes = plt.subplots(1, 3, figsize=(19, 5.6), gridspec_kw={"width_ratios": [1, 1.15, 1]})

    # Panel A — ROC
    ax = axes[0]
    for name, color in [("logistic_regression", "#0F6E6E"), ("random_forest", "#C2702B")]:
        fpr, tpr, _ = roc_curve(preds["y_true"], preds[f"{name}_score"])
        tag = " (selected)" if name == best else ""
        ax.plot(fpr, tpr, color=color, lw=2.4 if tag else 1.4,
                label=f"{MODEL_LABELS[name]}{tag} — AUC {auc(fpr, tpr):.2f}")
    ax.plot([0, 1], [0, 1], ls="--", color="gray", lw=1)
    ax.set_title("A · Risk Classifier ROC Curve (test set)", fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=9)

    # Panel B — attention
    ax = axes[1]
    im = ax.imshow(weights, cmap="viridis")
    n = len(sequence)
    labels = [f"{b}{i + 1}" for i, b in enumerate(sequence)]
    ax.set_xticks(range(n), labels, rotation=90, fontsize=6)
    ax.set_yticks(range(n), labels, fontsize=6)
    ax.set_xlabel("Key position (attended to)")
    ax.set_ylabel("Query position")
    ax.set_title(f"B · mRNA Self-Attention Weights ({n} nt)", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    # Panel C — latency
    ax = axes[2]
    if len(lat):
        names = [STAGE_LABELS.get(s, s) for s in lat["stage"]]
        vals = lat["mean_s"].to_numpy()
        bars = ax.bar(names, vals, color=["#0F6E6E", "#1F3A5F", "#8A8A8A"][:len(vals)])
        for b, v, k in zip(bars, vals, lat["n"]):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v * 1000:.1f} ms\n(n={k})",
                    ha="center", va="bottom", fontsize=9)
        ax.set_ylim(0, max(vals) * 1.3 if max(vals) > 0 else 1)
    else:
        ax.text(0.5, 0.5, "No latency logged yet", ha="center", transform=ax.transAxes)
    ax.set_title("C · Mean Pipeline Stage Latency", fontweight="bold")
    ax.set_ylabel("Seconds")

    fig.suptitle("mRNA-VIP — Clinical Safety & Dosage Intelligence Dashboard", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi)
    return fig, save_path


if __name__ == "__main__":
    _, p = build_dashboard()
    print("Saved", p)
