"""
src/report.py — Evaluation, Visualisation & README Generator
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
)
import torch

from .data  import TrackEvent, event_to_tensors, LAYER_RADII
from .model import GNNTrackFinder


@torch.no_grad()
def _collect(model, events, device):
    model.eval()
    all_scores, all_labels = [], []
    for event in events:
        x, edge_index, edge_label = event_to_tensors(event, device)
        all_scores.append(model(x, edge_index).cpu().numpy())
        all_labels.append(edge_label.cpu().numpy())
    return np.concatenate(all_scores), np.concatenate(all_labels)


def _plot_roc(fpr, tpr, roc_auc, save_dir):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color="#6366f1", lw=2.5, label=f"GNN Edge Classifier  (AUC = {roc_auc:.4f})")
    ax.plot([0,1],[0,1],"k--",lw=1.2,alpha=0.5)
    ax.fill_between(fpr, tpr, alpha=0.15, color="#6366f1")
    ax.set_xlim([0,1]); ax.set_ylim([0,1.02])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate",  fontsize=12)
    ax.set_title("ROC Curve — GNN Track Finding", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11); ax.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{save_dir}/roc_curve.png", dpi=150); plt.close(fig)


def _plot_loss_curve(history, save_dir):
    epochs     = [h["epoch"]      for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss   = [h["val_loss"]   for h in history]
    val_auc    = [h["val_auc"]    for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.plot(epochs, train_loss, label="Train Loss", color="#f59e0b", lw=2)
    ax1.plot(epochs, val_loss,   label="Val Loss",   color="#6366f1", lw=2)
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Weighted BCE Loss")
    ax1.set_title("Training / Validation Loss", fontweight="bold")
    ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, val_auc, color="#10b981", lw=2.5, label="Val AUC")
    ax2.axhline(y=max(val_auc), color="#ef4444", linestyle="--", alpha=0.7,
                label=f"Peak {max(val_auc):.4f}")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("ROC AUC")
    ax2.set_title("Validation AUC over Training", fontweight="bold")
    ax2.legend(); ax2.grid(True, alpha=0.3)

    fig.tight_layout(); fig.savefig(f"{save_dir}/loss_curve.png", dpi=150); plt.close(fig)


def _plot_tracks(event, scores_np, threshold, save_dir):
    x   = event.node_features
    ei  = event.edge_index
    labs = event.edge_labels
    preds = (scores_np > threshold).astype(np.float32)

    fig = plt.figure(figsize=(11, 8))
    ax  = fig.add_subplot(111, projection="3d")

    theta = np.linspace(0, 2 * np.pi, 60)
    for r in LAYER_RADII:
        ax.plot(r*np.cos(theta), r*np.sin(theta), np.zeros_like(theta),
                color="lightgray", lw=0.5, alpha=0.4)

    ax.scatter(x[:,0], x[:,1], x[:,2], s=18, c="#6366f1", alpha=0.8, zorder=3)

    tp = fp = fn = 0
    for k in range(ei.shape[1]):
        i, j = ei[0,k], ei[1,k]
        if preds[k] == 1:
            color = "#10b981" if labs[k] == 1 else "#ef4444"
            ax.plot([x[i,0],x[j,0]], [x[i,1],x[j,1]], [x[i,2],x[j,2]],
                    color=color, lw=1.2, alpha=0.75)
            tp += int(labs[k]==1 and preds[k]==1)
            fp += int(labs[k]==0 and preds[k]==1)
        elif labs[k] == 1:
            fn += 1

    ax.set_xlabel("X (cm)"); ax.set_ylabel("Y (cm)"); ax.set_zlabel("Z (cm)")
    ax.set_title(f"GNN Particle Track Reconstruction\n"
                 f"TP={tp}  FP={fp}  FN={fn}  |  Threshold={threshold:.2f}",
                 fontsize=12, fontweight="bold")

    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([0],[0], color="#10b981", lw=2, label="True Track Edge (TP)"),
        Line2D([0],[0], color="#ef4444", lw=2, label="False Edge (FP)"),
        Line2D([0],[0], marker="o", color="w", markerfacecolor="#6366f1",
               markersize=8, label="Detector Hit"),
    ], loc="upper left", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{save_dir}/track_visualisation.png", dpi=150); plt.close(fig)


def _write_readme(metrics, save_dir):
    readme = f"""<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/GNN-Edge_Convolution-6366f1?style=flat-square"/>
  <img src="https://img.shields.io/badge/Physics-Particle_Tracking-10b981?style=flat-square"/>
  <img src="https://img.shields.io/badge/CERN-Inspired-e11d48?style=flat-square"/>
</p>

<h1 align="center">⚛️ GNN Particle Track Segmentation</h1>

<p align="center">
  <strong>A Graph Neural Network pipeline for reconstructing 3D particle trajectories
  from raw detector hits — inspired by the Exa.TrkX project at CERN.</strong><br><br>
  <em>In collaboration with <a href="https://github.com/Hiral373">@Hiral373</a></em>
</p>

---

## 🎯 Overview

At the Large Hadron Collider (LHC), thousands of charged particles are produced every 25 ns. Each particle leaves a discrete trail of 3D spatial **hits** in the surrounding silicon tracker layers as it curves through the 3.8 T solenoidal magnetic field.

**Track Reconstruction** — linking hits that belong to the same physical particle — is the critical first step of any physics analysis at CERN. This project implements an **Edge-Convolutional GNN** that:
1. Converts each collision event into a graph (hits = nodes, candidate connections = edges)
2. Runs **3 rounds of learnable message-passing** to propagate local geometry information
3. Scores every edge as a *true track segment* or *combinatorial background*

---

## 🏗️ Architecture

<p align="center">
  <img src="assets/architecture.png" alt="GNN Architecture" width="800"/>
</p>

| Component | Detail |
|-----------|--------|
| **Node Encoder** | 2-layer MLP: (x,y,z) → 64-dim latent embedding per hit |
| **Message Passing** | 3 × EdgeConvLayer — MLP on `[h_i ‖ h_j ‖ h_i−h_j]` |
| **Aggregation** | Mean pooling of incoming messages (residual + LayerNorm) |
| **Edge Classifier** | 3-layer MLP on concatenated endpoint embeddings → sigmoid |
| **Loss** | Weighted Binary Cross-Entropy (auto-balanced for true edge minority) |
| **Optimiser** | AdamW + Cosine Annealing LR schedule |

---

## 📊 Live Evaluation Results

> Results generated automatically by `python run_pipeline.py`

| Metric | Score | Description |
|--------|-------|-------------|
| **ROC AUC** | **{metrics['roc_auc']:.4f}** | Area under the ROC curve |
| **Average Precision** | **{metrics['avg_precision']:.4f}** | Area under Precision-Recall curve |
| **Precision @ threshold** | **{metrics['precision']:.4f}** | Fraction of predicted edges that are real tracks |
| **Recall @ threshold** | **{metrics['recall']:.4f}** | Fraction of true track edges correctly found |
| **F1 Score** | **{metrics['f1']:.4f}** | Harmonic mean of Precision & Recall |
| **Optimal Threshold** | **{metrics['threshold']:.4f}** | Score cutoff maximising F1 |

### Training Curves & ROC

<p align="center">
  <img src="assets/loss_curve.png" alt="Loss Curve" width="48%"/>
  <img src="assets/roc_curve.png"  alt="ROC Curve"  width="48%"/>
</p>

### 3D Track Visualisation

<p align="center">
  <img src="assets/track_visualisation.png" alt="3D Track Visualisation" width="700"/>
</p>

- 🟢 **Green lines** — True track segments correctly identified (True Positives)
- 🔴 **Red lines** — Incorrectly predicted connections (False Positives)
- 🟣 **Purple dots** — Raw 3D detector hits

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt
python run_pipeline.py
```

The pipeline automatically:
1. Simulates `500` LHC-style collision events with helical particle trajectories
2. Builds detector hit graphs (nodes = hits, edges = candidate track segments)
3. Trains the Edge-Convolutional GNN for up to 30 epochs with early stopping
4. Evaluates on held-out test set and produces all plots
5. Overwrites this `README.md` with live metrics

---

## 📁 Project Structure

```
gnn-particle-tracking/
├── src/
│   ├── data.py       # LHC collision simulation & graph construction
│   ├── model.py      # Edge-Convolutional GNN (pure PyTorch)
│   ├── train.py      # Training loop, weighted loss, early stopping
│   └── report.py     # Evaluation, 3D visualisation, README generator
├── assets/
│   ├── architecture.png
│   ├── roc_curve.png
│   ├── loss_curve.png
│   └── track_visualisation.png
├── run_pipeline.py
├── requirements.txt
└── README.md
```

---

## 🔬 Physics Background

| Concept | Relevance |
|---------|-----------|
| **Helical Trajectories** | Charged particles curve in the solenoidal B-field; radius encodes transverse momentum |
| **Hit Combinatorics** | With 8 simultaneous tracks, false edge candidates grow quadratically — class imbalance is severe |
| **Edge Classification** | The GNN replaces classical Kalman Filter seeding with a learned, parallelisable approach |
| **Exa.TrkX (CERN)** | This architecture is inspired by the CERN-founded initiative targeting GPU-accelerated tracking for the HL-LHC era |

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

<p align="center">Built for the next generation of intelligent particle physics reconstruction</p>
"""
    with open("README.md", "w", encoding="utf-8") as f:
        f.write(readme)


def evaluate_and_report(model, test_events, history, save_dir="assets"):
    os.makedirs(save_dir, exist_ok=True)
    device = next(model.parameters()).device

    scores, labels = _collect(model, test_events, device)
    fpr, tpr, _    = roc_curve(labels, scores)
    roc_auc        = auc(fpr, tpr)
    avg_prec       = average_precision_score(labels, scores)

    prec, rec, thresholds = precision_recall_curve(labels, scores)
    f1     = 2 * prec * rec / (prec + rec + 1e-8)
    best   = f1.argmax()
    metrics = {
        "roc_auc":       roc_auc,
        "avg_precision": avg_prec,
        "precision":     float(prec[best]),
        "recall":        float(rec[best]),
        "f1":            float(f1[best]),
        "threshold":     float(thresholds[best]),
    }

    print("\n" + "="*55)
    print("  ⚛️  GNN TRACK FINDING — EVALUATION RESULTS")
    print("="*55)
    for k, v in metrics.items():
        print(f"  {k:<18} : {v:.4f}")
    print("="*55 + "\n")

    _plot_roc(fpr, tpr, roc_auc, save_dir)
    _plot_loss_curve(history, save_dir)

    # Visualise first test event
    ev = test_events[0]
    ev_x, ev_ei, _ = event_to_tensors(ev, device)
    with torch.no_grad():
        ev_scores = model(ev_x, ev_ei).cpu().numpy()
    _plot_tracks(ev, ev_scores, metrics["threshold"], save_dir)

    _write_readme(metrics, save_dir)

    print(f"  ✅ roc_curve.png          → {save_dir}/")
    print(f"  ✅ loss_curve.png         → {save_dir}/")
    print(f"  ✅ track_visualisation.png→ {save_dir}/")
    print(f"  ✅ README.md updated with live metrics\n")
    return metrics
