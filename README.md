<p align="center">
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
| **ROC AUC** | **0.9936** | Area under the ROC curve |
| **Average Precision** | **0.9492** | Area under Precision-Recall curve |
| **Precision @ threshold** | **0.8718** | Fraction of predicted edges that are real tracks |
| **Recall @ threshold** | **0.9193** | Fraction of true track edges correctly found |
| **F1 Score** | **0.8949** | Harmonic mean of Precision & Recall |
| **Optimal Threshold** | **0.8978** | Score cutoff maximising F1 |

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
