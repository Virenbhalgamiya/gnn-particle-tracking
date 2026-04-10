"""
run_pipeline.py — One-command orchestrator for GNN Particle Track Segmentation.

Run:
    python run_pipeline.py
"""

import torch
import time

from src.data   import generate_dataset
from src.model  import get_model
from src.train  import run_training
from src.report import evaluate_and_report


def main():
    start  = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  ⚛️  GNN Particle Track Segmentation Pipeline")
    print(f"  Device : {device}")
    print(f"{'='*60}\n")

    print("[1/3] Simulating LHC collision events...")
    train_events, val_events, test_events = generate_dataset(
        n_events=500, n_tracks_per_event=8, seed=42
    )

    print("\n[2/3] Training Edge-Convolutional GNN...")
    model   = get_model(hidden_dim=64, n_mp_layers=3)
    history = run_training(
        model, train_events, val_events,
        n_epochs=30, lr=3e-4, device=device, patience=8
    )

    print("\n[3/3] Evaluating on test set & generating reports...")
    metrics = evaluate_and_report(model, test_events, history, save_dir="assets")

    elapsed = time.time() - start
    print(f"\n{'='*60}")
    print(f"  Pipeline complete in {elapsed:.1f}s")
    print(f"  ROC AUC : {metrics['roc_auc']:.4f}")
    print(f"  F1 Score: {metrics['f1']:.4f}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
