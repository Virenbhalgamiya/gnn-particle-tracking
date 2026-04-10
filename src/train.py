"""
src/train.py — Training & Validation Engine
"""

import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import roc_auc_score

from .data  import TrackEvent, event_to_tensors
from .model import GNNTrackFinder


def weighted_bce_loss(scores, labels):
    n_pos = labels.sum().clamp(min=1)
    n_neg = (1 - labels).sum().clamp(min=1)
    pos_weight = (n_neg / n_pos).detach()
    return nn.functional.binary_cross_entropy(
        scores, labels,
        weight=(labels * pos_weight + (1 - labels))
    )


def train_one_epoch(model, events, optimiser, device):
    model.train()
    total_loss = 0.0
    for event in events:
        x, edge_index, edge_label = event_to_tensors(event, device)
        optimiser.zero_grad()
        loss = weighted_bce_loss(model(x, edge_index), edge_label)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        total_loss += loss.item()
    return total_loss / len(events)


@torch.no_grad()
def evaluate(model, events, device):
    model.eval()
    total_loss = 0.0
    all_scores, all_labels = [], []
    for event in events:
        x, edge_index, edge_label = event_to_tensors(event, device)
        scores = model(x, edge_index)
        total_loss += weighted_bce_loss(scores, edge_label).item()
        all_scores.append(scores.cpu().numpy())
        all_labels.append(edge_label.cpu().numpy())
    auc = roc_auc_score(np.concatenate(all_labels), np.concatenate(all_scores))
    return total_loss / len(events), auc


def run_training(model, train_events, val_events,
                 n_epochs=30, lr=3e-4, device=torch.device("cpu"), patience=8):
    model.to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=n_epochs, eta_min=1e-5)

    best_auc, best_state, no_improve = 0.0, None, 0
    history = []

    print("\n" + "="*60)
    print("  GNN PARTICLE TRACK FINDING — TRAINING")
    print("="*60)

    for epoch in range(1, n_epochs + 1):
        train_loss          = train_one_epoch(model, train_events, optimiser, device)
        val_loss, val_auc   = evaluate(model, val_events, device)
        scheduler.step()

        history.append({"epoch": epoch, "train_loss": train_loss,
                         "val_loss": val_loss, "val_auc": val_auc})
        print(f"  Epoch {epoch:>3}/{n_epochs} | Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val AUC: {val_auc:.4f}")

        if val_auc > best_auc:
            best_auc   = val_auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"\n  [Early Stop] No improvement for {patience} epochs.")
                break

    if best_state:
        model.load_state_dict(best_state)
        torch.save(best_state, "best_gnn_model.pth")
        print(f"\n  ✅ Best Val AUC: {best_auc:.4f} — saved to best_gnn_model.pth")

    return history
