"""
src/data.py — LHC Particle Track Simulation

Generates simulated 3D helical particle trajectories inside a cylindrical
detector modelled after the CMS/ATLAS inner trackers at CERN.

Physics Background:
  - Charged particles produced at the collision vertex move in helical paths
    due to the solenoidal magnetic field (B ~ 3.8 T at CMS).
  - The detector records 3D coordinate "hits" at discrete cylindrical layers.
  - The task is to determine which hits belong to the same particle (track).

Graph Representation:
  - Nodes  : detector hits, each carrying (x, y, z) coordinates.
  - Edges  : candidate connections between hits on adjacent detector layers.
  - Labels : 1 if both endpoints belong to the same particle track, 0 otherwise.
"""

import numpy as np
import torch
from dataclasses import dataclass
from typing import List, Tuple


# ── Detector geometry ─────────────────────────────────────────────────────────
N_LAYERS     = 8
LAYER_RADII  = np.linspace(5.0, 50.0, N_LAYERS)   # cm
NOISE_SIGMA  = 0.05                                 # hit smearing (cm)


@dataclass
class TrackEvent:
    node_features : np.ndarray   # (N_hits, 3)
    edge_index    : np.ndarray   # (2, N_edges)
    edge_labels   : np.ndarray   # (N_edges,)
    n_tracks      : int


# ── Helix parametrisation ─────────────────────────────────────────────────────
def _helix_hit(r, pt, phi0, dz_dr, z0):
    R_curv = pt / 0.3
    phi = phi0 + r / R_curv
    return np.array([r * np.cos(phi), r * np.sin(phi), z0 + dz_dr * r])


def simulate_event(n_tracks: int = 8, random_state=None) -> TrackEvent:
    rng = np.random.default_rng(random_state)

    all_hits, hit_track_id = [], []
    for tid in range(n_tracks):
        pt   = rng.uniform(1.0, 10.0)
        phi0 = rng.uniform(0, 2 * np.pi)
        dz   = rng.uniform(-0.5, 0.5)
        z0   = rng.uniform(-5.0, 5.0)
        for layer_idx, r in enumerate(LAYER_RADII):
            hit = _helix_hit(r, pt, phi0, dz, z0)
            hit += rng.normal(0, NOISE_SIGMA, size=3)
            all_hits.append(hit)
            hit_track_id.append(tid)

    node_features = np.array(all_hits,    dtype=np.float32)
    track_ids     = np.array(hit_track_id, dtype=np.int32)
    n_hits        = len(node_features)
    hit_layer     = np.arange(n_hits) % N_LAYERS

    senders, receivers, labels = [], [], []
    for layer in range(N_LAYERS - 1):
        hits_this = np.where(hit_layer == layer)[0]
        hits_next = np.where(hit_layer == layer + 1)[0]
        for i in hits_this:
            for j in hits_next:
                senders.append(i)
                receivers.append(j)
                labels.append(1 if track_ids[i] == track_ids[j] else 0)

    return TrackEvent(
        node_features = node_features,
        edge_index    = np.array([senders, receivers], dtype=np.int64),
        edge_labels   = np.array(labels, dtype=np.float32),
        n_tracks      = n_tracks,
    )


def generate_dataset(
    n_events: int = 500,
    n_tracks_per_event: int = 8,
    seed: int = 42,
) -> Tuple[List[TrackEvent], List[TrackEvent], List[TrackEvent]]:
    events = [
        simulate_event(n_tracks=n_tracks_per_event, random_state=seed + i)
        for i in range(n_events)
    ]
    n_train = int(0.70 * n_events)
    n_val   = int(0.15 * n_events)
    train_events = events[:n_train]
    val_events   = events[n_train: n_train + n_val]
    test_events  = events[n_train + n_val:]

    pos_frac = np.mean([e.edge_labels.mean() for e in train_events])
    print(f"[Data] Generated {n_events} events — "
          f"Train: {len(train_events)} | Val: {len(val_events)} | Test: {len(test_events)}")
    print(f"[Data] Avg hits/event: {n_tracks_per_event * N_LAYERS} | "
          f"True-edge fraction: {pos_frac:.3f}")
    return train_events, val_events, test_events


def event_to_tensors(event: TrackEvent, device: torch.device):
    return (
        torch.tensor(event.node_features, dtype=torch.float32, device=device),
        torch.tensor(event.edge_index,    dtype=torch.long,    device=device),
        torch.tensor(event.edge_labels,   dtype=torch.float32, device=device),
    )
