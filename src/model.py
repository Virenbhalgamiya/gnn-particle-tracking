"""
src/model.py — Edge-Convolutional GNN for Particle Track Finding

Architecture (inspired by Exa.TrkX @ CERN):
  1. NODE ENCODER     : MLP (x,y,z) → 64-dim embedding per hit
  2. EDGE CONV x3     : message = MLP([h_i || h_j || h_i-h_j])
                        node update = h_i + mean(messages) → LayerNorm → ReLU
  3. EDGE CLASSIFIER  : MLP([h_i || h_j]) → sigmoid → score ∈ [0,1]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _mlp(in_dim, hidden_dim, out_dim, n_layers=2, dropout=0.0):
    layers, cur = [], in_dim
    for _ in range(n_layers - 1):
        layers += [nn.Linear(cur, hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
        cur = hidden_dim
    layers.append(nn.Linear(cur, out_dim))
    return nn.Sequential(*layers)


class EdgeConvLayer(nn.Module):
    def __init__(self, node_dim, hidden_dim):
        super().__init__()
        self.msg_net = _mlp(node_dim * 3, hidden_dim, node_dim, n_layers=2)
        self.norm    = nn.LayerNorm(node_dim)

    def forward(self, x, edge_index):
        src, dst = edge_index[0], edge_index[1]
        h_src = x[src]; h_dst = x[dst]
        msgs  = self.msg_net(torch.cat([h_src, h_dst, h_src - h_dst], dim=-1))

        agg = torch.zeros_like(x)
        cnt = torch.zeros(x.size(0), 1, device=x.device)
        agg.index_add_(0, dst, msgs)
        cnt.index_add_(0, dst, torch.ones(dst.size(0), 1, device=x.device))
        agg = agg / cnt.clamp(min=1)
        return F.relu(self.norm(x + agg))


class GNNTrackFinder(nn.Module):
    """
    Edge-level binary classifier: score ≈ 1 means two hits are on the same track.
    Input:
        x          : (N_hits, 3)     — (x, y, z) hit coordinates
        edge_index : (2, N_edges)    — candidate edge pairs
    Output:
        edge_scores : (N_edges,)     — P(true track edge)
    """
    def __init__(self, input_dim=3, hidden_dim=64, n_mp_layers=3, dropout=0.1):
        super().__init__()
        self.node_encoder   = _mlp(input_dim,     hidden_dim, hidden_dim, n_layers=2, dropout=dropout)
        self.mp_layers      = nn.ModuleList([EdgeConvLayer(hidden_dim, hidden_dim) for _ in range(n_mp_layers)])
        self.edge_classifier = _mlp(hidden_dim * 2, hidden_dim, 1, n_layers=3, dropout=dropout)

    def forward(self, x, edge_index):
        h = self.node_encoder(x)
        for mp in self.mp_layers:
            h = mp(h, edge_index)
        src, dst    = edge_index[0], edge_index[1]
        edge_feats  = torch.cat([h[src], h[dst]], dim=-1)
        return torch.sigmoid(self.edge_classifier(edge_feats).squeeze(-1))


def get_model(hidden_dim=64, n_mp_layers=3):
    return GNNTrackFinder(input_dim=3, hidden_dim=hidden_dim,
                          n_mp_layers=n_mp_layers, dropout=0.1)
