#!/usr/bin/env python3
"""
GCNN Strong Branching Imitation (Gasse et al. 2019 baseline).

Trains a bipartite GNN to imitate strong branching decisions.
Uses standard cross-entropy loss on (state, SB choice) pairs.

Reference:
  Gasse, M. et al. (2019). Exact Combinatorial Optimization with
  Graph Convolutional Neural Networks. NeurIPS 2019.

This is the standard literature baseline for Learning-to-Branch.
"""

import os, sys, time, argparse, pickle, gzip
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.encoders.static_milp_encoder import StaticMILPEncoder


class SBImitationDataset(Dataset):
    """Dataset for GCNN SB imitation from IL-labeled trajectories."""

    def __init__(self, trajectory_dirs, max_samples=None):
        self.samples = []

        if isinstance(trajectory_dirs, str):
            trajectory_dirs = [trajectory_dirs]

        for traj_dir in trajectory_dirs:
            if not os.path.isdir(traj_dir):
                continue
            files = sorted([f for f in os.listdir(traj_dir)
                            if f.endswith('.pkl.gz')])
            for fname in files:
                fpath = os.path.join(traj_dir, fname)
                try:
                    with gzip.open(fpath, 'rb') as f:
                        traj = pickle.load(f)
                    static = traj['static']
                    for trans in traj['transitions']:
                        if 'expert_variable_idx' not in trans:
                            continue
                        self.samples.append({
                            'cons_feats': static['cons_feats'],
                            'edge_idx': static['edge_idx'],
                            'edge_feats': static['edge_feats'],
                            'var_feats': static['var_feats'],
                            'candidate_indices': trans['candidate_indices'],
                            'expert_variable_idx': int(trans['expert_variable_idx']),
                            'n_cands': len(trans['candidate_indices']),
                        })
                except Exception:
                    continue
                if max_samples and len(self.samples) >= max_samples:
                    break
            if max_samples and len(self.samples) >= max_samples:
                break

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return (torch.from_numpy(s['cons_feats']).float(),
                torch.from_numpy(s['edge_idx']).long(),
                torch.from_numpy(s['edge_feats']).float(),
                torch.from_numpy(s['var_feats']).float(),
                torch.from_numpy(s['candidate_indices']).long(),
                s['expert_variable_idx'],
                s['n_cands'])


def collate_sb(batch):
    n_cons_cum = np.cumsum([0] + [b[0].shape[0] for b in batch])
    n_vars_cum = np.cumsum([0] + [b[3].shape[0] for b in batch])

    cons = torch.cat([b[0] for b in batch], dim=0)
    var = torch.cat([b[3] for b in batch], dim=0)
    edge_idx_list, edge_feat_list = [], []
    for i, b in enumerate(batch):
        ei = b[1].clone()
        ei[0] += n_cons_cum[i]
        ei[1] += n_vars_cum[i]
        edge_idx_list.append(ei)
        edge_feat_list.append(b[2])
    edge_idx = torch.cat(edge_idx_list, dim=1)
    edge_feat = torch.cat(edge_feat_list, dim=0)

    cand_list = []
    for i, b in enumerate(batch):
        ci = b[4].clone() + n_vars_cum[i]
        cand_list.append(ci)
    cands = torch.cat(cand_list, dim=0)

    n_cands_per = torch.tensor([b[6] for b in batch], dtype=torch.long)
    expert = torch.tensor([b[5] for b in batch], dtype=torch.long)
    n_cons_per = torch.tensor([b[0].shape[0] for b in batch], dtype=torch.long)
    n_vars_per = torch.tensor([b[3].shape[0] for b in batch], dtype=torch.long)

    return cons, edge_idx, edge_feat, var, cands, n_cands_per, expert, n_cons_per, n_vars_per


class GCNNPolicy(nn.Module):
    """Bipartite GNN policy for branching (Gasse et al. 2019 style)."""

    def __init__(self, emb_size=64):
        super().__init__()
        self.emb_size = emb_size
        self.encoder = StaticMILPEncoder(emb_size=emb_size)
        self.output = nn.Sequential(
            nn.Linear(emb_size, emb_size),
            nn.ReLU(),
            nn.Linear(emb_size, 1, bias=False),
        )

    def forward(self, cons, eidx, efeat, vfeat, cands, n_cands_per, n_cons, n_vars):
        n_cons_total = n_cons.sum().item()
        n_vars_total = n_vars.sum().item()

        var_emb, _ = self.encoder(cons, eidx, efeat, vfeat,
                                   n_cons_total, n_vars_total)

        # Score each candidate
        cand_scores = self.output(var_emb[cands]).squeeze(-1)

        # Pad to max candidates per sample
        max_c = n_cands_per.max().item()
        B = len(n_vars)
        padded = torch.full((B, max_c), -1e8, device=cand_scores.device)
        cs = torch.split(cand_scores, n_cands_per.tolist())
        for i, c in enumerate(cs):
            padded[i, :len(c)] = c
        return padded


def train_gcnn(model, dataloader, optimizer, device, epochs):
    ce = nn.CrossEntropyLoss()
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, n_batches = 0.0, 0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
        for batch in pbar:
            cons, eidx, efeat, vfeat, cands, n_cands, expert, n_cons, n_vars = [
                b.to(device) for b in batch]

            logits = model(cons, eidx, efeat, vfeat, cands,
                            n_cands, n_cons, n_vars)
            loss = ce(logits, expert)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1
            pbar.set_postfix({'loss': f'{loss.item():.3f}'})

        avg_loss = total_loss / max(1, n_batches)
        history.append(avg_loss)

        # Accuracy every 5 epochs
        if epoch % 5 == 0:
            acc1, acc3 = evaluate_gcnn(model, dataloader, device)
            print(f"  Epoch {epoch:3d}: loss={avg_loss:.4f}  "
                  f"Acc@1={acc1:.1%}  Acc@3={acc3:.1%}")
        else:
            print(f"  Epoch {epoch:3d}: loss={avg_loss:.4f}")

    return history


@torch.no_grad()
def evaluate_gcnn(model, dataloader, device):
    model.eval()
    acc1, acc3, total = 0, 0, 0
    for batch in dataloader:
        cons, eidx, efeat, vfeat, cands, n_cands, expert, n_cons, n_vars = [
            b.to(device) for b in batch]
        logits = model(cons, eidx, efeat, vfeat, cands,
                        n_cands, n_cons, n_vars)
        for i in range(len(n_vars)):
            l = logits[i, :n_cands[i].item()]
            e = expert[i].item()
            _, top3 = l.topk(min(3, len(l)))
            if l.argmax().item() == e:
                acc1 += 1
            if e in top3.tolist():
                acc3 += 1
            total += 1
    return acc1 / total, acc3 / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trajectory-dirs', nargs='+', required=True)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--emb-size', type=int, default=64)
    parser.add_argument('--device', type=str, default='cuda:0',
                        help='Device (auto-fallback to CPU if CUDA unavailable)')
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--max-samples', type=int, default=500)
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f"GCNN SB Imitation Baseline")
    print(f"  Device: {device}")
    print(f"  Trajectories: {args.trajectory_dirs}")

    dataset = SBImitationDataset(args.trajectory_dirs, args.max_samples)
    dataloader = DataLoader(dataset, batch_size=args.batch_size,
                             shuffle=True, collate_fn=collate_sb)
    print(f"  Samples: {len(dataset)}")

    model = GCNNPolicy(emb_size=args.emb_size).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    history = train_gcnn(model, dataloader, optimizer, device, args.epochs)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    torch.save({
        'args': vars(args),
        'history': history,
        'model_state': model.state_dict(),
    }, args.output)
    print(f"\nGCNN SB baseline saved to {args.output}")


if __name__ == '__main__':
    main()
