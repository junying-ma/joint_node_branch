"""
Dynamic Node State Encoder (φ_N).

Encodes the global B&B node-selection state S^N into a latent representation.
Combines:
- Static MILP embeddings (per-variable, per-constraint)
- Open-node frontier information
- Global bounds and search history
- Tree topology features
"""

import torch
import torch.nn as nn
import numpy as np


class SetTransformerPooling(nn.Module):
    """
    Lightweight set transformer for pooling open-node features.
    Uses multi-head attention to aggregate node-level features.
    """

    def __init__(self, dim: int, n_heads: int = 4):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.attention = nn.MultiheadAttention(
            dim, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.ReLU(),
            nn.Linear(dim * 4, dim),
        )
        self.norm2 = nn.LayerNorm(dim)

        # Learnable seed vector for pooling
        self.seed = nn.Parameter(torch.randn(1, 1, dim))

    def forward(self, x, mask=None):
        """
        Parameters
        ----------
        x : (batch_size, n_nodes, dim)
        mask : (batch_size, n_nodes), optional

        Returns
        -------
        pooled : (batch_size, dim)
        """
        batch_size = x.shape[0]
        seed = self.seed.expand(batch_size, -1, -1)

        # Attention with seed as query
        attn_mask = None
        if mask is not None:
            attn_mask = ~mask.bool()

        attn_out, _ = self.attention(seed, x, x, key_padding_mask=attn_mask)
        pooled = self.norm(seed + attn_out)
        pooled = self.norm2(pooled + self.ffn(pooled))
        return pooled.squeeze(1)


class NodeStateEncoder(nn.Module):
    """
    Encodes the global node-selection state S^N.

    Architecture:
    1. Open-node features: per-node embeddings (bound, depth, estimate, etc.)
       pooled via Set Transformer
    2. Global features: bounds, tree size, incumbent history via MLP
    3. Cross-attention with static MILP embeddings
    4. Output: φ_N(S^N) ∈ R^{emb_size}
    """

    def __init__(self,
                 emb_size: int = 64,
                 open_node_feats: int = 5,
                 global_feats: int = 8,
                 n_heads: int = 4):
        super().__init__()
        self.emb_size = emb_size

        # Open-node feature encoder (per node)
        self.node_feat_encoder = nn.Sequential(
            nn.Linear(open_node_feats, emb_size),
            nn.ReLU(),
            nn.Linear(emb_size, emb_size),
        )

        # Set transformer for open-node pooling
        self.node_pooler = SetTransformerPooling(emb_size, n_heads)

        # Global feature encoder
        self.global_encoder = nn.Sequential(
            nn.Linear(global_feats, emb_size),
            nn.ReLU(),
            nn.Linear(emb_size, emb_size),
        )

        # Cross-attention: global context attends to static MILP
        self.cross_attn = nn.MultiheadAttention(
            emb_size, n_heads, batch_first=True)

        # Fusion and output
        self.fusion = nn.Sequential(
            nn.Linear(emb_size * 3, emb_size * 2),
            nn.ReLU(),
            nn.Linear(emb_size * 2, emb_size),
        )

        self.norm = nn.LayerNorm(emb_size)

    def forward(self,
                # Static MILP embeddings (batched, total across samples)
                var_embeddings: torch.Tensor,     # (n_vars_total, emb_size)
                cons_embeddings: torch.Tensor,    # (n_cons_total, emb_size)
                # Per-sample sizes
                n_vars_per_sample: torch.Tensor,  # (batch_size,)
                n_cons_per_sample: torch.Tensor,  # (batch_size,)
                # Open-node frontier features
                open_nodes: torch.Tensor,          # (total_open, open_node_feats)
                n_open_per_sample: torch.Tensor,  # (batch_size,)
                # Global features: [lb, ub, n_nodes, n_open, depth, primal_hist, dual_hist, gap]
                global_features: torch.Tensor,    # (batch_size, global_feats)
                ) -> torch.Tensor:
        """
        Returns
        -------
        phi_N : (batch_size, emb_size)
            Latent representation of node selection state.
        """
        batch_size = n_vars_per_sample.shape[0]

        # 1. Encode open-node features
        node_feats = self.node_feat_encoder(open_nodes)  # (total_open, emb_size)

        # Pack into batch for set transformer
        node_feats_list = torch.split(node_feats, n_open_per_sample.tolist())
        n_open_max = max(n_open_per_sample).item()

        # Pad to max open nodes
        padded_nodes = torch.zeros(batch_size, n_open_max, self.emb_size,
                                    device=open_nodes.device)
        node_mask = torch.zeros(batch_size, n_open_max, device=open_nodes.device)
        for i, nf in enumerate(node_feats_list):
            n = nf.shape[0]
            if n > 0:
                padded_nodes[i, :n] = nf
                node_mask[i, :n] = 1.0

        # Pool open nodes
        pooled_nodes = self.node_pooler(padded_nodes, mask=node_mask)  # (B, emb_size)

        # 2. Encode global features
        global_ctx = self.global_encoder(global_features)  # (B, emb_size)

        # 3. Cross-attention: global context over static MILP
        # Pool static embeddings per sample
        var_split = torch.split(var_embeddings, n_vars_per_sample.tolist())
        milp_pooled = []
        for vs in var_split:
            milp_pooled.append(vs.mean(dim=0))
        milp_pooled = torch.stack(milp_pooled, dim=0)  # (B, emb_size)

        cross_out, _ = self.cross_attn(
            global_ctx.unsqueeze(1),
            milp_pooled.unsqueeze(1),
            milp_pooled.unsqueeze(1),
        )  # (B, 1, emb_size)

        # 4. Fusion
        fused = self.fusion(torch.cat([
            pooled_nodes,
            global_ctx,
            cross_out.squeeze(1),
        ], dim=-1))  # (B, emb_size)

        return self.norm(fused)

    def get_open_node_embeddings(self,
                                  open_nodes: torch.Tensor,
                                  ) -> torch.Tensor:
        """
        Get per-open-node embeddings for candidate scoring.

        Parameters
        ----------
        open_nodes : (n_open, open_node_feats)

        Returns
        -------
        embeddings : (n_open, emb_size)
        """
        return self.node_feat_encoder(open_nodes)
