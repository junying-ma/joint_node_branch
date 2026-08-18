"""
Dynamic Branch State Encoder (φ_B).

Encodes the post-LP branch state S^B into a latent representation.
Combines:
- Static MILP embeddings of the selected node's context
- LP solution features (objective, fractional values)
- Branching candidate variable features
- Pseudocost and reduced cost information
- Node-local bound and incumbent context
"""

import torch
import torch.nn as nn


class BranchStateEncoder(nn.Module):
    """
    Encodes the post-LP branching state S^B.

    Architecture:
    1. Per-candidate variable encoding: concatenates static embedding,
       LP features, pseudocost, node context
    2. Candidate set pooling (mean + max)
    3. LP global features (objective, iterations, incumbent)
    4. Output: φ_B(S^B) ∈ R^{emb_size}
    """

    def __init__(self,
                 emb_size: int = 64,
                 candidate_feats: int = 10,
                 lp_global_feats: int = 4):
        super().__init__()
        self.emb_size = emb_size

        # Per-candidate feature encoder
        # Input: candidate_feats + emb_size (static embedding)
        self.candidate_encoder = nn.Sequential(
            nn.Linear(candidate_feats + emb_size, emb_size),
            nn.ReLU(),
            nn.Linear(emb_size, emb_size),
        )

        # Candidate set pooling
        self.candidate_attn = nn.MultiheadAttention(
            emb_size, num_heads=4, batch_first=True)

        # LP global features: [lp_obj, lp_iters, incumbent, node_bound]
        self.lp_encoder = nn.Sequential(
            nn.Linear(lp_global_feats, emb_size),
            nn.ReLU(),
            nn.Linear(emb_size, emb_size),
        )

        # Node context encoder
        self.node_context_encoder = nn.Sequential(
            nn.Linear(3, emb_size),  # [depth, lower_bound, estimate]
            nn.ReLU(),
            nn.Linear(emb_size, emb_size),
        )

        # Fusion
        self.fusion = nn.Sequential(
            nn.Linear(emb_size * 3, emb_size * 2),
            nn.ReLU(),
            nn.Linear(emb_size * 2, emb_size),
        )
        self.norm = nn.LayerNorm(emb_size)

        # Per-variable head: produces embeddings for each candidate
        self.variable_head = nn.Sequential(
            nn.Linear(emb_size, emb_size),
            nn.ReLU(),
            nn.Linear(emb_size, emb_size),
        )

    def forward(self,
                # Static MILP embeddings
                var_embeddings: torch.Tensor,      # (n_vars_total, emb_size)
                # Per-sample sizes
                n_vars_per_sample: torch.Tensor,   # (batch_size,)
                # Candidate info
                candidate_indices: torch.Tensor,   # (total_cands,)  global indices
                candidate_features: torch.Tensor,  # (total_cands, candidate_feats)
                n_cands_per_sample: torch.Tensor,  # (batch_size,)
                # LP global features
                lp_features: torch.Tensor,         # (batch_size, lp_global_feats)
                # Node context
                node_context: torch.Tensor,        # (batch_size, 3)
                ) -> torch.Tensor:
        """
        Returns
        -------
        phi_B : (batch_size, emb_size)
            Latent representation of branch state.
        """
        batch_size = n_vars_per_sample.shape[0]

        # Split static var embeddings and candidate indices per sample
        var_split = list(torch.split(var_embeddings, n_vars_per_sample.tolist()))
        cands_split = list(torch.split(candidate_indices, n_cands_per_sample.tolist()))
        cand_feats_split = list(torch.split(candidate_features, n_cands_per_sample.tolist()))

        # Per-sample pooled representations and candidate embeddings
        pooled_list = []
        all_cand_embeds = []

        # Build per-sample cumulative var index offsets
        var_offsets = torch.cat([
            torch.zeros(1, dtype=torch.long, device=n_vars_per_sample.device),
            torch.cumsum(n_vars_per_sample, dim=0)[:-1]
        ])

        for i in range(batch_size):
            # Get static embeddings for candidates in this sample
            # Adjust indices to be local
            cands_local = cands_split[i] - var_offsets[i]
            cands_local = torch.clamp(cands_local, 0, var_split[i].shape[0] - 1)

            cand_static_emb = var_split[i][cands_local]  # (n_cands, emb_size)
            cand_feats = cand_feats_split[i]               # (n_cands, candidate_feats)

            # Concatenate static + dynamic features per candidate
            cand_combined = torch.cat([cand_static_emb, cand_feats], dim=-1)
            cand_encoded = self.candidate_encoder(cand_combined)  # (n_cands, emb_size)

            # Pool candidates (mean + attention)
            if cand_encoded.shape[0] > 0:
                # Simple mean pooling for efficiency
                cand_pooled = cand_encoded.mean(dim=0)
            else:
                cand_pooled = torch.zeros(self.emb_size, device=var_embeddings.device)

            pooled_list.append(cand_pooled)
            all_cand_embeds.append(cand_encoded)

        candidate_pooled = torch.stack(pooled_list, dim=0)  # (B, emb_size)

        # LP global encoding
        lp_encoded = self.lp_encoder(lp_features)  # (B, emb_size)

        # Node context encoding
        node_encoded = self.node_context_encoder(node_context)  # (B, emb_size)

        # Fusion
        fused = self.fusion(torch.cat([
            candidate_pooled,
            lp_encoded,
            node_encoded,
        ], dim=-1))

        return self.norm(fused)

    def get_candidate_embeddings(self,
                                  var_embeddings: torch.Tensor,
                                  candidate_indices: torch.Tensor,
                                  candidate_features: torch.Tensor,
                                  ) -> torch.Tensor:
        """
        Get per-candidate variable embeddings for branching scoring.

        Parameters
        ----------
        var_embeddings : (n_vars, emb_size)
            Static variable embeddings for this instance.
        candidate_indices : (n_cands,)
            Indices of candidate variables (local to this instance).
        candidate_features : (n_cands, candidate_feats)
            Dynamic candidate features.

        Returns
        -------
        candidate_embeddings : (n_cands, emb_size)
        """
        cand_static_emb = var_embeddings[candidate_indices]
        cand_combined = torch.cat([cand_static_emb, candidate_features], dim=-1)
        cand_encoded = self.candidate_encoder(cand_combined)
        return self.variable_head(cand_encoded)
