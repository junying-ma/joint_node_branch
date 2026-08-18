"""
Node Selection Policy (π_N).

π_N(n | S^N, z) scores open nodes using TD-JEPA latent predictions.

Scoring form (successor-feature interpretation):
    score(n) = F_N(S^N, n, z)^T · z

Or lightweight MLP head on top of F_N.

Because open-node sets can be large, the policy operates on a
filtered candidate set (top-K by bound + random exploration).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class NodePolicy(nn.Module):
    """
    Learned node selection policy conditioned on search intent z.

    Architecture:
    1. Per-node embedding: φ_N(S^N) + node-specific features
    2. Scoring: F_N-based or direct MLP head
    3. Output: logits over open-node candidates
    """

    def __init__(self,
                 emb_size: int = 64,
                 latent_dim: int = 32,
                 z_dim: int = 16,
                 use_successor_feature: bool = True):
        """
        Parameters
        ----------
        emb_size : int
            Embedding dimension from encoders.
        latent_dim : int
            Latent predictor output dimension.
        z_dim : int
            Search intent dimension.
        use_successor_feature : bool
            If True, score(n) = F_N(S^N, n, z)^T · z.
            If False, use direct MLP scoring.
        """
        super().__init__()
        self.emb_size = emb_size
        self.latent_dim = latent_dim
        self.z_dim = z_dim
        self.use_successor_feature = use_successor_feature

        # z projection for successor feature scoring
        self.z_to_latent = nn.Linear(z_dim, latent_dim)

        # Always create scoring_head as fallback
        self.scoring_head = nn.Sequential(
            nn.Linear(emb_size * 2, emb_size),
            nn.ReLU(),
            nn.Linear(emb_size, emb_size // 2),
            nn.ReLU(),
            nn.Linear(emb_size // 2, 1),
        )

    def score_nodes_sf(self,
                        F_N_values: torch.Tensor,  # (n_cands, latent_dim)
                        z: torch.Tensor,            # (z_dim,)
                        ) -> torch.Tensor:
        """
        Successor-feature scoring: score(n) = F_N(S^N, n, z)^T · proj(z).

        Parameters
        ----------
        F_N_values : (n_cands, latent_dim)
            F_N predictions for each candidate node.
        z : (z_dim,)
            Search intent vector.

        Returns
        -------
        scores : (n_cands,)
        """
        z_proj = self.z_to_latent(z)  # (latent_dim,)
        z_proj = z_proj.view(-1, 1)  # (latent_dim, 1)
        scores = (F_N_values @ z_proj).squeeze(-1)  # (n_cands,)
        return scores

    def score_nodes_direct(self,
                            phi_N: torch.Tensor,           # (emb_size,)
                            node_embeddings: torch.Tensor,  # (n_cands, emb_size)
                            ) -> torch.Tensor:
        """
        Direct MLP scoring (fallback to successor feature form).

        Parameters
        ----------
        phi_N : (emb_size,)
            Node state encoding.
        node_embeddings : (n_cands, emb_size)
            Per-candidate node embeddings.

        Returns
        -------
        scores : (n_cands,)
        """
        n_cands = node_embeddings.shape[0]
        phi_expanded = phi_N.unsqueeze(0).expand(n_cands, -1)
        combined = torch.cat([phi_expanded, node_embeddings], dim=-1)
        scores = self.scoring_head(combined).squeeze(-1)
        return scores

    def forward(self,
                phi_N: torch.Tensor,            # (batch_size, emb_size)
                node_embeddings: torch.Tensor,   # (total_cands, emb_size)
                n_cands_per_sample: list,        # list of ints
                F_N_values: torch.Tensor = None, # (total_cands, latent_dim), optional
                z: torch.Tensor = None,          # (batch_size, z_dim), optional
                ) -> torch.Tensor:
        """
        Score open-node candidates.

        Returns
        -------
        log_probs : (batch_size, max_cands)
            Log-probabilities over candidates (padded with -inf).
        """
        batch_size = phi_N.shape[0]
        max_cands = max(n_cands_per_sample)

        node_embeds_list = torch.split(node_embeddings, n_cands_per_sample)
        F_N_list = (torch.split(F_N_values, n_cands_per_sample)
                     if F_N_values is not None else [None] * batch_size)

        log_probs_list = []

        for i in range(batch_size):
            n_emb = node_embeds_list[i]  # (n_cands_i, emb_size)
            n_cands = n_emb.shape[0]
            if n_cands == 0:
                log_probs_list.append(
                    torch.full((max_cands,), -float('inf'),
                               device=phi_N.device))
                continue

            if self.use_successor_feature and F_N_list[i] is not None and z is not None:
                scores = self.score_nodes_sf(F_N_list[i], z[i])
            else:
                scores = self.score_nodes_direct(phi_N[i], n_emb)

            # Softmax to get probabilities
            log_probs = F.log_softmax(scores, dim=0)

            # Pad to max_cands
            if n_cands < max_cands:
                padded = torch.full((max_cands,), -float('inf'),
                                     device=phi_N.device)
                padded[:n_cands] = log_probs
                log_probs_list.append(padded)
            else:
                log_probs_list.append(log_probs)

        return torch.stack(log_probs_list, dim=0)

    def select_node(self,
                     phi_N: torch.Tensor,           # (emb_size,)
                     node_embeddings: torch.Tensor,  # (n_cands, emb_size)
                     F_N_values: torch.Tensor = None, # (n_cands, latent_dim)
                     z: torch.Tensor = None,          # (z_dim,)
                     greedy: bool = False,
                     ) -> int:
        """
        Select a node index (for inference in SCIP).

        Returns
        -------
        selected_idx : int
            Index into node_embeddings of the selected node.
        """
        n_cands = node_embeddings.shape[0]
        if n_cands == 0:
            return -1

        with torch.no_grad():
            if self.use_successor_feature and F_N_values is not None and z is not None:
                scores = self.score_nodes_sf(F_N_values, z)
            else:
                scores = self.score_nodes_direct(phi_N, node_embeddings)

            # Handle NaN/Inf scores (model not yet well-trained)
            if torch.isnan(scores).any() or torch.isinf(scores).any():
                return torch.randint(0, n_cands, (1,)).item()
            if greedy:
                return scores.argmax().item()
            else:
                probs = F.softmax(scores, dim=0)
                if torch.isnan(probs).any():
                    return torch.randint(0, n_cands, (1,)).item()
                return torch.multinomial(probs, 1).item()
