"""
Branching Policy (π_B).

π_B(v | S^B, z) scores fractional branching candidates using
TD-JEPA latent predictions.

The branching policy evaluates each candidate variable according to
its long-term effect on future B&B search (via F_B), rather than
only local strong-branching gain.

Scoring form (successor-feature interpretation):
    score(v) = F_B(S^B, v, z)^T · z
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BranchPolicy(nn.Module):
    """
    Learned branching policy conditioned on search intent z.

    Architecture:
    1. Per-candidate variable embedding from BranchStateEncoder
    2. Scoring: F_B-based or direct MLP head
    3. Output: logits over candidate branching variables
    """

    def __init__(self,
                 emb_size: int = 64,
                 latent_dim: int = 32,
                 z_dim: int = 16,
                 use_successor_feature: bool = True):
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

    def score_variables_sf(self,
                            F_B_values: torch.Tensor,  # (n_cands, latent_dim)
                            z: torch.Tensor,            # (z_dim,)
                            ) -> torch.Tensor:
        """
        Successor-feature scoring: score(v) = F_B(S^B, v, z)^T · proj(z).
        """
        z_proj = self.z_to_latent(z)  # (latent_dim,)
        z_proj = z_proj.view(-1, 1)
        scores = (F_B_values @ z_proj).squeeze(-1)
        return scores

    def score_variables_direct(self,
                                phi_B: torch.Tensor,           # (emb_size,)
                                var_embeddings: torch.Tensor,  # (n_cands, emb_size)
                                ) -> torch.Tensor:
        """
        Direct MLP scoring.
        """
        n_cands = var_embeddings.shape[0]
        phi_expanded = phi_B.unsqueeze(0).expand(n_cands, -1)
        combined = torch.cat([phi_expanded, var_embeddings], dim=-1)
        return self.scoring_head(combined).squeeze(-1)

    def forward(self,
                phi_B: torch.Tensor,             # (batch_size, emb_size)
                var_embeddings: torch.Tensor,     # (total_cands, emb_size)
                n_cands_per_sample: list,         # list of ints
                F_B_values: torch.Tensor = None,  # (total_cands, latent_dim)
                z: torch.Tensor = None,           # (batch_size, z_dim)
                ) -> torch.Tensor:
        """
        Score branching candidates.

        Returns
        -------
        log_probs : (batch_size, max_cands)
            Log-probabilities over candidates (padded with -inf).
        """
        batch_size = phi_B.shape[0]
        max_cands = max(n_cands_per_sample)

        var_embeds_list = torch.split(var_embeddings, n_cands_per_sample)
        F_B_list = (torch.split(F_B_values, n_cands_per_sample)
                     if F_B_values is not None else [None] * batch_size)

        log_probs_list = []

        for i in range(batch_size):
            v_emb = var_embeds_list[i]
            n_cands = v_emb.shape[0]
            if n_cands == 0:
                log_probs_list.append(
                    torch.full((max_cands,), -float('inf'),
                               device=phi_B.device))
                continue

            if self.use_successor_feature and F_B_list[i] is not None and z is not None:
                scores = self.score_variables_sf(F_B_list[i], z[i])
            else:
                scores = self.score_variables_direct(phi_B[i], v_emb)

            log_probs = F.log_softmax(scores, dim=0)

            if n_cands < max_cands:
                padded = torch.full((max_cands,), -float('inf'),
                                     device=phi_B.device)
                padded[:n_cands] = log_probs
                log_probs_list.append(padded)
            else:
                log_probs_list.append(log_probs)

        return torch.stack(log_probs_list, dim=0)

    def select_variable(self,
                         phi_B: torch.Tensor,           # (emb_size,)
                         var_embeddings: torch.Tensor,   # (n_cands, emb_size)
                         F_B_values: torch.Tensor = None, # (n_cands, latent_dim)
                         z: torch.Tensor = None,          # (z_dim,)
                         greedy: bool = False,
                         ) -> int:
        """
        Select a branching variable (for inference in SCIP).

        Returns
        -------
        selected_idx : int
            Index into var_embeddings of the selected variable.
        """
        n_cands = var_embeddings.shape[0]
        if n_cands == 0:
            return -1

        with torch.no_grad():
            scores = self.score_variables(
                phi_B, var_embeddings, F_B_values=F_B_values, z=z)

            if torch.isnan(scores).any() or torch.isinf(scores).any():
                return torch.randint(0, n_cands, (1,)).item()
            if greedy:
                return scores.argmax().item()
            else:
                probs = F.softmax(scores, dim=0)
                if torch.isnan(probs).any():
                    return torch.randint(0, n_cands, (1,)).item()
                return torch.multinomial(probs, 1).item()

    def score_variables(self, phi_B, var_embeddings, F_B_values=None, z=None):
        """Return unnormalized candidate scores for deployment decisions."""
        if self.use_successor_feature and F_B_values is not None and z is not None:
            return self.score_variables_sf(F_B_values, z)
        return self.score_variables_direct(phi_B, var_embeddings)


class ImitationBranchingLoss(nn.Module):
    """
    Imitation learning loss for warm-starting the branching policy.

    L_IL = CrossEntropy(π_B(S^B), v_expert)
    where v_expert is the strong branching choice.
    """

    def __init__(self):
        super().__init__()
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self,
                branch_log_probs: torch.Tensor,  # (B, max_cands)
                expert_choice: torch.Tensor,      # (B,)  index into candidates
                ) -> torch.Tensor:
        return self.loss_fn(branch_log_probs, expert_choice)


class ImitationNodeLoss(nn.Module):
    """
    Imitation learning loss for warm-starting the node policy.

    L_IL = CrossEntropy(π_N(S^N), n_expert)
    where n_expert is the best-bound node choice.
    """

    def __init__(self):
        super().__init__()
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self,
                node_log_probs: torch.Tensor,  # (B, max_cands)
                expert_choice: torch.Tensor,    # (B,)  index into candidates
                ) -> torch.Tensor:
        return self.loss_fn(node_log_probs, expert_choice)
