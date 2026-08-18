"""
Bi-Phase TD-JEPA Loss Functions.

Implements the cross-phase temporal difference losses:

    L_N = ||F_N(S^N, n, z) - sg[ψ_B(S^B) + γ_N · F_B⁻(S^B, v', z)]||²

    L_B = ||F_B(S^B, v, z) - sg[ψ_N(S^N') + γ_B · F_N⁻(S^N', n', z)]||²

Key: v' ~ π_B(·|S^B, z) and n' ~ π_N(·|S^N', z)
     sg = stop_gradient, F_B⁻, F_N⁻ = EMA target networks
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AlternatingTDJEPALoss(nn.Module):
    """
    Computes the alternating cross-phase TD-JEPA losses.

    The core innovation is the bidirectional TD bootstrap:
    - Node predictor F_N bootstraps from Branch predictor F_B
    - Branch predictor F_B bootstraps from Node predictor F_N
    """

    def __init__(self,
                 gamma_N: float = 0.95,
                 gamma_B: float = 0.95,
                 use_cost_aware_discount: bool = False,
                 cost_lambda: float = 0.01):
        """
        Parameters
        ----------
        gamma_N : float
            Discount factor for Node TD target.
        gamma_B : float
            Discount factor for Branch TD target.
        use_cost_aware_discount : bool
            If True, use exp(-λ * cost) instead of fixed γ.
        cost_lambda : float
            λ parameter for cost-aware discount.
        """
        super().__init__()
        self.gamma_N = gamma_N
        self.gamma_B = gamma_B
        self.use_cost_aware_discount = use_cost_aware_discount
        self.cost_lambda = cost_lambda

    def _get_discount(self, gamma: float, cost: torch.Tensor) -> torch.Tensor:
        """Compute discount factor (fixed or cost-aware)."""
        if self.use_cost_aware_discount:
            return torch.exp(-self.cost_lambda * cost)
        return torch.full_like(cost, gamma)

    def compute_node_td_loss(self,
                              F_N_pred: torch.Tensor,        # (B, latent_dim)
                              psi_B: torch.Tensor,           # (B, latent_dim)
                              F_B_target_pred: torch.Tensor,  # (B, latent_dim)
                              gamma_N: torch.Tensor,         # (B,)
                              ) -> torch.Tensor:
        """
        L_N = ||F_N(S^N, n, z) - sg[ψ_B(S^B) + γ_N · F_B⁻(S^B, v', z)]||²
        """
        with torch.no_grad():
            target = psi_B + gamma_N.unsqueeze(-1) * F_B_target_pred
        return F.mse_loss(F_N_pred, target)

    def compute_branch_td_loss(self,
                                F_B_pred: torch.Tensor,       # (B, latent_dim)
                                psi_N_next: torch.Tensor,     # (B, latent_dim)
                                F_N_target_pred: torch.Tensor, # (B, latent_dim)
                                gamma_B: torch.Tensor,        # (B,)
                                ) -> torch.Tensor:
        """
        L_B = ||F_B(S^B, v, z) - sg[ψ_N(S^N') + γ_B · F_N⁻(S^N', n', z)]||²
        """
        with torch.no_grad():
            target = psi_N_next + gamma_B.unsqueeze(-1) * F_N_target_pred
        return F.mse_loss(F_B_pred, target)

    def forward(self,
                # Node transition predictions
                F_N_pred: torch.Tensor,           # (B, latent_dim)
                psi_B: torch.Tensor,              # (B, latent_dim)
                F_B_target_pred: torch.Tensor,    # (B, latent_dim)
                node_cost: torch.Tensor,          # (B,)
                # Branch transition predictions
                F_B_pred: torch.Tensor,           # (B, latent_dim)
                psi_N_next: torch.Tensor,         # (B, latent_dim)
                F_N_target_pred: torch.Tensor,    # (B, latent_dim)
                branch_cost: torch.Tensor,        # (B,)
                ) -> dict:
        """
        Compute both TD losses and total.

        Returns
        -------
        losses : dict with 'L_N', 'L_B', 'total', 'L_N_mean', 'L_B_mean'
        """
        gamma_N = self._get_discount(self.gamma_N, node_cost)
        gamma_B = self._get_discount(self.gamma_B, branch_cost)

        L_N = self.compute_node_td_loss(
            F_N_pred, psi_B, F_B_target_pred, gamma_N)
        L_B = self.compute_branch_td_loss(
            F_B_pred, psi_N_next, F_N_target_pred, gamma_B)

        total = L_N + L_B

        return {
            'L_N': L_N,
            'L_B': L_B,
            'total': total,
        }


class AuxiliaryLosses(nn.Module):
    """
    Auxiliary prediction tasks for representation pretraining (Stage 1).

    These stabilize training and provide useful gradients before
    TD-JEPA training begins.
    """

    def __init__(self, emb_size: int = 64):
        super().__init__()
        self.emb_size = emb_size

        # Predict node fathoming probability
        self.fathom_head = nn.Sequential(
            nn.Linear(emb_size, emb_size // 2),
            nn.ReLU(),
            nn.Linear(emb_size // 2, 1),
            nn.Sigmoid(),
        )

        # Predict LP objective value (regression)
        self.lp_obj_head = nn.Sequential(
            nn.Linear(emb_size, emb_size // 2),
            nn.ReLU(),
            nn.Linear(emb_size // 2, 1),
        )

        # Predict subtree size (log-scale regression)
        self.subtree_head = nn.Sequential(
            nn.Linear(emb_size, emb_size // 2),
            nn.ReLU(),
            nn.Linear(emb_size // 2, 1),
        )

        # Predict primal improvement
        self.primal_head = nn.Sequential(
            nn.Linear(emb_size, emb_size // 2),
            nn.ReLU(),
            nn.Linear(emb_size // 2, 1),
        )

        # Predict SB score ranking (pairwise ranking)
        self.sb_score_head = nn.Sequential(
            nn.Linear(emb_size, emb_size // 2),
            nn.ReLU(),
            nn.Linear(emb_size // 2, 1),
        )

    def forward(self,
                phi_N: torch.Tensor = None,
                phi_B: torch.Tensor = None,
                candidate_embeddings: torch.Tensor = None,
                targets: dict = None,
                ) -> dict:
        """
        Compute auxiliary losses.

        Parameters
        ----------
        phi_N : (B, emb_size), optional
        phi_B : (B, emb_size), optional
        candidate_embeddings : (total_cands, emb_size), optional
        targets : dict with optional keys:
            'fathom', 'lp_obj', 'subtree_size', 'primal_improve', 'sb_scores'

        Returns
        -------
        losses : dict
        """
        losses = {}

        if phi_N is not None and targets and 'fathom' in targets:
            pred = self.fathom_head(phi_N).squeeze(-1)
            losses['fathom'] = F.binary_cross_entropy(pred, targets['fathom'])

        if phi_B is not None and targets and 'lp_obj' in targets:
            pred = self.lp_obj_head(phi_B).squeeze(-1)
            losses['lp_obj'] = F.mse_loss(pred, targets['lp_obj'])

        if phi_B is not None and targets and 'subtree_size' in targets:
            pred = self.subtree_head(phi_B).squeeze(-1)
            # Log-scale prediction
            log_target = torch.log1p(targets['subtree_size'])
            losses['subtree'] = F.mse_loss(pred, log_target)

        if phi_B is not None and targets and 'primal_improve' in targets:
            pred = self.primal_head(phi_B).squeeze(-1)
            losses['primal'] = F.mse_loss(pred, targets['primal_improve'])

        if candidate_embeddings is not None and targets and 'sb_scores' in targets:
            pred = self.sb_score_head(candidate_embeddings).squeeze(-1)
            # Ranking loss: pairwise
            losses['sb_rank'] = F.mse_loss(pred, targets['sb_scores'])

        if losses:
            losses['aux_total'] = sum(losses.values())

        return losses
