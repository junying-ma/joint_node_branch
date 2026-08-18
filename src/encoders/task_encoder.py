"""
Task Encoder (ψ_N, ψ_B, z).

Produces:
- ψ_N: Task-relevant projection of node state (for TD target)
- ψ_B: Task-relevant projection of branch state (for TD target)
- z:   Search-intent latent variable

Following TD-JEPA philosophy:
- ψ encodes the future-relevant task/search progress
- z conditions the policy on desired search behavior
"""

import torch
import torch.nn as nn


class TaskEncoder(nn.Module):
    """
    Produces task-relevant latent projections and search-intent encoding.

    ψ_N and ψ_B are linear projections of φ_N and φ_B respectively,
    used as TD targets. They should capture features relevant to
    predicting future search progress.

    z is the search-intent latent variable that conditions policies
    toward different search objectives (primal, dual, fast runtime, etc.).
    """

    def __init__(self,
                 emb_size: int = 64,
                 latent_dim: int = 32,
                 z_dim: int = 16,
                 use_z: bool = True):
        super().__init__()
        self.emb_size = emb_size
        self.latent_dim = latent_dim
        self.z_dim = z_dim
        self.use_z = use_z

        # Projections φ → ψ (for TD targets)
        self.psi_N_proj = nn.Sequential(
            nn.Linear(emb_size, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.Tanh(),
        )
        self.psi_B_proj = nn.Sequential(
            nn.Linear(emb_size, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.Tanh(),
        )

        if use_z:
            # Search-intent encoder from global features
            # Input: [search objective weights, instance stats]
            self.z_encoder = nn.Sequential(
                nn.Linear(8, z_dim * 2),
                nn.ReLU(),
                nn.Linear(z_dim * 2, z_dim),
                nn.Tanh(),
            )

            # z projectors for integrating with phi
            self.z_N_proj = nn.Linear(z_dim, emb_size)
            self.z_B_proj = nn.Linear(z_dim, emb_size)

    def compute_psi_N(self, phi_N: torch.Tensor) -> torch.Tensor:
        """
        Compute task-relevant node state representation.

        Parameters
        ----------
        phi_N : (batch_size, emb_size)

        Returns
        -------
        psi_N : (batch_size, latent_dim)
        """
        return self.psi_N_proj(phi_N)

    def compute_psi_B(self, phi_B: torch.Tensor) -> torch.Tensor:
        """
        Compute task-relevant branch state representation.

        Parameters
        ----------
        phi_B : (batch_size, emb_size)

        Returns
        -------
        psi_B : (batch_size, latent_dim)
        """
        return self.psi_B_proj(phi_B)

    def encode_z(self, search_objective: torch.Tensor) -> torch.Tensor:
        """
        Encode search intent from objective specification.

        Parameters
        ----------
        search_objective : (batch_size, 8)
            [primal_weight, dual_weight, runtime_weight, tree_weight,
             memory_weight, time_budget, node_budget, gap_tolerance]

        Returns
        -------
        z : (batch_size, z_dim)
        """
        if not self.use_z:
            return torch.zeros(
                search_objective.shape[0], self.z_dim,
                device=search_objective.device)
        return self.z_encoder(search_objective)

    def augment_phi(self, phi: torch.Tensor, z: torch.Tensor,
                    phase: str = 'N') -> torch.Tensor:
        """
        Augment phi with search-intent z.

        Parameters
        ----------
        phi : (batch_size, emb_size)
        z : (batch_size, z_dim)
        phase : 'N' or 'B'

        Returns
        -------
        augmented : (batch_size, emb_size)
        """
        if not self.use_z:
            return phi
        proj = self.z_N_proj if phase == 'N' else self.z_B_proj
        return phi + proj(z)
