"""
Branch Latent Predictor (F_B).

F_B(φ_B(S^B), v, z) → predicts the discounted long-term latent future
of the search process after branching on variable v.

Cross-phase TD bootstrap:
- F_B bootstraps from F_N (future node predictor)
- This creates the bidirectional coupling: F_N ↔ F_B
"""

import torch
import torch.nn as nn


class BranchPredictor(nn.Module):
    """
    Policy-conditioned latent predictor for branching.

    Given the branch state representation φ_B(S^B), a selected variable v,
    and search intent z, predicts the long-term latent future of B&B search.

    Architecture:
    - φ_B → MLP
    - selected variable embedding → MLP
    - z → projection → add to φ_B
    - combined → output (latent_dim)
    """

    def __init__(self,
                 emb_size: int = 64,
                 latent_dim: int = 32,
                 z_dim: int = 16,
                 hidden_dim: int = 128):
        super().__init__()
        self.emb_size = emb_size
        self.latent_dim = latent_dim
        self.z_dim = z_dim

        # Branch state processor
        self.phi_processor = nn.Sequential(
            nn.Linear(emb_size, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # Selected variable embedding processor
        self.var_processor = nn.Sequential(
            nn.Linear(emb_size, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # z-conditioning
        self.z_proj = nn.Linear(z_dim, hidden_dim)

        # Final predictor
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self,
                phi_B: torch.Tensor,          # (batch_size, emb_size)
                var_embedding: torch.Tensor,   # (batch_size, emb_size)
                z: torch.Tensor,               # (batch_size, z_dim)
                ) -> torch.Tensor:
        """
        Predict latent future after branching on variable v.

        Returns
        -------
        predicted_latent : (batch_size, latent_dim)
        """
        # Process state
        h_state = self.phi_processor(phi_B)

        # Condition on z
        h_state = h_state + self.z_proj(z)

        # Process selected variable
        h_var = self.var_processor(var_embedding)

        # Combine and predict
        combined = torch.cat([h_state, h_var], dim=-1)
        return self.predictor(combined)


class BranchTargetPredictor(nn.Module):
    """
    EMA target network for F_B.

    Used as F_B^- in the TD bootstrap target.
    Identical architecture to BranchPredictor but updated via EMA.
    """

    def __init__(self, predictor: BranchPredictor):
        super().__init__()
        self.emb_size = predictor.emb_size
        self.latent_dim = predictor.latent_dim
        self.z_dim = predictor.z_dim

        hidden_dim = predictor.predictor[0].in_features // 2
        self.phi_processor = nn.Sequential(
            nn.Linear(self.emb_size, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.var_processor = nn.Sequential(
            nn.Linear(self.emb_size, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.z_proj = nn.Linear(self.z_dim, hidden_dim)
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.latent_dim),
        )

        # Copy weights
        self.load_state_dict(predictor.state_dict())

        # Disable gradient
        for p in self.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, phi_B, var_embedding, z):
        h_state = self.phi_processor(phi_B)
        h_state = h_state + self.z_proj(z)
        h_var = self.var_processor(var_embedding)
        combined = torch.cat([h_state, h_var], dim=-1)
        return self.predictor(combined)
