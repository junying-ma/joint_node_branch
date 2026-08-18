"""
Node Latent Predictor (F_N).

F_N(φ_N(S^N), n, z) → predicts the discounted long-term latent future
of the search process after selecting node n.

In TD-JEPA:
- F_N should NOT merely predict the next state ψ_B(S^B)
- It should encode the long-term latent future under the joint policy
- The TD target bootstraps from F_B (cross-phase coupling)
"""

import torch
import torch.nn as nn


class NodePredictor(nn.Module):
    """
    Policy-conditioned latent predictor for node selection.

    Given the current node state representation φ_N(S^N), a selected node n,
    and search intent z, predicts the long-term latent future of B&B search.

    Architecture:
    - φ_N → MLP
    - selected node embedding → MLP
    - z → projection → add to φ_N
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

        # Node state feature processor
        self.phi_processor = nn.Sequential(
            nn.Linear(emb_size, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # Selected node embedding processor
        # Node features: [node_id_embed, bound, depth, estimate]
        self.node_processor = nn.Sequential(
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
                phi_N: torch.Tensor,        # (batch_size, emb_size)
                node_embedding: torch.Tensor, # (batch_size, emb_size)
                z: torch.Tensor,             # (batch_size, z_dim)
                ) -> torch.Tensor:
        """
        Predict latent future after selecting node n.

        Returns
        -------
        predicted_latent : (batch_size, latent_dim)
            Predicted long-term latent search state.
        """
        batch_size = phi_N.shape[0]

        # Process state
        h_state = self.phi_processor(phi_N)  # (B, hidden_dim)

        # Condition on z
        h_z = self.z_proj(z)  # (B, hidden_dim)
        h_state = h_state + h_z

        # Process selected node
        h_node = self.node_processor(node_embedding)  # (B, hidden_dim)

        # Combine and predict
        combined = torch.cat([h_state, h_node], dim=-1)
        return self.predictor(combined)  # (B, latent_dim)


class NodeTargetPredictor(nn.Module):
    """
    EMA target network for F_N.

    Used as F_N^- in the TD bootstrap target.
    Identical architecture to NodePredictor but updated via EMA.
    """

    def __init__(self, predictor: NodePredictor):
        super().__init__()
        self.emb_size = predictor.emb_size
        self.latent_dim = predictor.latent_dim
        self.z_dim = predictor.z_dim

        # Build identical architecture
        hidden_dim = predictor.predictor[0].in_features // 2
        self.phi_processor = nn.Sequential(
            nn.Linear(self.emb_size, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.node_processor = nn.Sequential(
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
    def forward(self, phi_N, node_embedding, z):
        h_state = self.phi_processor(phi_N)
        h_state = h_state + self.z_proj(z)
        h_node = self.node_processor(node_embedding)
        combined = torch.cat([h_state, h_node], dim=-1)
        return self.predictor(combined)
