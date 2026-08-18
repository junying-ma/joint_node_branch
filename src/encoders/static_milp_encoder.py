"""
Static MILP Encoder via Bipartite Graph Neural Network.

Encodes the constraint-variable bipartite graph of the MILP into per-variable
and per-constraint embeddings. Based on Gasse et al. (2019) GCNPolicy architecture.

The static embeddings are computed once and cached since the original MILP
structure is invariant during B&B.

Supports lazy initialization: feature dimensions are detected from the
first input batch.
"""

from typing import Optional
import torch
import torch.nn as nn
import numpy as np


class BipartiteGraphConvolution(nn.Module):
    """
    Single bipartite graph convolution layer.

    Passes messages from one side of the bipartite graph to the other.
    If right_to_left=True: constraint -> variable message passing.
    If right_to_left=False: variable -> constraint message passing.
    """

    def __init__(self, emb_size: int, activation, initializer,
                 right_to_left: bool = False):
        super().__init__()
        self.emb_size = emb_size
        self.right_to_left = right_to_left

        self.feature_module_left = nn.Linear(emb_size, emb_size, bias=True)
        self.feature_module_edge = nn.Linear(1, emb_size, bias=False)
        self.feature_module_right = nn.Linear(emb_size, emb_size, bias=False)

        self.feature_module_final = nn.Sequential(
            nn.BatchNorm1d(emb_size),
            activation,
            nn.Linear(emb_size, emb_size),
        )
        self.post_conv_module = nn.Sequential(
            nn.BatchNorm1d(emb_size),
        )

        # Output: concatenation of convolved features and previous features
        self.output_module = nn.Sequential(
            nn.Linear(emb_size * 2, emb_size),
            activation,
            nn.Linear(emb_size, emb_size),
        )

        # Weight initialization
        for module in [self.feature_module_left, self.feature_module_edge,
                       self.feature_module_right, self.output_module]:
            for layer in module.modules():
                if isinstance(layer, nn.Linear):
                    initializer(layer.weight)

    def forward(self, left_features, edge_indices, edge_features,
                right_features, scatter_out_size):
        """
        Parameters
        ----------
        left_features : (n_left, emb_size)
        edge_indices : (2, n_edges)  -- [left_idx, right_idx]
        edge_features : (n_edges, 1)
        right_features : (n_right, emb_size)
        scatter_out_size : int -- number of nodes on the target side

        Returns
        -------
        output : (scatter_out_size, emb_size)
        """
        if self.right_to_left:
            scatter_dim = 0  # scatter to left (constraint) side
            prev_features = left_features
        else:
            scatter_dim = 1  # scatter to right (variable) side
            prev_features = right_features

        # Joint features for each edge
        joint = (
            self.feature_module_left(left_features[edge_indices[0]]) +
            self.feature_module_edge(edge_features) +
            self.feature_module_right(right_features[edge_indices[1]])
        )
        joint = self.feature_module_final(joint)

        # Scatter sum to target nodes
        conv_output = torch.zeros(scatter_out_size, self.emb_size,
                                   device=joint.device)
        conv_output.index_add_(0, edge_indices[scatter_dim], joint)
        conv_output = self.post_conv_module(conv_output)

        # Concatenate with previous features and transform
        output = self.output_module(
            torch.cat([conv_output, prev_features], dim=1))
        return output


class StaticMILPEncoder(nn.Module):
    """
    Bipartite GNN encoder for the static MILP structure.

    Produces per-variable embeddings h_v and per-constraint embeddings h_c
    that capture the structural properties of the MILP.

    Attributes
    ----------
    emb_size : int
        Embedding dimension.
    cons_nfeats : int
        Number of constraint input features.
    edge_nfeats : int
        Number of edge input features.
    var_nfeats : int
        Number of variable input features.
    n_convs : int
        Number of bipartite convolution rounds.
    """

    def __init__(self,
                 emb_size: int = 64,
                 n_convs: int = 2):
        super().__init__()
        self.emb_size = emb_size
        self.n_convs = n_convs
        self._initialized = False

        # Will be created on first forward pass (lazy init)
        self.activation = nn.ReLU()
        self.initializer = nn.init.orthogonal_
        self.cons_embedding = None
        self.edge_embedding = None
        self.var_embedding = None
        self.convs = nn.ModuleList()

    def _lazy_init(self, cons_nfeats: int, edge_nfeats: int, var_nfeats: int):
        """Create embedding layers based on actual feature dimensions."""
        if self._initialized:
            return

        self.cons_nfeats = cons_nfeats
        self.edge_nfeats = edge_nfeats
        self.var_nfeats = var_nfeats

        activation = self.activation
        initializer = self.initializer
        emb_size = self.emb_size

        self.cons_embedding = nn.Sequential(
            nn.BatchNorm1d(cons_nfeats),
            nn.Linear(cons_nfeats, emb_size),
            activation,
            nn.Linear(emb_size, emb_size),
            activation,
        )
        self.edge_embedding = nn.Sequential(
            nn.BatchNorm1d(edge_nfeats),
        )
        self.var_embedding = nn.Sequential(
            nn.BatchNorm1d(var_nfeats),
            nn.Linear(var_nfeats, emb_size),
            activation,
            nn.Linear(emb_size, emb_size),
            activation,
        )

        # Graph convolution layers
        for i in range(self.n_convs):
            self.convs.append(
                BipartiteGraphConvolution(
                    emb_size, activation, initializer, right_to_left=True))
            self.convs.append(
                BipartiteGraphConvolution(
                    emb_size, activation, initializer, right_to_left=False))

        # Initialize parameters
        for module in [self.cons_embedding, self.var_embedding]:
            for layer in module.modules():
                if isinstance(layer, nn.Linear):
                    initializer(layer.weight)

        self._initialized = True

    def forward(self, constraint_features, edge_indices, edge_features,
                variable_features, n_cons_total, n_vars_total):
        """
        Encode the static MILP bipartite graph.

        Parameters
        ----------
        constraint_features : (n_cons_total, cons_nfeats)
        edge_indices : (2, n_edges)
        edge_features : (n_edges, edge_nfeats)
        variable_features : (n_vars_total, var_nfeats)
        n_cons_total : int
        n_vars_total : int

        Returns
        -------
        var_embeddings : (n_vars_total, emb_size)
        cons_embeddings : (n_cons_total, emb_size)
        """
        # Lazy initialization based on actual feature dimensions
        if not self._initialized:
            cons_nfeats = constraint_features.shape[1]
            edge_nfeats = edge_features.shape[1]
            var_nfeats = variable_features.shape[1]
            self._lazy_init(cons_nfeats, edge_nfeats, var_nfeats)
            # Move to correct device
            self.to(constraint_features.device)

        # Input embeddings
        cons_feats = self.cons_embedding(constraint_features)
        edge_feats = self.edge_embedding(edge_features)
        var_feats = self.var_embedding(variable_features)

        # Multiple rounds of bipartite convolution
        for i in range(0, len(self.convs), 2):
            # Variable -> Constraint
            cons_feats = self.convs[i](
                cons_feats, edge_indices, edge_feats,
                var_feats, n_cons_total)
            cons_feats = self.activation(cons_feats)

            # Constraint -> Variable
            var_feats = self.convs[i + 1](
                cons_feats, edge_indices, edge_feats,
                var_feats, n_vars_total)
            var_feats = self.activation(var_feats)

        return var_feats, cons_feats

    @torch.no_grad()
    def encode_static(self, constraint_features, edge_indices, edge_features,
                      variable_features, n_cons_total, n_vars_total):
        """
        Encode and cache static embeddings.

        These can be stored and reused across B&B nodes since the original
        MILP structure is unchanged.
        """
        return self.forward(
            constraint_features, edge_indices, edge_features,
            variable_features, n_cons_total, n_vars_total)

    def load_state_dict(self, state_dict, strict=True):
        """
        Load state dict with lazy initialization support.

        If the model hasn't been initialized yet (lazy init), first trigger
        initialization from the saved cons/var feature dimensions, then load.
        """
        if not self._initialized:
            # Infer feature dimensions from saved state dict
            # cons_embedding: BN(cons_nfeats) → Linear(cons_nfeats, emb_size) → ...
            # cons_embedding.1 is the first Linear layer: weight.shape = (emb_size, cons_nfeats)
            cons_w = state_dict.get('cons_embedding.1.weight')
            var_w = state_dict.get('var_embedding.1.weight')
            if cons_w is not None and var_w is not None:
                cons_nfeats = cons_w.shape[1]
                var_nfeats = var_w.shape[1]
                self._lazy_init(cons_nfeats, 1, var_nfeats)
        return super().load_state_dict(state_dict, strict)
