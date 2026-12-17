"""NeuMF (Neural Matrix Factorization) model definition and checkpoint loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn


class NeuMF(nn.Module):
    """Neural Matrix Factorization combining GMF and MLP branches."""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        gmf_dim: int = 32,
        mlp_dim: int = 32,
        layers: Sequence[int] = (64, 32, 16),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.gmf_dim = gmf_dim
        self.mlp_dim = mlp_dim
        self.layers = tuple(layers)
        self.dropout = dropout

        # GMF branch embeddings
        self.user_gmf = nn.Embedding(n_users, gmf_dim)
        self.item_gmf = nn.Embedding(n_items, gmf_dim)

        # MLP branch embeddings
        self.user_mlp = nn.Embedding(n_users, mlp_dim)
        self.item_mlp = nn.Embedding(n_items, mlp_dim)

        # Build MLP layers
        blocks: list[nn.Module] = []
        size = 2 * mlp_dim
        for width in self.layers:
            blocks.extend([
                nn.Linear(size, width),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            size = width
        self.mlp = nn.Sequential(*blocks)

        # Final prediction layer
        self.out = nn.Linear(gmf_dim + size, 1)

        # Initialize embedding weights
        for emb in (self.user_gmf, self.item_gmf, self.user_mlp, self.item_mlp):
            nn.init.normal_(emb.weight, std=0.01)

    def forward(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        """Compute raw preference logits for (users, items) pairs."""
        gmf = self.user_gmf(users) * self.item_gmf(items)
        mlp = self.mlp(
            torch.cat([self.user_mlp(users), self.item_mlp(items)], dim=-1)
        )
        combined = torch.cat([gmf, mlp], dim=-1)
        return self.out(combined).squeeze(-1)


def load_neumf_checkpoint(
    checkpoint_path: str | Path,
    n_users: int | None = None,
    n_items: int | None = None,
    device: str | torch.device = "cpu",
) -> tuple[NeuMF, dict[str, Any]]:
    """Load a saved NeuMF checkpoint (supports Experiment 5 checkpoint format)."""
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    state_dict = checkpoint.get("model_state_dict", checkpoint)
    config = checkpoint.get("config", {})

    inferred_users = state_dict["user_gmf.weight"].shape[0]
    inferred_items = state_dict["item_gmf.weight"].shape[0]

    model = NeuMF(
        n_users=n_users or inferred_users,
        n_items=n_items or inferred_items,
        gmf_dim=int(config.get("gmf_dim", 32)),
        mlp_dim=int(config.get("mlp_dim", 32)),
        layers=tuple(config.get("layers", (64, 32, 16))),
        dropout=float(config.get("dropout", 0.2)),
    ).to(device)

    model.load_state_dict(state_dict)
    model.eval()

    metadata = {
        "experiment_name": checkpoint.get("experiment_name", "Experiment_5_NeuMF_BPR_2to1"),
        "model_type": checkpoint.get("model_type", "NeuMF"),
        "val_ndcg10": checkpoint.get("val_ndcg10"),
        "best_epoch": checkpoint.get("best_epoch"),
        "config": config,
        "n_users": model.n_users,
        "n_items": model.n_items,
    }
    return model, metadata
