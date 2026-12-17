"""Inference and recommendation utilities for the trained NeuMF model."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.model import NeuMF, load_neumf_checkpoint


class ProductRecommender:
    """Wrapper around NeuMF (Experiment 5) and dataset artifacts for top-K recommendations."""

    def __init__(
        self,
        model_path: str | Path = "artifacts/neumf.pt",
        artifacts_path: str | Path = "artifacts/artifacts.pkl",
        device: str | None = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        with open(artifacts_path, "rb") as f:
            self.artifacts: dict[str, Any] = pickle.load(f)

        self.n_users: int = int(self.artifacts["n_users"])
        self.n_items: int = int(self.artifacts["n_items"])
        self.user_ids: np.ndarray = np.asarray(self.artifacts["user_ids"])
        self.item_ids: np.ndarray = np.asarray(self.artifacts["item_ids"])
        self.user_id_to_idx: dict[Any, int] = {
            uid: idx for idx, uid in enumerate(self.user_ids)
        }
        self.item_id_to_idx: dict[Any, int] = {
            iid: idx for idx, iid in enumerate(self.item_ids)
        }
        self.user_history: dict[int, list[dict[str, Any]]] = self.artifacts.get("user_history", {})
        self.user_seen_items: dict[int, np.ndarray] = self.artifacts.get("user_seen_items", {})
        self.item_popularity: np.ndarray = np.asarray(
            self.artifacts.get("item_popularity", np.zeros(self.n_items, dtype=np.float32))
        )
        self.item_avg_rating: np.ndarray = np.asarray(
            self.artifacts.get("item_avg_rating", np.zeros(self.n_items, dtype=np.float32))
        )
        self.item_rating_count: np.ndarray = np.asarray(
            self.artifacts.get("item_rating_count", np.zeros(self.n_items, dtype=np.int64))
        )

        self.model: NeuMF
        self.metadata: dict[str, Any]
        self.model, self.metadata = load_neumf_checkpoint(
            model_path,
            n_users=self.n_users,
            n_items=self.n_items,
            device=self.device,
        )

    def resolve_user_index(self, user: int | str) -> int:
        """Convert either an internal integer index or an original user ID to internal index."""
        if isinstance(user, (int, np.integer)):
            idx = int(user)
            if 0 <= idx < self.n_users:
                return idx
            raise ValueError(f"User index {idx} out of range [0, {self.n_users - 1}].")

        if user in self.user_id_to_idx:
            return self.user_id_to_idx[user]

        try:
            as_int = int(user)
            if as_int in self.user_id_to_idx:
                return self.user_id_to_idx[as_int]
            if 0 <= as_int < self.n_users:
                return as_int
        except (TypeError, ValueError):
            pass

        raise ValueError(f"Unknown user identifier: {user!r}")

    @torch.no_grad()
    def score_all_items(self, user_idx: int) -> np.ndarray:
        """Score every item in the catalogue for a single user index."""
        self.model.eval()
        users_t = torch.full((self.n_items,), user_idx, dtype=torch.long, device=self.device)
        items_t = torch.arange(self.n_items, dtype=torch.long, device=self.device)
        scores = self.model(users_t, items_t)
        return scores.cpu().numpy()

    def recommend(
        self,
        user: int | str,
        top_k: int = 10,
        exclude_seen: bool = True,
    ) -> list[dict[str, Any]]:
        """Return top-K recommended products for a user."""
        user_idx = self.resolve_user_index(user)
        scores = self.score_all_items(user_idx).astype(np.float64)

        if exclude_seen and user_idx in self.user_seen_items:
            seen = self.user_seen_items[user_idx]
            scores[seen] = -np.inf

        k = min(top_k, self.n_items)
        best_indices = np.argpartition(-scores, k - 1)[:k]
        best_indices = best_indices[np.argsort(-scores[best_indices])]

        results: list[dict[str, Any]] = []
        for rank, item_idx in enumerate(best_indices, start=1):
            idx = int(item_idx)
            results.append({
                "rank": rank,
                "item_idx": idx,
                "product_id": str(self.item_ids[idx]),
                "score": float(scores[idx]),
                "popularity": int(self.item_popularity[idx]),
                "avg_rating": float(self.item_avg_rating[idx]),
                "rating_count": int(self.item_rating_count[idx]),
            })
        return results

    def get_user_history(self, user: int | str, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent rated products for a user."""
        user_idx = self.resolve_user_index(user)
        history = self.user_history.get(user_idx, [])
        return history[:limit]

    def get_popular_items(self, top_k: int = 10) -> list[dict[str, Any]]:
        """Return the most popular items from the training set."""
        k = min(top_k, self.n_items)
        best_indices = np.argpartition(-self.item_popularity, k - 1)[:k]
        best_indices = best_indices[np.argsort(-self.item_popularity[best_indices])]
        return [
            {
                "rank": rank,
                "item_idx": int(idx),
                "product_id": str(self.item_ids[int(idx)]),
                "popularity": int(self.item_popularity[int(idx)]),
                "avg_rating": float(self.item_avg_rating[int(idx)]),
                "rating_count": int(self.item_rating_count[int(idx)]),
            }
            for rank, idx in enumerate(best_indices, start=1)
        ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate top-K product recommendations with NeuMF.")
    parser.add_argument("--user", type=str, default="0", help="User index (0..20246) or original user ID.")
    parser.add_argument("--top-k", type=int, default=10, help="Number of recommendations.")
    parser.add_argument("--include-seen", action="store_true", help="Do not mask seen training items.")
    parser.add_argument("--model-path", type=str, default="artifacts/neumf.pt")
    parser.add_argument("--artifacts-path", type=str, default="artifacts/artifacts.pkl")
    args = parser.parse_args()

    rec = ProductRecommender(model_path=args.model_path, artifacts_path=args.artifacts_path)
    user_idx = rec.resolve_user_index(args.user)
    print(f"Model: {rec.metadata['experiment_name']} (Val NDCG@10: {rec.metadata['val_ndcg10']:.4f})")
    print(f"User Index: {user_idx} | Original ID: {rec.user_ids[user_idx]}")
    print(f"\nTop-{args.top_k} Recommendations:")
    for row in rec.recommend(user_idx, top_k=args.top_k, exclude_seen=not args.include_seen):
        print(
            f"  #{row['rank']:02d} | Product {row['product_id']} (idx={row['item_idx']}) | "
            f"Score={row['score']:.4f} | AvgRating={row['avg_rating']:.2f} ({row['rating_count']} ratings)"
        )


if __name__ == "__main__":
    main()
