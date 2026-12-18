"""Recommendation engine wrapping Experiment 5 NeuMF, Amazon ID mappings, and metadata."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
import torch

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
for _p in (str(APP_DIR), str(PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data_loader import load_artifacts, load_mappings, load_product_metadata
from src.model import NeuMF, load_neumf_checkpoint


class DemoRecommender:
    """End-to-end recommender mapping Amazon customer IDs to NeuMF/Popularity + ASIN metadata."""

    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.artifacts = load_artifacts()
        self.mappings = load_mappings()
        self.product_metadata = load_product_metadata()

        self.selected_user_ids: list[int] = list(self.artifacts["user_ids"])
        self.selected_item_ids: list[int] = list(self.artifacts["item_ids"])
        self.n_users = len(self.selected_user_ids)
        self.n_items = len(self.selected_item_ids)

        # Map processed user index -> encoded 10-core user index (0..n_users-1)
        self.proc_user_to_enc: dict[int, int] = {
            int(proc_uid): enc_idx
            for enc_idx, proc_uid in enumerate(self.selected_user_ids)
        }

        # Original Amazon user IDs & ASINs from mappings.pkl
        self.orig_user_ids = self.mappings["user_ids"]
        self.user_to_proc_idx: dict[str, int] = self.mappings["user_to_idx"]
        self.orig_asins = self.mappings["item_ids"]

        self.history: dict[int, np.ndarray] = self.artifacts["history"]
        self.user_history_details: dict[int, list[dict[str, Any]]] = self.artifacts.get("user_history", {})
        self.popularity: np.ndarray = np.asarray(self.artifacts["popularity"], dtype=np.float32)

        self.model: NeuMF
        self.metadata: dict[str, Any]
        self.model, self.metadata = load_neumf_checkpoint(
            PROJECT_ROOT / "artifacts" / "neumf.pt",
            n_users=self.n_users,
            n_items=self.n_items,
            device=self.device,
        )

    def get_sample_customer_ids(self, count: int = 12) -> list[str]:
        """Return sample original Amazon customer IDs belonging to the 10-core dataset."""
        samples = []
        for proc_uid in self.selected_user_ids[:count]:
            samples.append(str(self.orig_user_ids[int(proc_uid)]))
        return samples

    def resolve_customer_id(self, customer_id: str) -> int | None:
        """Map an original Amazon customer ID to its 10-core encoded user index, or None if unknown."""
        cleaned = customer_id.strip()
        if not cleaned:
            return None
        proc_uid = self.user_to_proc_idx.get(cleaned)
        if proc_uid is None:
            return None
        return self.proc_user_to_enc.get(int(proc_uid))

    @torch.no_grad()
    def _score_all_items(self, user_enc_idx: int) -> np.ndarray:
        """Score all 11,589 items for a single encoded user index using Experiment 5 NeuMF."""
        self.model.eval()
        u = torch.full((self.n_items,), user_enc_idx, dtype=torch.long, device=self.device)
        i = torch.arange(self.n_items, dtype=torch.long, device=self.device)
        return self.model(u, i).cpu().numpy()

    def recommend(self, customer_id: str, top_k: int = 10) -> dict[str, Any]:
        """Generate Top-K recommendations for an original Amazon customer ID."""
        cleaned_id = customer_id.strip()
        user_enc_idx = self.resolve_customer_id(cleaned_id)

        if user_enc_idx is None:
            scores = self.popularity.copy()
            method = "Popularity Fallback"
            seen_items: np.ndarray = np.array([], dtype=np.int64)
            is_existing = False
        else:
            scores = self._score_all_items(user_enc_idx).astype(np.float64)
            method = "Personalized NeuMF"
            seen_items = np.asarray(self.history.get(user_enc_idx, []), dtype=np.int64)
            if len(seen_items) > 0:
                scores[seen_items] = -np.inf
            is_existing = True

        k = min(int(top_k), self.n_items)
        best_indices = np.argpartition(-scores, k - 1)[:k]
        best_indices = best_indices[np.argsort(-scores[best_indices])]

        items_out: list[dict[str, Any]] = []
        for rank, item_idx in enumerate(best_indices, start=1):
            idx = int(item_idx)
            proc_item_id = int(self.selected_item_ids[idx])
            asin = str(self.orig_asins[proc_item_id])
            meta = self.product_metadata.get(asin, {})
            items_out.append({
                "rank": rank,
                "item_idx": idx,
                "asin": asin,
                "title": meta.get("title") or f"Amazon Electronics Product ({asin})",
                "brand": meta.get("brand") or "Unknown Brand",
                "price": meta.get("price"),
                "imUrl": meta.get("imUrl"),
                "score": float(scores[idx]),
            })

        history_out: list[dict[str, Any]] = []
        if user_enc_idx is not None:
            for row in self.user_history_details.get(user_enc_idx, [])[:10]:
                asin = row["asin"]
                meta = self.product_metadata.get(asin, {})
                history_out.append({
                    "asin": asin,
                    "title": meta.get("title") or f"Amazon Electronics Product ({asin})",
                    "brand": meta.get("brand") or "Unknown Brand",
                    "rating": row["rating"],
                })

        return {
            "customer_id": cleaned_id,
            "is_existing_customer": is_existing,
            "user_enc_idx": user_enc_idx,
            "method": method,
            "top_k": k,
            "seen_count": int(len(seen_items)),
            "recommendations": items_out,
            "history": history_out,
        }


@st.cache_resource
def get_recommender() -> DemoRecommender:
    """Return a cached instance of DemoRecommender."""
    return DemoRecommender()
