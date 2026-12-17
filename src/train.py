"""Training and evaluation pipeline for NeuMF with BPR loss (Experiment 5)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.model import NeuMF


def bpr_loss(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> torch.Tensor:
    """Bayesian Personalized Ranking pairwise loss."""
    return -F.logsigmoid(pos_scores - neg_scores).mean()


def items_by_user(part: pd.DataFrame) -> dict[int, np.ndarray]:
    """Group item indices by user index."""
    return {int(u): g.to_numpy() for u, g in part.groupby("user")["item"]}


def build_blocked_set(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    n_items: int,
) -> set[int]:
    """Encode all known positive/train user-item pairs to prevent false negatives."""
    blocked_df = pd.concat(
        [
            train[["user", "item"]],
            val.loc[val["label"] == 1, ["user", "item"]],
            test.loc[test["label"] == 1, ["user", "item"]],
        ],
        ignore_index=True,
    )
    users = blocked_df["user"].to_numpy(dtype=np.int64)
    items = blocked_df["item"].to_numpy(dtype=np.int64)
    return set((users * n_items + items).tolist())


def make_bpr_examples(
    positive_df: pd.DataFrame,
    n_items: int,
    blocked_set: set[int],
    n_neg: int = 2,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample (user, pos_item, neg_item) triplets for BPR training."""
    if rng is None:
        rng = np.random.default_rng(42)

    users: list[int] = []
    pos_items: list[int] = []
    neg_items: list[int] = []

    positive_pairs = positive_df[["user", "item"]].to_numpy(dtype=np.int64)
    for u, pos_i in positive_pairs:
        selected: set[int] = set()
        while len(selected) < n_neg:
            neg_i = int(rng.integers(0, n_items))
            pair = int(u) * n_items + neg_i
            if pair not in blocked_set and neg_i != int(pos_i):
                selected.add(neg_i)

        for neg_i in selected:
            users.append(int(u))
            pos_items.append(int(pos_i))
            neg_items.append(neg_i)

    return (
        np.asarray(users, dtype=np.int64),
        np.asarray(pos_items, dtype=np.int64),
        np.asarray(neg_items, dtype=np.int64),
    )


def make_bpr_loader(
    users: np.ndarray,
    pos_items: np.ndarray,
    neg_items: np.ndarray,
    batch_size: int = 4096,
    shuffle: bool = True,
) -> DataLoader:
    """Create a DataLoader over BPR triplets."""
    dataset = TensorDataset(
        torch.tensor(users, dtype=torch.long),
        torch.tensor(pos_items, dtype=torch.long),
        torch.tensor(neg_items, dtype=torch.long),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def evaluate(
    score_fn: Callable[[np.ndarray], np.ndarray],
    target: pd.DataFrame,
    history: pd.DataFrame,
    users: np.ndarray,
    ks: tuple[int, ...] = (5, 10),
    batch: int = 16,
) -> dict[str, float]:
    """Rank the full product catalogue for each user and compute Precision/Recall/NDCG@K."""
    relevant = items_by_user(target[target["label"] == 1])
    seen = items_by_user(history)

    eval_users = np.array([u for u in users if int(u) in relevant])
    if len(eval_users) == 0:
        raise ValueError("No users have relevant products in the target dataset.")

    totals = {
        f"{metric}@{k}": 0.0
        for k in ks
        for metric in ("precision", "recall", "ndcg")
    }
    max_k = max(ks)
    discount = 1.0 / np.log2(np.arange(2, max_k + 2))

    for start in range(0, len(eval_users), batch):
        chunk = eval_users[start : start + batch]
        scores = np.array(score_fn(chunk), dtype="float32")

        for row, u in enumerate(chunk):
            scores[row, seen.get(int(u), [])] = -np.inf
            best = np.argpartition(-scores[row], max_k - 1)[:max_k]
            best = best[np.argsort(-scores[row][best])]

            hits = np.isin(best, relevant[int(u)]).astype(float)
            n_rel = len(relevant[int(u)])

            for k in ks:
                h = hits[:k]
                totals[f"precision@{k}"] += float(h.sum() / k)
                totals[f"recall@{k}"] += float(h.sum() / n_rel)
                dcg = float((h * discount[:k]).sum())
                ideal_dcg = float(discount[: min(n_rel, k)].sum())
                totals[f"ndcg@{k}"] += dcg / ideal_dcg

    return {name: value / len(eval_users) for name, value in totals.items()}


@torch.no_grad()
def score_users_full_catalogue(
    model: NeuMF,
    users: np.ndarray,
    n_items: int,
    device: str | torch.device,
    chunk: int = 500_000,
) -> np.ndarray:
    """Score all items for a batch of users."""
    model.eval()
    u = torch.as_tensor(users, dtype=torch.long, device=device).repeat_interleave(n_items)
    i = torch.arange(n_items, device=device).repeat(len(users))

    out = torch.cat([model(u[s : s + chunk], i[s : s + chunk]) for s in range(0, len(u), chunk)])
    return out.view(len(users), n_items).cpu().numpy()


def train_experiment5(
    data_dir: str | Path,
    output_path: str | Path = "artifacts/neumf.pt",
    epochs: int = 20,
    n_neg: int = 2,
    batch_size: int = 4096,
    lr: float = 1e-3,
    weight_decay: float = 1e-6,
    patience: int = 3,
    seed: int = 42,
) -> dict:
    """Train NeuMF with BPR loss (Experiment 5 configuration) and save best checkpoint."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data_path = Path(data_dir)
    train = pd.read_parquet(data_path / "train.parquet")
    val = pd.read_parquet(data_path / "validation.parquet")
    test = pd.read_parquet(data_path / "test.parquet")

    n_users = int(max(train["user"].max(), val["user"].max(), test["user"].max()) + 1)
    n_items = int(max(train["item"].max(), val["item"].max(), test["item"].max()) + 1)

    train_positive = train[train["label"] == 1].copy()
    val_positive = val[val["label"] == 1].copy()
    blocked_set = build_blocked_set(train, val, test, n_items)

    val_users = rng.choice(n_users, size=min(2000, n_users), replace=False)

    model = NeuMF(
        n_users=n_users,
        n_items=n_items,
        gmf_dim=32,
        mlp_dim=32,
        layers=(64, 32, 16),
        dropout=0.2,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    val_u, val_pos, val_neg = make_bpr_examples(val_positive, n_items, blocked_set, n_neg=n_neg, rng=rng)
    val_loader = make_bpr_loader(val_u, val_pos, val_neg, batch_size=batch_size, shuffle=False)

    best_ndcg = -1.0
    wait = 0
    history: list[dict[str, float]] = []
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        tr_u, tr_pos, tr_neg = make_bpr_examples(train_positive, n_items, blocked_set, n_neg=n_neg, rng=rng)
        train_loader = make_bpr_loader(tr_u, tr_pos, tr_neg, batch_size=batch_size, shuffle=True)

        total_loss = 0.0
        total_count = 0
        for u, pos_i, neg_i in train_loader:
            u, pos_i, neg_i = u.to(device), pos_i.to(device), neg_i.to(device)
            optimizer.zero_grad()
            loss = bpr_loss(model(u, pos_i), model(u, neg_i))
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(u)
            total_count += len(u)

        train_loss = total_loss / total_count

        model.eval()
        val_loss_sum = 0.0
        val_count = 0
        with torch.no_grad():
            for u, pos_i, neg_i in val_loader:
                u, pos_i, neg_i = u.to(device), pos_i.to(device), neg_i.to(device)
                loss = bpr_loss(model(u, pos_i), model(u, neg_i))
                val_loss_sum += loss.item() * len(u)
                val_count += len(u)
        val_loss = val_loss_sum / val_count

        ndcg = evaluate(
            lambda chunk: score_users_full_catalogue(model, chunk, n_items, device),
            val,
            train,
            val_users,
            ks=(10,),
        )["ndcg@10"]

        history.append({
            "epoch": epoch,
            "train_bpr_loss": train_loss,
            "val_bpr_loss": val_loss,
            "val_ndcg10": ndcg,
        })
        print(
            f"Epoch {epoch:02d} | Train BPR Loss: {train_loss:.4f} | "
            f"Val BPR Loss: {val_loss:.4f} | NDCG@10: {ndcg:.4f}"
        )

        if ndcg > best_ndcg:
            best_ndcg = ndcg
            wait = 0
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "experiment_name": "Experiment_5_NeuMF_BPR_2to1",
                "model_type": "NeuMF",
                "config": {
                    "gmf_dim": 32,
                    "mlp_dim": 32,
                    "layers": (64, 32, 16),
                    "dropout": 0.2,
                    "loss": "BPR",
                    "negative_sampling": f"{n_neg}:1",
                    "learning_rate": lr,
                    "weight_decay": weight_decay,
                },
                "val_ndcg10": float(ndcg),
                "best_epoch": int(epoch),
            }
            torch.save(checkpoint, out_file)
        else:
            wait += 1
            if wait >= patience:
                print("Early stopping triggered.")
                break

    return {"best_val_ndcg10": best_ndcg, "history": history, "output_path": str(out_file)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Experiment 5 NeuMF BPR model.")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory with 10core parquet files.")
    parser.add_argument("--output-path", type=str, default="artifacts/neumf.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--n-neg", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--patience", type=int, default=3)
    args = parser.parse_args()

    train_experiment5(
        data_dir=args.data_dir,
        output_path=args.output_path,
        epochs=args.epochs,
        n_neg=args.n_neg,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
    )


if __name__ == "__main__":
    main()
