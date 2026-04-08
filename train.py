"""
Training and evaluation pipeline for sequential recommendation models.
Supports: SASRec, SASRec+, GRU4Rec, BPR-MF
"""

import os
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from models import SASRec, SASRecPlus, GRU4Rec, BPRMF
from dataset import SeqRecDataset


def parse_args():
    parser = argparse.ArgumentParser(description="Train Sequential Recommendation Models")

    # Model
    parser.add_argument("--model", type=str, default="sasrec_plus",
                        choices=["sasrec", "sasrec_plus", "gru4rec", "bprmf"])
    parser.add_argument("--embed_dim", type=int, default=64)
    parser.add_argument("--num_heads", type=int, default=2)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--max_seq_len", type=int, default=50)

    # Training
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--num_neg", type=int, default=1)

    # Negative sampling strategy for training
    parser.add_argument("--neg_strategy", type=str, default="uniform",
                        choices=["uniform", "popular"])

    # Misc
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--data_path", type=str, default="data/processed/dataset.npz")
    parser.add_argument("--save_dir", type=str, default="checkpoints")

    return parser.parse_args()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_str):
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    return torch.device(device_str)


def load_data(data_path):
    """Load preprocessed dataset."""
    data = np.load(data_path, allow_pickle=True)
    train_data = data["train_data"].item()
    val_data = data["val_data"].item()
    test_data = data["test_data"].item()
    stats = data["stats"].item()
    return train_data, val_data, test_data, stats


def build_model(args, stats):
    """Instantiate model based on args."""
    if args.model == "sasrec":
        return SASRec(
            num_items=stats["num_items"],
            max_seq_len=args.max_seq_len,
            embed_dim=args.embed_dim,
            num_heads=args.num_heads,
            num_layers=args.num_layers,
            dropout=args.dropout,
        )
    elif args.model == "sasrec_plus":
        return SASRecPlus(
            num_items=stats["num_items"],
            num_cats=stats["num_cats"],
            max_seq_len=args.max_seq_len,
            embed_dim=args.embed_dim,
            num_heads=args.num_heads,
            num_layers=args.num_layers,
            dropout=args.dropout,
        )
    elif args.model == "gru4rec":
        return GRU4Rec(
            num_items=stats["num_items"],
            embed_dim=args.embed_dim,
            hidden_dim=args.embed_dim * 2,
            num_layers=args.num_layers,
            dropout=args.dropout,
        )
    elif args.model == "bprmf":
        return BPRMF(
            num_users=stats["num_users"],
            num_items=stats["num_items"],
            embed_dim=args.embed_dim,
        )
    else:
        raise ValueError(f"Unknown model: {args.model}")


def train_epoch_seq(model, dataloader, optimizer, device, model_name):
    """Train one epoch for sequence-based models (SASRec, SASRec+, GRU4Rec)."""
    model.train()
    total_loss = 0
    num_batches = 0

    for batch in tqdm(dataloader, desc="Training", leave=False):
        items = batch["items"].to(device)
        target = batch["target"].to(device)
        negatives = batch["negatives"].to(device)

        kwargs = {}
        if model_name == "sasrec_plus":
            kwargs["cat_seq"] = batch["cats"].to(device)
            kwargs["time_gaps"] = batch["time_gaps"].to(device)

        # Forward: get sequence representation at last position
        seq_out = model(items, **kwargs)
        seq_repr = seq_out[:, -1, :]  # (B, D)

        # Positive & negative scores
        pos_emb = model.item_emb(target)  # (B, D)
        neg_emb = model.item_emb(negatives.squeeze(-1))  # (B, D)

        pos_score = (seq_repr * pos_emb).sum(dim=-1)
        neg_score = (seq_repr * neg_emb).sum(dim=-1)

        # BPR loss
        loss = -F.logsigmoid(pos_score - neg_score).mean()

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


def train_epoch_bprmf(model, dataloader, optimizer, device):
    """Train one epoch for BPR-MF."""
    model.train()
    total_loss = 0
    num_batches = 0

    for batch in tqdm(dataloader, desc="Training", leave=False):
        users = batch["user"].to(device)
        target = batch["target"].to(device)
        negatives = batch["negatives"].squeeze(-1).to(device)

        loss = model.bpr_loss(users, target, negatives)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


@torch.no_grad()
def evaluate(model, dataloader, device, model_name, ks=(5, 10, 20)):
    """
    Evaluate model with ranking metrics.
    For each user: rank target item among 99 random negatives + 1 positive.
    """
    model.eval()
    metrics = {f"Recall@{k}": [] for k in ks}
    metrics.update({f"NDCG@{k}": [] for k in ks})
    metrics.update({f"HR@{k}": [] for k in ks})

    for batch in tqdm(dataloader, desc="Evaluating", leave=False):
        items = batch["items"].to(device)
        target = batch["target"].to(device)  # (B,)
        neg_candidates = batch["neg_candidates"].to(device)  # (B, 99)

        # Candidates = [target] + negatives -> (B, 100)
        candidates = torch.cat([target.unsqueeze(1), neg_candidates], dim=1)

        kwargs = {}
        if model_name == "sasrec_plus":
            kwargs["cat_seq"] = batch["cats"].to(device)
            kwargs["time_gaps"] = batch["time_gaps"].to(device)
        if model_name == "bprmf":
            kwargs["user"] = batch["user"].to(device)

        # Get scores
        scores = model.predict(items, candidates, **kwargs)  # (B, 100)

        # Rank: position of the target item (index 0) in sorted scores
        _, indices = scores.sort(dim=-1, descending=True)
        # Find where index 0 (the target) ended up
        ranks = (indices == 0).nonzero(as_tuple=True)[1].cpu().numpy() + 1  # 1-indexed

        for k in ks:
            for rank in ranks:
                hit = int(rank <= k)
                metrics[f"HR@{k}"].append(hit)
                metrics[f"Recall@{k}"].append(hit)  # With 1 positive, Recall@K == HR@K
                ndcg = 1.0 / np.log2(rank + 1) if rank <= k else 0.0
                metrics[f"NDCG@{k}"].append(ndcg)

    return {k: np.mean(v) for k, v in metrics.items()}


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    print(f"Device: {device}")
    print(f"Model: {args.model}")

    # Load data
    train_data, val_data, test_data, stats = load_data(args.data_path)
    print(f"Stats: {stats}")

    num_items = stats["num_items"]
    num_cats = stats["num_cats"]

    # Datasets
    train_ds = SeqRecDataset(train_data, num_items, num_cats, args.max_seq_len,
                             num_neg=args.num_neg, mode="train")
    val_ds = SeqRecDataset(val_data, num_items, num_cats, args.max_seq_len, mode="val")
    test_ds = SeqRecDataset(test_data, num_items, num_cats, args.max_seq_len, mode="test")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=0)

    # Model
    model = build_model(args, stats).to(device)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {num_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5,
                                                            patience=5)

    # Training loop
    os.makedirs(args.save_dir, exist_ok=True)
    best_val_ndcg = 0
    patience_counter = 0
    history = {"train_loss": [], "val_metrics": [], "test_metrics": None}

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        # Train
        if args.model == "bprmf":
            train_loss = train_epoch_bprmf(model, train_loader, optimizer, device)
        else:
            train_loss = train_epoch_seq(model, train_loader, optimizer, device, args.model)

        # Validate
        val_metrics = evaluate(model, val_loader, device, args.model)
        scheduler.step(val_metrics["NDCG@10"])

        elapsed = time.time() - t0
        history["train_loss"].append(train_loss)
        history["val_metrics"].append(val_metrics)

        print(f"Epoch {epoch:3d} | Loss: {train_loss:.4f} | "
              f"HR@10: {val_metrics['HR@10']:.4f} | NDCG@10: {val_metrics['NDCG@10']:.4f} | "
              f"Recall@20: {val_metrics['Recall@20']:.4f} | {elapsed:.1f}s")

        # Early stopping
        if val_metrics["NDCG@10"] > best_val_ndcg:
            best_val_ndcg = val_metrics["NDCG@10"]
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(args.save_dir, f"{args.model}_best.pt"))
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

    # Test
    print("\n--- Test Results ---")
    model.load_state_dict(torch.load(os.path.join(args.save_dir, f"{args.model}_best.pt"),
                                      weights_only=True))
    test_metrics = evaluate(model, test_loader, device, args.model)
    history["test_metrics"] = test_metrics

    for k, v in sorted(test_metrics.items()):
        print(f"  {k}: {v:.4f}")

    # Save history
    # Convert numpy values to float for JSON serialization
    def to_serializable(obj):
        if isinstance(obj, dict):
            return {k: to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [to_serializable(v) for v in obj]
        elif isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        return obj

    history_path = os.path.join(args.save_dir, f"{args.model}_history.json")
    with open(history_path, "w") as f:
        json.dump(to_serializable(history), f, indent=2)
    print(f"\nHistory saved to {history_path}")


if __name__ == "__main__":
    main()
