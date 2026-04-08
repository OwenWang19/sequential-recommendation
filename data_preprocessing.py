"""
Download and preprocess Amazon Reviews 2023 dataset (All Beauty).
Downloads raw JSONL files directly from HuggingFace via hf_hub_download.
"""

import os
import json
import numpy as np
import pandas as pd
from collections import defaultdict
from huggingface_hub import hf_hub_download

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")


def download_from_hf():
    """Download review and metadata files from HuggingFace."""
    os.makedirs(RAW_DIR, exist_ok=True)

    print("  Downloading reviews...")
    review_path = hf_hub_download(
        repo_id="McAuley-Lab/Amazon-Reviews-2023",
        filename="raw/review_categories/All_Beauty.jsonl",
        repo_type="dataset",
        local_dir=RAW_DIR,
    )

    print("  Downloading metadata...")
    meta_path = hf_hub_download(
        repo_id="McAuley-Lab/Amazon-Reviews-2023",
        filename="raw/meta_categories/meta_All_Beauty.jsonl",
        repo_type="dataset",
        local_dir=RAW_DIR,
    )

    return review_path, meta_path


def parse_jsonl(filepath):
    """Parse JSONL file line by line."""
    data = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return data


def preprocess(min_interactions=5, max_seq_len=50):
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    # --- Download ---
    print("[1/5] Downloading data from HuggingFace...")
    review_path, meta_path = download_from_hf()

    # --- Parse reviews ---
    print("[2/5] Parsing reviews...")
    reviews = parse_jsonl(review_path)
    df = pd.DataFrame(reviews)
    df = df[["user_id", "parent_asin", "timestamp"]].dropna()
    df.columns = ["user_id", "item_id", "timestamp"]
    # timestamp may be in milliseconds
    if df["timestamp"].iloc[0] > 1e12:
        df["timestamp"] = df["timestamp"] / 1000.0
    df = df.sort_values("timestamp")
    print(f"  Raw interactions: {len(df)}")

    # --- Filter (5-core) ---
    print(f"[3/5] Filtering (min {min_interactions} interactions)...")
    for _ in range(5):
        prev_len = len(df)
        user_counts = df["user_id"].value_counts()
        item_counts = df["item_id"].value_counts()
        df = df[df["user_id"].isin(user_counts[user_counts >= min_interactions].index)]
        df = df[df["item_id"].isin(item_counts[item_counts >= min_interactions].index)]
        if len(df) == prev_len:
            break
    print(f"  Filtered interactions: {len(df)}")
    print(f"  Users: {df['user_id'].nunique()}, Items: {df['item_id'].nunique()}")

    # --- Parse metadata for categories ---
    print("[4/5] Extracting item categories...")
    meta_records = parse_jsonl(meta_path)
    item_to_cat = {}
    for rec in meta_records:
        asin = rec.get("parent_asin", "")
        cat = rec.get("main_category", "Unknown")
        if not cat:
            cat = "Unknown"
        item_to_cat[asin] = cat
    print(f"  Metadata loaded: {len(item_to_cat)} items")

    # --- Re-index ---
    print("[5/5] Building sequences and splitting...")
    user_ids = sorted(df["user_id"].unique())
    item_ids = sorted(df["item_id"].unique())
    user2idx = {u: i + 1 for i, u in enumerate(user_ids)}
    item2idx = {it: i + 1 for i, it in enumerate(item_ids)}

    cat_set = sorted(set(item_to_cat.get(it, "Unknown") for it in item_ids))
    cat2idx = {c: i + 1 for i, c in enumerate(cat_set)}

    df["user_idx"] = df["user_id"].map(user2idx)
    df["item_idx"] = df["item_id"].map(item2idx)
    df["cat_idx"] = df["item_id"].map(lambda x: cat2idx.get(item_to_cat.get(x, "Unknown"), 0))

    # Build user sequences
    user_seqs = defaultdict(list)
    user_cat_seqs = defaultdict(list)
    user_time_seqs = defaultdict(list)

    for _, row in df.iterrows():
        uid = row["user_idx"]
        user_seqs[uid].append(row["item_idx"])
        user_cat_seqs[uid].append(row["cat_idx"])
        user_time_seqs[uid].append(row["timestamp"])

    # Leave-one-out split
    train_data = {}
    val_data = {}
    test_data = {}

    num_users = len(user2idx)
    num_items = len(item2idx)
    num_cats = len(cat2idx)

    for uid in user_seqs:
        items = user_seqs[uid][-max_seq_len - 2:]
        cats = user_cat_seqs[uid][-max_seq_len - 2:]
        times = user_time_seqs[uid][-max_seq_len - 2:]

        if len(items) < 3:
            continue

        train_data[uid] = {
            "items": items[:-2],
            "cats": cats[:-2],
            "times": times[:-2],
        }
        val_data[uid] = {
            "items": items[:-1],
            "cats": cats[:-1],
            "times": times[:-1],
            "target": items[-2],
        }
        test_data[uid] = {
            "items": items,
            "cats": cats,
            "times": times,
            "target": items[-1],
        }

    # Save
    stats = {
        "num_users": num_users,
        "num_items": num_items,
        "num_cats": num_cats,
        "num_interactions": len(df),
        "max_seq_len": max_seq_len,
    }

    np.savez(
        os.path.join(PROCESSED_DIR, "dataset.npz"),
        allow_pickle=True,
        train_data=train_data,
        val_data=val_data,
        test_data=test_data,
        stats=stats,
        item2idx=item2idx,
        user2idx=user2idx,
        cat2idx=cat2idx,
    )

    print(f"\n  Dataset saved to {PROCESSED_DIR}/dataset.npz")
    print(f"  Stats: {stats}")
    return stats


if __name__ == "__main__":
    preprocess()
