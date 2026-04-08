"""
PyTorch Dataset for sequential recommendation.
Handles padding, negative sampling, and temporal encoding.
"""

import numpy as np
import torch
from torch.utils.data import Dataset


class SeqRecDataset(Dataset):
    """
    Sequential recommendation dataset with negative sampling.

    For each user, the input is a sequence of items they interacted with.
    The target is the next item in the sequence.
    Negative samples are drawn from items the user hasn't interacted with.
    """

    def __init__(self, data_dict, num_items, num_cats, max_seq_len, num_neg=1, mode="train"):
        """
        Args:
            data_dict: dict[uid] -> {items, cats, times, target (for val/test)}
            num_items: total number of items
            num_cats: total number of categories
            max_seq_len: maximum sequence length
            num_neg: number of negative samples per positive
            mode: 'train', 'val', or 'test'
        """
        self.num_items = num_items
        self.num_cats = num_cats
        self.max_seq_len = max_seq_len
        self.num_neg = num_neg
        self.mode = mode

        self.users = []
        self.sequences = []
        self.cat_sequences = []
        self.time_sequences = []
        self.targets = []
        self.user_item_sets = {}

        for uid, seq_data in data_dict.items():
            items = seq_data["items"]
            cats = seq_data["cats"]
            times = seq_data["times"]

            self.user_item_sets[uid] = set(items)

            if mode == "train":
                # For training: each subsequence ending at position t predicts item at t+1
                for t in range(1, len(items)):
                    self.users.append(uid)
                    self.sequences.append(items[:t])
                    self.cat_sequences.append(cats[:t])
                    self.time_sequences.append(times[:t])
                    self.targets.append(items[t])
            else:
                # For val/test: use full sequence, predict target
                self.users.append(uid)
                self.sequences.append(items)
                self.cat_sequences.append(cats)
                self.time_sequences.append(times)
                self.targets.append(seq_data["target"])

    def __len__(self):
        return len(self.sequences)

    def _pad_sequence(self, seq, max_len, pad_value=0):
        """Left-pad sequence to max_len."""
        seq = seq[-max_len:]  # truncate from left if too long
        pad_len = max_len - len(seq)
        return [pad_value] * pad_len + seq

    def _get_time_encoding(self, times):
        """Convert timestamps to relative time gaps."""
        if len(times) <= 1:
            return [0] * len(times)
        gaps = []
        for i in range(len(times)):
            if i == 0:
                gaps.append(0)
            else:
                # Time gap in days, capped at 365
                gap = min((times[i] - times[i - 1]) / 86400.0, 365.0)
                gaps.append(gap)
        return gaps

    def _sample_negatives(self, uid, num_neg):
        """Sample items not in user's history."""
        user_items = self.user_item_sets.get(uid, set())
        negs = []
        while len(negs) < num_neg:
            neg = np.random.randint(1, self.num_items + 1)
            if neg not in user_items:
                negs.append(neg)
        return negs

    def __getitem__(self, idx):
        uid = self.users[idx]
        items = self._pad_sequence(self.sequences[idx], self.max_seq_len)
        cats = self._pad_sequence(self.cat_sequences[idx], self.max_seq_len)
        time_gaps = self._get_time_encoding(self.time_sequences[idx])
        time_gaps = self._pad_sequence(time_gaps, self.max_seq_len, pad_value=0.0)
        target = self.targets[idx]

        result = {
            "user": torch.tensor(uid, dtype=torch.long),
            "items": torch.tensor(items, dtype=torch.long),
            "cats": torch.tensor(cats, dtype=torch.long),
            "time_gaps": torch.tensor(time_gaps, dtype=torch.float),
            "target": torch.tensor(target, dtype=torch.long),
        }

        if self.mode == "train":
            negs = self._sample_negatives(uid, self.num_neg)
            result["negatives"] = torch.tensor(negs, dtype=torch.long)

        if self.mode in ("val", "test"):
            # Sample 99 negatives for ranking evaluation
            negs = self._sample_negatives(uid, 99)
            result["neg_candidates"] = torch.tensor(negs, dtype=torch.long)

        return result
