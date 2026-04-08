"""
Sequential recommendation models:
1. SASRec: Self-Attentive Sequential Recommendation (Kang & McAuley, 2018)
2. SASRec+: SASRec with gated side information fusion (category + temporal)
3. GRU4Rec: GRU-based session recommendation baseline (Hidasi et al., 2016)
4. BPR-MF: Bayesian Personalized Ranking with Matrix Factorization baseline
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# SASRec
# =============================================================================

class SASRec(nn.Module):
    """
    Self-Attentive Sequential Recommendation.
    Uses causal (left-to-right) multi-head self-attention over item sequences.
    """

    def __init__(self, num_items, max_seq_len, embed_dim=64, num_heads=2,
                 num_layers=2, dropout=0.2):
        super().__init__()
        self.num_items = num_items
        self.max_seq_len = max_seq_len
        self.embed_dim = embed_dim

        # Embeddings
        self.item_emb = nn.Embedding(num_items + 1, embed_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(max_seq_len, embed_dim)
        self.emb_dropout = nn.Dropout(dropout)

        # Transformer blocks
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.layer_norm = nn.LayerNorm(embed_dim)

    def _causal_mask(self, seq_len, device):
        """Generate causal attention mask (upper triangular = -inf)."""
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
        return mask

    def forward(self, item_seq, **kwargs):
        """
        Args:
            item_seq: (B, L) item ID sequence
        Returns:
            (B, L, D) sequence representations
        """
        B, L = item_seq.shape
        device = item_seq.device

        # Embeddings
        item_emb = self.item_emb(item_seq)  # (B, L, D)
        positions = torch.arange(L, device=device).unsqueeze(0)  # (1, L)
        pos_emb = self.pos_emb(positions)  # (1, L, D)
        seq = self.emb_dropout(item_emb + pos_emb)

        # Padding mask: True where padded (item_id == 0)
        pad_mask = (item_seq == 0)  # (B, L)

        # Causal mask
        causal_mask = self._causal_mask(L, device)

        # Transformer
        out = self.transformer(seq, mask=causal_mask, src_key_padding_mask=pad_mask)
        out = self.layer_norm(out)  # (B, L, D)
        return out

    def predict(self, item_seq, candidate_items, **kwargs):
        """
        Score candidate items given a sequence.
        Args:
            item_seq: (B, L) item sequence
            candidate_items: (B, C) candidate item IDs
        Returns:
            (B, C) scores
        """
        seq_out = self.forward(item_seq, **kwargs)  # (B, L, D)
        seq_repr = seq_out[:, -1, :]  # (B, D) - last position

        cand_emb = self.item_emb(candidate_items)  # (B, C, D)
        scores = torch.bmm(cand_emb, seq_repr.unsqueeze(-1)).squeeze(-1)  # (B, C)
        return scores


# =============================================================================
# SASRec+ (with gated side-information fusion)
# =============================================================================

class GatedFusion(nn.Module):
    """Gated fusion of main embedding and side information."""

    def __init__(self, embed_dim):
        super().__init__()
        self.gate = nn.Linear(embed_dim * 2, embed_dim)
        self.transform = nn.Linear(embed_dim, embed_dim)

    def forward(self, main_emb, side_emb):
        """
        Args:
            main_emb: (B, L, D)
            side_emb: (B, L, D)
        Returns:
            (B, L, D) fused embedding
        """
        gate_input = torch.cat([main_emb, side_emb], dim=-1)
        gate = torch.sigmoid(self.gate(gate_input))
        side_transformed = self.transform(side_emb)
        return main_emb + gate * side_transformed


class SASRecPlus(nn.Module):
    """
    SASRec with gated side-information fusion.
    Incorporates item category embeddings and temporal positional encodings
    through learned gating mechanism.
    """

    def __init__(self, num_items, num_cats, max_seq_len, embed_dim=64,
                 num_heads=2, num_layers=2, dropout=0.2):
        super().__init__()
        self.num_items = num_items
        self.max_seq_len = max_seq_len
        self.embed_dim = embed_dim

        # Embeddings
        self.item_emb = nn.Embedding(num_items + 1, embed_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(max_seq_len, embed_dim)
        self.cat_emb = nn.Embedding(num_cats + 1, embed_dim, padding_idx=0)

        # Temporal encoding: project scalar time gap to embed_dim
        self.time_proj = nn.Sequential(
            nn.Linear(1, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

        # Gated fusion layers
        self.cat_fusion = GatedFusion(embed_dim)
        self.time_fusion = GatedFusion(embed_dim)

        self.emb_dropout = nn.Dropout(dropout)

        # Transformer blocks
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.layer_norm = nn.LayerNorm(embed_dim)

    def _causal_mask(self, seq_len, device):
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
        return mask

    def forward(self, item_seq, cat_seq=None, time_gaps=None, **kwargs):
        """
        Args:
            item_seq: (B, L) item IDs
            cat_seq: (B, L) category IDs
            time_gaps: (B, L) time gaps in days
        Returns:
            (B, L, D) sequence representations
        """
        B, L = item_seq.shape
        device = item_seq.device

        # Base item embedding + positional
        item_e = self.item_emb(item_seq)
        positions = torch.arange(L, device=device).unsqueeze(0)
        pos_e = self.pos_emb(positions)
        seq = item_e + pos_e

        # Gated category fusion
        if cat_seq is not None:
            cat_e = self.cat_emb(cat_seq)
            seq = self.cat_fusion(seq, cat_e)

        # Gated temporal fusion
        if time_gaps is not None:
            time_e = self.time_proj(time_gaps.unsqueeze(-1))  # (B, L, D)
            seq = self.time_fusion(seq, time_e)

        seq = self.emb_dropout(seq)

        # Masks
        pad_mask = (item_seq == 0)
        causal_mask = self._causal_mask(L, device)

        out = self.transformer(seq, mask=causal_mask, src_key_padding_mask=pad_mask)
        out = self.layer_norm(out)
        return out

    def predict(self, item_seq, candidate_items, cat_seq=None, time_gaps=None, **kwargs):
        seq_out = self.forward(item_seq, cat_seq=cat_seq, time_gaps=time_gaps)
        seq_repr = seq_out[:, -1, :]
        cand_emb = self.item_emb(candidate_items)
        scores = torch.bmm(cand_emb, seq_repr.unsqueeze(-1)).squeeze(-1)
        return scores


# =============================================================================
# GRU4Rec baseline
# =============================================================================

class GRU4Rec(nn.Module):
    """GRU-based sequential recommendation baseline."""

    def __init__(self, num_items, embed_dim=64, hidden_dim=128, num_layers=1, dropout=0.2):
        super().__init__()
        self.num_items = num_items
        self.item_emb = nn.Embedding(num_items + 1, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, hidden_dim, num_layers=num_layers,
                          batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.output_proj = nn.Linear(hidden_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, item_seq, **kwargs):
        item_e = self.item_emb(item_seq)
        item_e = self.dropout(item_e)
        gru_out, _ = self.gru(item_e)
        out = self.output_proj(gru_out)
        return out

    def predict(self, item_seq, candidate_items, **kwargs):
        seq_out = self.forward(item_seq)
        seq_repr = seq_out[:, -1, :]
        cand_emb = self.item_emb(candidate_items)
        scores = torch.bmm(cand_emb, seq_repr.unsqueeze(-1)).squeeze(-1)
        return scores


# =============================================================================
# BPR-MF baseline
# =============================================================================

class BPRMF(nn.Module):
    """Bayesian Personalized Ranking with Matrix Factorization."""

    def __init__(self, num_users, num_items, embed_dim=64):
        super().__init__()
        self.user_emb = nn.Embedding(num_users + 1, embed_dim, padding_idx=0)
        self.item_emb = nn.Embedding(num_items + 1, embed_dim, padding_idx=0)
        self.num_items = num_items

    def forward(self, user_ids, item_seq=None, **kwargs):
        """Return user embeddings."""
        return self.user_emb(user_ids)

    def predict(self, item_seq, candidate_items, user=None, **kwargs):
        """
        For BPR-MF, we ignore the sequence and just use user embedding.
        """
        user_e = self.user_emb(user)  # (B, D)
        cand_e = self.item_emb(candidate_items)  # (B, C, D)
        scores = torch.bmm(cand_e, user_e.unsqueeze(-1)).squeeze(-1)
        return scores

    def bpr_loss(self, user_ids, pos_items, neg_items):
        """BPR pairwise loss."""
        user_e = self.user_emb(user_ids)
        pos_e = self.item_emb(pos_items)
        neg_e = self.item_emb(neg_items)

        pos_score = (user_e * pos_e).sum(dim=-1)
        neg_score = (user_e * neg_e).sum(dim=-1)

        loss = -F.logsigmoid(pos_score - neg_score).mean()
        return loss
