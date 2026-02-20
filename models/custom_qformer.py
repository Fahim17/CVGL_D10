import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict

class TransformerFFN(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class DualCrossQFormerLayer(nn.Module):
    """
    One Q-Former layer:
      - shared self-attention (applied to query tokens)
      - cross-attn A (query <- image A keys/values)
      - cross-attn B (query <- image B keys/values)
      - shared feed-forward
    """
    def __init__(self, dim, num_heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.dim = dim

        # Shared self-attention (same weights for both input types)
        self.self_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)

        # Cross-attention for type A and B (separate modules)
        self.cross_attn_A = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.cross_attn_B = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.norm2_A = nn.LayerNorm(dim)
        self.norm2_B = nn.LayerNorm(dim)

        # Shared feed-forward / MLP
        hidden_dim = int(dim * mlp_ratio)
        self.ffn = TransformerFFN(dim, hidden_dim, dropout)
        self.norm3 = nn.LayerNorm(dim)

    def forward_self_attn(self, q_tokens):
        # q_tokens: (batch, n_queries, dim)
        q = q_tokens
        # MultiheadAttention with batch_first expects (batch, seq, dim)
        attn_out, _ = self.self_attn(q, q, q)
        q = q + attn_out
        q = self.norm1(q)
        return q

    def forward_cross_attn(self, q_tokens, img_feats, which: str):
        # q_tokens: (batch, n_queries, dim)
        # img_feats: (batch, n_patches, dim)
        if img_feats is None:
            # No image provided (skip)
            return q_tokens

        if which == 'A':
            attn_mod = self.cross_attn_A
            ln = self.norm2_A
        elif which == 'B':
            attn_mod = self.cross_attn_B
            ln = self.norm2_B
        else:
            raise ValueError("which must be 'A' or 'B'")

        # Cross-attention: queries = q_tokens, keys/values = image features
        attn_out, _ = attn_mod(q_tokens, img_feats, img_feats)
        q = q_tokens + attn_out
        q = ln(q)
        return q

    def forward_ffn(self, q_tokens):
        x = q_tokens
        x = x + self.ffn(x)
        x = self.norm3(x)
        return x

    def forward(self, q_tokens, img_feats: Optional[torch.Tensor], which: str):
        """
        Forward one layer for a particular input type ('A' or 'B'):
          - shared self-attn (same weights no matter which type)
          - type-specific cross-attn
          - shared FFN
        """
        q = self.forward_self_attn(q_tokens)
        q = self.forward_cross_attn(q, img_feats, which)
        q = self.forward_ffn(q)
        return q

class DualCrossQFormer(nn.Module):
    """
    Multi-layer Q-Former with:
      - separate learnable query tokens for input type A and B
      - per-layer: shared self-attn + separate cross-attn modules (A/B)
    """
    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 6,
        num_queries_A: int = 32,
        num_queries_B: int = 32,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.dim = dim
        self.num_layers = num_layers

        # Learnable queries for both input types
        self.query_tokens_A = nn.Parameter(torch.randn(1, num_queries_A, dim))
        self.query_tokens_B = nn.Parameter(torch.randn(1, num_queries_B, dim))

        # Per-layer blocks (each layer contains shared self-attn and two cross-attns)
        self.layers = nn.ModuleList([
            DualCrossQFormerLayer(dim=dim, num_heads=num_heads, mlp_ratio=mlp_ratio, dropout=dropout)
            for _ in range(num_layers)
        ])

        # Optional final layer norm
        self.final_ln_A = nn.LayerNorm(dim)
        self.final_ln_B = nn.LayerNorm(dim)

    def forward_single(self, img_feats: Optional[torch.Tensor], which: str):
        """
        Process a single image set (A or B).
        img_feats: (batch, n_patches, dim) or None
        which: 'A' or 'B'
        """
        assert which in ('A', 'B')
        b = img_feats.shape[0] if img_feats is not None else None

        # expand queries to batch
        if which == 'A':
            q = self.query_tokens_A.expand(b, -1, -1).clone()
        else:
            q = self.query_tokens_B.expand(b, -1, -1).clone()

        # pass through layers
        for layer in self.layers:
            q = layer(q, img_feats, which)

        q = self.final_ln_A(q) if which == 'A' else self.final_ln_B(q)
        return q  # (batch, n_queries, dim)

    def forward(self, img_feats_A: Optional[torch.Tensor] = None, img_feats_B: Optional[torch.Tensor] = None
               ) -> Dict[str, Optional[torch.Tensor]]:
        """
        Forward can accept either or both image sets.
        - img_feats_A: (batch, n_patches_A, dim) or None
        - img_feats_B: (batch, n_patches_B, dim) or None
        Returns a dict: {'A': outA_or_None, 'B': outB_or_None}
        """
        outA = outB = None
        if img_feats_A is not None:
            outA = self.forward_single(img_feats_A, which='A')
        if img_feats_B is not None:
            outB = self.forward_single(img_feats_B, which='B')
        return {'A': outA, 'B': outB}
