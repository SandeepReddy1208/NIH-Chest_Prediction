import math
from typing import Tuple

import torch
from torch import nn
import timm


class FeedForwardNetwork(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: int, drop: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, N, C)
        return self.net(x)


class QVTLayers(nn.Module):
    """
    Query-based Vision Transformer head.

    - Maintains a small set of learnable query tokens
    - Each layer applies cross-attention over patch tokens from the backbone
    - Followed by a feed-forward network with residuals and LayerNorm
    """

    def __init__(
        self,
        embed_dim: int,
        num_queries: int = 8,
        num_layers: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        attn_drop: float = 0.0,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_queries = num_queries
        self.query_tokens = nn.Parameter(torch.randn(1, num_queries, embed_dim) * 0.02)

        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            layer = nn.ModuleDict(
                {
                    "ln_q": nn.LayerNorm(embed_dim),
                    "ln_kv": nn.LayerNorm(embed_dim),
                    "attn": nn.MultiheadAttention(
                        embed_dim=embed_dim,
                        num_heads=num_heads,
                        dropout=attn_drop,
                        batch_first=True,
                    ),
                    "ffn": FeedForwardNetwork(embed_dim, int(embed_dim * mlp_ratio), drop=drop),
                    "ln_ffn": nn.LayerNorm(embed_dim),
                    "drop_path_attn": nn.Dropout(drop),
                    "drop_path_ffn": nn.Dropout(drop),
                }
            )
            self.layers.append(layer)

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            patch_tokens: (B, T, C) tokens from backbone
        Returns:
            queries: (B, num_queries, C) refined query embeddings
        """
        batch_size = patch_tokens.shape[0]
        queries = self.query_tokens.expand(batch_size, -1, -1)  # (B, Q, C)

        for layer in self.layers:
            q = layer["ln_q"](queries)
            kv = layer["ln_kv"](patch_tokens)
            attn_out, _ = layer["attn"](q, kv, kv, need_weights=False)
            queries = queries + layer["drop_path_attn"](attn_out)
            ffn_out = layer["ffn"](layer["ln_ffn"](queries))
            queries = queries + layer["drop_path_ffn"](ffn_out)

        return queries


class HybridSwinQVT(nn.Module):
    """
    Hybrid model: Swin Transformer backbone + QVT head for classification.

    - Backbone: timm Swin variant (features_only=True) to get final stage feature map
    - Tokens: flatten spatial map into sequence of patch tokens
    - QVT head: learnable queries attend over patch tokens via cross-attention
    - Classifier: mean-pooled queries -> classification logits
    """

    def __init__(
        self,
        num_classes: int,
        backbone_name: str = "swin_tiny_patch4_window7_224",
        pretrained: bool = True,
        qvt_num_queries: int = 8,
        qvt_num_layers: int = 2,
        qvt_num_heads: int = 8,
        qvt_mlp_ratio: float = 4.0,
        drop_rate: float = 0.1,
        attn_drop_rate: float = 0.0,
        init_scale: float = 1.0,
    ) -> None:
        super().__init__()
        # Create Swin backbone with feature maps
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(-1,),  # last feature map only
        )
        feature_info = self.backbone.feature_info
        self.embed_dim = feature_info[-1]["num_chs"]

        self.qvt = QVTLayers(
            embed_dim=self.embed_dim,
            num_queries=qvt_num_queries,
            num_layers=qvt_num_layers,
            num_heads=qvt_num_heads,
            mlp_ratio=qvt_mlp_ratio,
            attn_drop=attn_drop_rate,
            drop=drop_rate,
        )

        self.norm_tokens = nn.LayerNorm(self.embed_dim)
        self.head = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(self.embed_dim, num_classes),
        )

        self.apply(self._init_weights)
        if init_scale != 1.0:
            self._scale_last_layers(init_scale)

    def _scale_last_layers(self, scale: float) -> None:
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                m.weight.data.mul_(scale)
                if m.bias is not None:
                    m.bias.data.mul_(scale)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.zeros_(m.bias)
            nn.init.ones_(m.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Extract final stage feature map
        feats = self.backbone(x)[0]  # (B, C, H, W)
        b, c, h, w = feats.shape
        tokens = feats.flatten(2).transpose(1, 2)  # (B, T=H*W, C)
        tokens = self.norm_tokens(tokens)

        queries = self.qvt(tokens)  # (B, Q, C)
        pooled = queries.mean(dim=1)  # (B, C)
        logits = self.head(pooled)  # (B, num_classes)
        return logits


def build_model(num_classes: int, backbone_name: str = "swin_tiny_patch4_window7_224", pretrained: bool = True) -> nn.Module:
    return HybridSwinQVT(num_classes=num_classes, backbone_name=backbone_name, pretrained=pretrained) 