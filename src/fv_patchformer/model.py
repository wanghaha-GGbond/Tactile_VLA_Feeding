from __future__ import annotations

import torch
import torch.nn as nn

from .config import Config
from .model_components import LearnablePositionalEncoding, PatchEmbedding, TinyCNN


class FVPatchFormer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

        self.force_dim = int(cfg.force_dim)
        self.d_model = int(cfg.d_model)

        # --- Visual branch ---
        self.visual_type = str(cfg.visual_backbone)
        self.visual_tokens_dim = self.d_model

        self._visual_is_token = False
        if self.visual_type == "swin_t":
            try:
                import torchvision.models as models

                weights = None
                if bool(cfg.visual_pretrained):
                    # This may download weights; keep off by default.
                    weights = models.Swin_T_Weights.DEFAULT
                swin = models.swin_t(weights=weights)
                self.visual_backbone = swin.features
                self.visual_norm = swin.norm
                self.visual_proj = nn.Linear(768, self.d_model)
                self._visual_is_token = True
            except Exception:
                self.visual_type = "tiny_cnn"

        if self.visual_type == "tiny_cnn":
            self.visual_backbone = TinyCNN(out_dim=self.d_model)
            self._visual_is_token = False

        # --- Tactile branch (channel-independent patching) ---
        self.patch_embed = PatchEmbedding(cfg.patch_len, cfg.patch_stride, self.d_model)
        self.pos_encoding = LearnablePositionalEncoding(self.d_model, max_len=256, dropout=cfg.dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(cfg.tactile_heads),
            dropout=float(cfg.dropout),
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.tactile_transformer = nn.TransformerEncoder(enc_layer, num_layers=int(cfg.tactile_layers))

        # --- Cross-modal fusion (tactile queries -> visual key/value) ---
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.d_model,
            num_heads=4,
            dropout=float(cfg.dropout),
            batch_first=True,
        )
        self.fusion_norm = nn.LayerNorm(self.d_model)

        # --- Prediction head ---
        self.head = nn.Sequential(
            nn.Linear(self.d_model * (self.force_dim + 1), 256),
            nn.ReLU(inplace=True),
            nn.Dropout(float(cfg.dropout)),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(float(cfg.dropout)),
            nn.Linear(64, 1),
        )

    def forward(self, tactile: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        # tactile: (B, W, 13)
        # image: (B, 3, 224, 224)
        b = tactile.shape[0]

        # Visual tokens
        if self._visual_is_token:
            v = self.visual_backbone(image)  # (B,H,W,C)
            v = self.visual_norm(v)
            v = v.reshape(b, -1, v.shape[-1])  # (B, N, 768)
            v_emb = self.visual_proj(v)  # (B, N, D)
            v_global = v_emb.mean(dim=1)  # (B, D)
        else:
            v_global = self.visual_backbone(image)  # (B, D)
            # single token
            v_emb = v_global.unsqueeze(1)  # (B, 1, D)

        # Tactile channel-independent patching
        # reshape to (B*C, 1, W)
        t = tactile.permute(0, 2, 1)  # (B, C, W)
        t = t.reshape(b * self.force_dim, 1, t.shape[-1])

        t_emb = self.patch_embed(t)  # (B*C, P, D)
        t_emb = self.pos_encoding(t_emb)
        t_out = self.tactile_transformer(t_emb)  # (B*C, P, D)
        t_pool = t_out.mean(dim=1)  # (B*C, D)
        t_channels = t_pool.view(b, self.force_dim, self.d_model)  # (B, C, D)

        # Cross-attention
        attn_out, _ = self.cross_attn(query=t_channels, key=v_emb, value=v_emb)
        fused = self.fusion_norm(t_channels + attn_out)  # (B, C, D)

        flat = fused.reshape(b, -1)  # (B, C*D)
        final_vec = torch.cat([flat, v_global], dim=1)  # (B, (C+1)*D)
        logits = self.head(final_vec)
        return logits


class FocalLossWithLogits(nn.Module):
    def __init__(self, gamma: float = 2.0, pos_weight: float | None = None):
        super().__init__()
        self.gamma = float(gamma)
        self.register_buffer(
            "pos_weight_tensor",
            torch.tensor([float(pos_weight)]) if pos_weight is not None else torch.tensor([1.0]),
        )
        self.use_pos_weight = pos_weight is not None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.view_as(logits)
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none",
            pos_weight=self.pos_weight_tensor if self.use_pos_weight else None,
        )
        p = torch.sigmoid(logits)
        pt = targets * p + (1.0 - targets) * (1.0 - p)
        loss = bce * ((1.0 - pt).clamp(min=0.0) ** self.gamma)
        return loss.mean()


@torch.no_grad()
def mc_dropout_predict(model: nn.Module, tactile: torch.Tensor, image: torch.Tensor, mc_samples: int = 10):
    """Monte Carlo dropout inference.

    Returns:
      mean_prob: (B,1)
      var_prob:  (B,1)
    """
    model.train()  # keep dropout on
    probs = []
    for _ in range(int(mc_samples)):
        logits = model(tactile, image)
        probs.append(torch.sigmoid(logits))
    stack = torch.stack(probs, dim=0)
    return stack.mean(dim=0), stack.var(dim=0)
