from __future__ import annotations

import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import Config
from .dataset import DatasetConfig, Hdf5SlipWindowDataset, estimate_pos_fraction
from .model import FVPatchFormer, FocalLossWithLogits


def train(cfg: Config) -> None:
    cfg.ensure_dirs()
    device = torch.device(cfg.device)

    ds_cfg = DatasetConfig(
        window_size=cfg.window_size,
        stride=cfg.stride,
        label_mode=cfg.label_mode,
        lookahead=cfg.lookahead,
    )

    train_set = Hdf5SlipWindowDataset(
        cfg.data_path,
        split="train",
        split_ratio=float(cfg.split_ratio),
        cfg=ds_cfg,
        seed=int(cfg.split_seed),
    )
    val_set = Hdf5SlipWindowDataset(
        cfg.data_path,
        split="val",
        split_ratio=float(cfg.split_ratio),
        cfg=ds_cfg,
        seed=int(cfg.split_seed),
    )

    # Estimate imbalance to set pos_weight
    pos_frac = estimate_pos_fraction(train_set, max_samples=20000)
    val_pos_frac = estimate_pos_fraction(val_set, max_samples=20000)
    pos_weight = (1.0 - pos_frac) / max(pos_frac, 1e-6)

    train_loader = DataLoader(
        train_set,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(cfg.num_workers > 0),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(cfg.num_workers > 0),
    )

    model = FVPatchFormer(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.learning_rate),
        weight_decay=float(cfg.weight_decay),
    )

    if cfg.use_focal_loss:
        criterion = FocalLossWithLogits(gamma=cfg.focal_gamma, pos_weight=float(pos_weight))
    else:
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([float(pos_weight)], device=device))

    def run_eval() -> tuple[float, float]:
        model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for tactile, image, y in val_loader:
                tactile = tactile.to(device, non_blocking=True)
                image = image.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True).view(-1, 1)
                logits = model(tactile, image)
                loss = criterion(logits, y)
                total_loss += float(loss.item()) * int(y.shape[0])
                pred = (torch.sigmoid(logits) > 0.5).to(y.dtype)
                correct += int((pred == y).sum().item())
                total += int(y.numel())
        return total_loss / max(1, total), correct / max(1, total)

    print(
        "Dataset split: episode-level within the same HDF5 | "
        f"split_ratio={cfg.split_ratio} seed={cfg.split_seed}"
    )
    print(
        f"Episodes: train={len(getattr(train_set, 'episodes', []))}, "
        f"val={len(getattr(val_set, 'episodes', []))}"
    )
    print(f"Windows: train={len(train_set)}, val={len(val_set)}")
    print(
        f"Pos fraction (estimated): train={pos_frac:.3f}, val={val_pos_frac:.3f} | "
        f"pos_weight={pos_weight:.2f}"
    )

    best_val = 1e9
    for epoch in range(1, int(cfg.epochs) + 1):
        t0 = time.time()
        model.train()
        running = 0.0
        seen = 0
        for tactile, image, y in train_loader:
            tactile = tactile.to(device, non_blocking=True)
            image = image.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).view(-1, 1)

            optimizer.zero_grad(set_to_none=True)
            logits = model(tactile, image)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running += float(loss.item()) * int(y.shape[0])
            seen += int(y.shape[0])

        train_loss = running / max(1, seen)
        val_loss, val_acc = run_eval()

        dt = time.time() - t0
        print(
            f"Epoch {epoch:03d}/{cfg.epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc:.3f} | {dt:.1f}s"
        )

        ckpt_dir = Path(cfg.checkpoint_dir)
        ckpt_path = ckpt_dir / f"epoch_{epoch:03d}.pt"
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "cfg": cfg.__dict__,
                "pos_weight": float(pos_weight),
            },
            ckpt_path,
        )
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model": model.state_dict(), "cfg": cfg.__dict__}, ckpt_dir / "best.pt")


def main() -> None:
    cfg = Config()
    train(cfg)


if __name__ == "__main__":
    main()
