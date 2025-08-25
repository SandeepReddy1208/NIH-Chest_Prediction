from __future__ import annotations

import argparse
import os
import random
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from data.dataset import NIHPaths, build_dataloaders, NIH_CLASSES
from models.hybrid_swin_qvt import build_model
from utils.metrics import compute_multilabel_auc, sigmoid


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_pos_weight(dataset) -> torch.Tensor:
    # pos_weight for BCEWithLogitsLoss: N_neg / N_pos
    total = len(dataset)
    pos_counts = dataset.pos_counts.astype(np.float64)
    neg_counts = total - pos_counts
    pos_weight = torch.from_numpy(neg_counts / np.clip(pos_counts, 1.0, None)).float()
    return pos_weight


def evaluate(model: nn.Module, loader, device: torch.device) -> Tuple[float, list[float]]:
    model.eval()
    all_logits: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    with torch.no_grad():
        for images, targets, _ in tqdm(loader, desc="Eval", leave=False):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            logits = model(images)
            all_logits.append(logits.detach().cpu().numpy())
            all_targets.append(targets.detach().cpu().numpy())
    logits_np = np.concatenate(all_logits, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    probs_np = sigmoid(logits_np)
    mean_auc, aucs = compute_multilabel_auc(targets_np, probs_np)
    return mean_auc, aucs


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    paths = NIHPaths(
        images_root=args.images_root,
        data_entry_csv=args.data_entry_csv,
        train_val_list=args.train_val_list,
        test_list=args.test_list,
    )

    train_loader, val_loader, test_loader, train_ds = build_dataloaders(
        paths,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    model = build_model(num_classes=len(NIH_CLASSES), backbone_name=args.backbone, pretrained=not args.no_pretrained)
    model.to(device)

    pos_weight = compute_pos_weight(train_ds).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    scaler = GradScaler(enabled=not args.no_amp and device.type == "cuda")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_auc = -1.0
    best_ckpt = output_dir / "hybrid_swin_qvt_best.pt"

    if args.fast_dev_run:
        model.train()
        images, targets, _ = next(iter(train_loader))
        images = images.to(device)
        targets = targets.to(device)
        with autocast(enabled=not args.no_amp and device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, targets)
        print(f"Fast dev run OK. Loss: {loss.item():.4f} | images {tuple(images.shape)} -> logits {tuple(logits.shape)}")
        return

    for epoch in range(1, args.epochs + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        running_loss = 0.0
        for step, (images, targets, _) in enumerate(pbar, start=1):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=not args.no_amp and device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, targets)
            scaler.scale(loss).enqueue() if hasattr(scaler, "enqueue") else None
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            if args.max_steps and step >= args.max_steps:
                break
            pbar.set_postfix({"loss": f"{running_loss/step:.4f}"})

        lr_scheduler.step()

        val_mean_auc, val_aucs = evaluate(model, val_loader, device)
        print(f"Epoch {epoch} | Val mAUC: {val_mean_auc:.4f}")
        if val_mean_auc > best_auc:
            best_auc = val_mean_auc
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_mean_auc": val_mean_auc,
                "val_aucs": val_aucs,
                "args": vars(args),
            }, best_ckpt)
            print(f"Saved new best checkpoint to {best_ckpt}")

        if args.max_epochs and epoch >= args.max_epochs:
            break

    if test_loader is not None:
        print("Loading best checkpoint for test eval ...")
        ckpt = torch.load(best_ckpt, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        test_mean_auc, test_aucs = evaluate(model, test_loader, device)
        print(f"Test mAUC: {test_mean_auc:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hybrid Swin + QVT for NIH ChestXray14")
    cwd = Path(__file__).resolve().parent
    project_root = cwd

    parser.add_argument("--images-root", type=str, default=str(project_root / "images"), help="Root of images_XXX folders")
    parser.add_argument("--data-entry-csv", type=str, default=str(project_root / "Data_Entry_2017.csv"))
    parser.add_argument("--train-val-list", type=str, default=str(project_root / "train_val_list.txt"))
    parser.add_argument("--test-list", type=str, default=str(project_root / "test_list.txt"))

    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=0, help="Optional limit on training steps per epoch")
    parser.add_argument("--max-epochs", type=int, default=0, help="Optional early stop at given epoch")

    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)

    parser.add_argument("--backbone", type=str, default="swin_tiny_patch4_window7_224")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")

    parser.add_argument("--output-dir", type=str, default=str(project_root / "checkpoints"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast-dev-run", action="store_true")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    # Default paths pointing to Project/ structure as in your workspace
    # Adjust to your exact paths if needed
    if not os.path.exists(args.images_root):
        # Fallback to the provided workspace structure
        ws_root = Path(__file__).resolve().parents[1]
        candidate_images = ws_root / "Project" / "images"
        if candidate_images.exists():
            args.images_root = str(candidate_images)
    if not os.path.exists(args.data_entry_csv):
        ws_root = Path(__file__).resolve().parents[1]
        candidate_csv = ws_root / "Project" / "Data_Entry_2017.csv"
        if candidate_csv.exists():
            args.data_entry_csv = str(candidate_csv)
    if not os.path.exists(args.train_val_list):
        ws_root = Path(__file__).resolve().parents[1]
        candidate = ws_root / "Project" / "train_val_list.txt"
        if candidate.exists():
            args.train_val_list = str(candidate)
    if not os.path.exists(args.test_list):
        ws_root = Path(__file__).resolve().parents[1]
        candidate = ws_root / "Project" / "test_list.txt"
        if candidate.exists():
            args.test_list = str(candidate)

    train(args) 