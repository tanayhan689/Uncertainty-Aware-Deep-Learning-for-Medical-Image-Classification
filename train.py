"""
train.py
--------
Main training entrypoint for the Uncertainty-Aware Medical Image Classification framework.

Usage:
    python train.py --config configs/mc_dropout.yaml --method mc_dropout
    python train.py --config configs/evidential.yaml --method evidential --annealing_step 200
    python train.py --config configs/ensemble.yaml   --method ensemble --n_members 5
"""

import argparse
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score


# ---------------------------------------------------------------------------
# Argument Parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train uncertainty-aware models for chest X-ray classification"
    )
    parser.add_argument("--config", type=str, required=True, help="YAML config path")
    parser.add_argument(
        "--method",
        type=str,
        choices=["deterministic", "mc_dropout", "ensemble", "evidential"],
        required=True,
    )
    # MC Dropout options
    parser.add_argument("--dropout_p", type=float, default=0.3)
    parser.add_argument("--mc_samples", type=int, default=50)
    # Ensemble options
    parser.add_argument("--n_members", type=int, default=5)
    parser.add_argument("--member_idx", type=int, default=None)
    # Evidential options
    parser.add_argument("--annealing_step", type=int, default=200)
    # General
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path")
    parser.add_argument("--output_dir", type=str, default="experiments/checkpoints")
    parser.add_argument("--demo", action="store_true", help="Run with synthetic demo data")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Config Loader
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Model Factory
# ---------------------------------------------------------------------------

def build_model(method: str, config: dict, args: argparse.Namespace) -> nn.Module:
    num_classes = config.get("num_classes", 14)

    if method == "deterministic":
        from src.models.deterministic import DeterministicDenseNet
        return DeterministicDenseNet(num_classes=num_classes)

    elif method == "mc_dropout":
        from src.models.mc_dropout import MCDropoutDenseNet
        return MCDropoutDenseNet(
            num_classes=num_classes,
            dropout_p=args.dropout_p,
        )

    elif method == "ensemble":
        from src.models.deep_ensemble import DenseNetMember
        # For ensemble, we train individual members
        return DenseNetMember(num_classes=num_classes)

    elif method == "evidential":
        from src.models.evidential import EvidentialDenseNet
        return EvidentialDenseNet(num_classes=num_classes)

    else:
        raise ValueError(f"Unknown method: {method}")


# ---------------------------------------------------------------------------
# Loss Factory
# ---------------------------------------------------------------------------

def build_criterion(method: str, config: dict, args: argparse.Namespace):
    num_classes = config.get("num_classes", 14)

    if method == "evidential":
        from src.models.evidential import EvidentialLoss
        return EvidentialLoss(
            num_classes=num_classes,
            annealing_step=args.annealing_step,
        )
    else:
        pos_weight = config.get("pos_weight", [1.0] * num_classes)
        return nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(pos_weight)
        )


# ---------------------------------------------------------------------------
# Demo Dataset (runs without real data)
# ---------------------------------------------------------------------------

class SyntheticChestXray(torch.utils.data.Dataset):
    """Synthetic dataset for demo/testing purposes."""
    def __init__(self, n_samples: int = 512, num_classes: int = 14):
        self.n = n_samples
        self.C = num_classes

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        img = torch.randn(3, 224, 224)
        label = (torch.rand(self.C) > 0.85).float()
        return img, label


# ---------------------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion,
    device: torch.device,
    epoch: int,
    method: str,
) -> float:
    model.train()
    total_loss = 0.0

    for step, (imgs, labels) in enumerate(loader):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()

        logits = model(imgs)

        if method == "evidential":
            loss = criterion(logits, labels, epoch)
        else:
            loss = criterion(logits, labels)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    all_probs, all_labels = [], []

    for imgs, labels in loader:
        imgs = imgs.to(device)
        probs = torch.sigmoid(model(imgs)).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.numpy())

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)

    # Mean AUC across classes (skip classes with no positive samples)
    aucs = []
    for c in range(labels.shape[1]):
        if labels[:, c].sum() > 0 and labels[:, c].sum() < len(labels):
            aucs.append(roc_auc_score(labels[:, c], probs[:, c]))

    return float(np.mean(aucs)) if aucs else 0.0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    seed_everything(args.seed)
    config = load_config(args.config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    print(f"Method: {args.method}")
    print(f"Config: {args.config}\n")

    # Data
    if args.demo:
        print("Running in DEMO mode with synthetic data.\n")
        train_dataset = SyntheticChestXray(n_samples=256)
        val_dataset = SyntheticChestXray(n_samples=64)
    else:
        from src.data.dataset import ChestXray14Dataset
        from src.data.transforms import get_transforms
        train_dataset = ChestXray14Dataset(
            split="train", transform=get_transforms("train")
        )
        val_dataset = ChestXray14Dataset(
            split="val", transform=get_transforms("val")
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.get("batch_size", 32),
        shuffle=True,
        num_workers=config.get("num_workers", 4),
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.get("batch_size", 32),
        shuffle=False,
        num_workers=config.get("num_workers", 4),
        pin_memory=True,
    )

    # Model, optimizer, scheduler, criterion
    model = build_model(args.method, config, args).to(device)
    criterion = build_criterion(args.method, config, args)
    if hasattr(criterion, "to"):
        criterion = criterion.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.get("lr", 1e-4),
        weight_decay=config.get("weight_decay", 1e-5),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.get("epochs", 50),
        eta_min=config.get("lr_min", 1e-6),
    )

    # Optional resume
    start_epoch = 0
    best_auc = 0.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_auc = ckpt.get("best_auc", 0.0)
        print(f"Resumed from epoch {start_epoch}, best AUC: {best_auc:.4f}")

    # Output dir
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Training loop
    epochs = config.get("epochs", 50)
    print(f"Training for {epochs} epochs...\n")

    for epoch in range(start_epoch, epochs):
        t0 = time.time()

        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch, args.method
        )
        val_auc = validate(model, val_loader, device)
        scheduler.step()

        elapsed = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch [{epoch+1:>3}/{epochs}] "
            f"loss={train_loss:.4f}  val_auc={val_auc:.4f}  "
            f"lr={lr:.2e}  ({elapsed:.1f}s)"
        )

        # Save best checkpoint
        if val_auc > best_auc:
            best_auc = val_auc
            ckpt_path = output_dir / f"{args.method}_best.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_auc": best_auc,
                "config": config,
                "args": vars(args),
            }, ckpt_path)
            print(f"  ✓ New best AUC: {best_auc:.4f} — saved to {ckpt_path}")

    print(f"\nTraining complete. Best val AUC: {best_auc:.4f}")


if __name__ == "__main__":
    main()
