"""
deep_ensemble.py
----------------
Deep Ensemble wrapper for uncertainty estimation.

Based on: Lakshminarayanan et al. (2017) "Simple and Scalable Predictive
Uncertainty Estimation using Deep Ensembles" — NeurIPS 2017.

Key properties:
  - M independently trained models with different random seeds
  - Diversity comes from random initialization + stochastic training
  - Consistently outperforms MC Dropout on calibration benchmarks
  - Trade-off: M× training cost, M× inference cost
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Dict, List, Optional
import numpy as np


class DenseNetMember(nn.Module):
    """Single ensemble member — standard DenseNet-121."""

    def __init__(self, num_classes: int = 14, pretrained: bool = True):
        super().__init__()
        densenet = models.densenet121(
            weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        )
        self.features = densenet.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(1024, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        feat = self.pool(feat).view(feat.size(0), -1)
        return self.classifier(feat)


class DeepEnsemble(nn.Module):
    """
    Ensemble of M independently trained DenseNet-121 models.

    Each member is trained with a different random seed to maximise
    functional diversity. At inference, predictions are aggregated
    and uncertainty is estimated from inter-member disagreement.

    Args:
        num_classes: Number of output classes
        n_members:   Number of ensemble members (typically 3–10)
        pretrained:  Use ImageNet pretrained backbone per member
    """

    def __init__(
        self,
        num_classes: int = 14,
        n_members: int = 5,
        pretrained: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.n_members = n_members

        self.members = nn.ModuleList([
            DenseNetMember(num_classes, pretrained)
            for _ in range(n_members)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Mean logits across ensemble members (for training single members)."""
        logits = torch.stack([m(x) for m in self.members], dim=0)
        return logits.mean(dim=0)

    @torch.no_grad()
    def predict_with_uncertainty(
        self, x: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Aggregate M member predictions and compute uncertainty estimates.

        Returns:
            mean_probs  : [B, C]  — ensemble mean probability
            variance    : [B, C]  — inter-member variance (epistemic proxy)
            entropy     : [B]     — entropy of mean prediction
            mutual_info : [B]     — mutual information (epistemic uncertainty)
            member_preds: [M, B, C] — individual member predictions
        """
        self.eval()

        # [M, B, C]
        member_probs = torch.stack(
            [torch.sigmoid(m(x)) for m in self.members], dim=0
        )

        mean_probs = member_probs.mean(dim=0)   # [B, C]
        variance = member_probs.var(dim=0)      # [B, C]

        eps = 1e-8

        # Predictive entropy H[p̄]
        entropy = -(
            mean_probs * (mean_probs + eps).log()
            + (1 - mean_probs) * (1 - mean_probs + eps).log()
        ).mean(dim=1)  # [B]

        # Expected entropy of each member E_m[H[p_m]]
        member_entropy = -(
            member_probs * (member_probs + eps).log()
            + (1 - member_probs) * (1 - member_probs + eps).log()
        ).mean(dim=2)   # [M, B]

        expected_entropy = member_entropy.mean(dim=0)  # [B]

        # Mutual info: epistemic component
        mutual_info = (entropy - expected_entropy).clamp(min=0.0)

        return {
            "mean_probs": mean_probs,
            "variance": variance,
            "entropy": entropy,
            "mutual_info": mutual_info,
            "member_preds": member_probs,
        }

    def load_member_checkpoints(self, checkpoint_paths: List[str]) -> None:
        """Load independently trained weights for each ensemble member."""
        assert len(checkpoint_paths) == self.n_members, (
            f"Expected {self.n_members} checkpoints, got {len(checkpoint_paths)}"
        )
        for i, (member, ckpt_path) in enumerate(
            zip(self.members, checkpoint_paths)
        ):
            state = torch.load(ckpt_path, map_location="cpu")
            member.load_state_dict(state["model_state_dict"])
            print(f"  Member {i}: loaded from {ckpt_path}")


# ---------------------------------------------------------------------------
# Training utility: train one ensemble member
# ---------------------------------------------------------------------------

def train_single_member(
    member_idx: int,
    config: dict,
    train_loader,
    val_loader,
    device: torch.device,
    seed: int,
) -> str:
    """
    Train a single ensemble member with a given random seed.

    Returns the path to the saved checkpoint.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = DenseNetMember(
        num_classes=config["num_classes"],
        pretrained=config.get("pretrained", True),
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["epochs"]
    )
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(config.get("pos_weight", [1.0] * config["num_classes"])).to(device)
    )

    best_auc = 0.0
    ckpt_path = f"experiments/checkpoints/ensemble_member_{member_idx}.pt"

    for epoch in range(config["epochs"]):
        model.train()
        train_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        scheduler.step()

        # Validation (simplified — full eval uses AUC)
        if (epoch + 1) % 5 == 0:
            print(
                f"  Member {member_idx} | Epoch {epoch+1}/{config['epochs']} "
                f"| Loss: {train_loss/len(train_loader):.4f}"
            )

    # Save checkpoint
    torch.save(
        {"model_state_dict": model.state_dict(), "seed": seed, "member_idx": member_idx},
        ckpt_path,
    )
    print(f"  Member {member_idx} saved to {ckpt_path}")
    return ckpt_path


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ensemble = DeepEnsemble(num_classes=14, n_members=3).to(device)

    x = torch.randn(4, 3, 224, 224, device=device)
    out = ensemble.predict_with_uncertainty(x)

    print("mean_probs  :", out["mean_probs"].shape)   # [4, 14]
    print("entropy     :", out["entropy"].shape)       # [4]
    print("mutual_info :", out["mutual_info"].shape)   # [4]
    print("member_preds:", out["member_preds"].shape)  # [3, 4, 14]
