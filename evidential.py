"""
evidential.py
-------------
Evidential Deep Learning for single-pass uncertainty estimation.

Based on: Sensoy et al. (2018) "Evidential Deep Learning to Quantify
Classification Uncertainty" — NeurIPS 2018.

Key idea: Output Dirichlet parameters α instead of class probabilities.
Uncertainty decomposes analytically into:
  - Aleatoric (data noise): vacuity from low total evidence
  - Epistemic (model ignorance): dissonance between conflicting evidence
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from typing import Dict, Tuple


class EvidentialDenseNet(nn.Module):
    """
    DenseNet-121 backbone with an Evidential output layer.

    Instead of sigmoid outputs, the network outputs Dirichlet parameters
    α = softplus(logits) + 1, ensuring α > 1 (non-degenerate Dirichlet).

    Uncertainty is then derived analytically — no ensemble or MC sampling needed.
    """

    def __init__(
        self,
        num_classes: int = 14,
        pretrained: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes

        densenet = models.densenet121(
            weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        )
        self.features = densenet.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(1024, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw logits. Apply evidence() for Dirichlet params."""
        feat = self.features(x)
        feat = self.pool(feat).view(feat.size(0), -1)
        return self.classifier(feat)

    def evidence(self, x: torch.Tensor) -> torch.Tensor:
        """
        Evidence e_k = softplus(logit_k) ≥ 0.
        Dirichlet params α_k = e_k + 1 > 1.
        """
        logits = self.forward(x)
        return F.softplus(logits)

    @torch.no_grad()
    def predict_with_uncertainty(
        self, x: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Single forward pass returning predictions + uncertainty decomposition.

        Returns:
            alpha      : [B, C]  — Dirichlet concentration params
            probs      : [B, C]  — Expected class probabilities E[p] = α/S
            vacuity    : [B]     — Total uncertainty (u = K / S)
            dissonance : [B]     — Epistemic uncertainty from belief conflict
            aleatoric  : [B]     — Aleatoric uncertainty (data noise)
        """
        self.eval()
        evidence = self.evidence(x)          # [B, C]  e_k ≥ 0
        alpha = evidence + 1                 # [B, C]  α_k > 1
        S = alpha.sum(dim=1, keepdim=True)   # [B, 1]  Dirichlet strength

        probs = alpha / S                    # [B, C]  expected probs
        K = self.num_classes

        # --- Vacuity (total uncertainty): low evidence → high vacuity -------
        vacuity = K / S.squeeze(1)          # [B]

        # --- Dissonance (epistemic): conflicting strong beliefs --------------
        # Adapted from: Zhao et al. (2019)
        b = (alpha - 1) / S                 # [B, C]  belief masses
        dissonance = _compute_dissonance(b) # [B]

        # --- Aleatoric: entropy of expected categorical ----------------------
        eps = 1e-8
        aleatoric = -(probs * (probs + eps).log()).sum(dim=1)  # [B]

        return {
            "alpha": alpha,
            "probs": probs,
            "vacuity": vacuity,
            "dissonance": dissonance,
            "aleatoric": aleatoric,
            "evidence": evidence,
        }


def _compute_dissonance(b: torch.Tensor) -> torch.Tensor:
    """
    Dissonance measures conflict between non-negligible beliefs.

    For each sample: diss = Σ_k [ b_k * Σ_{j≠k} b_j * Bal(b_k, b_j) ] / Σ_k b_k
    where Bal(x, y) = 1 − |x − y| / (x + y + ε)

    Args:
        b: Belief masses [B, C]

    Returns:
        dissonance: [B]
    """
    B, C = b.shape
    eps = 1e-8

    b_i = b.unsqueeze(2).expand(B, C, C)  # [B, C, C]
    b_j = b.unsqueeze(1).expand(B, C, C)  # [B, C, C]

    bal = 1 - (b_i - b_j).abs() / (b_i + b_j + eps)   # [B, C, C]
    mask = 1 - torch.eye(C, device=b.device).unsqueeze(0)  # off-diagonal

    # Weighted conflict
    conflict = (b_i * b_j * bal * mask).sum(dim=2)      # [B, C]
    diss = (b * conflict).sum(dim=1) / (b.sum(dim=1) + eps)

    return diss.clamp(min=0.0)


# ---------------------------------------------------------------------------
# Evidential Loss
# ---------------------------------------------------------------------------

class EvidentialLoss(nn.Module):
    """
    Dirichlet-based evidential loss for multi-label classification.

    L = L_fit + λ * L_KL

    L_fit: Expected cross-entropy under the predicted Dirichlet
    L_KL:  KL divergence from predicted Dirichlet to flat Dirichlet (regularizer)

    The annealing coefficient λ(t) = min(1, t / annealing_step) ramps up
    KL regularization gradually so the model first fits data, then minimizes
    unnecessary evidence for wrong classes.
    """

    def __init__(self, num_classes: int = 14, annealing_step: int = 200):
        super().__init__()
        self.K = num_classes
        self.annealing_step = annealing_step

    def forward(
        self,
        logits: torch.Tensor,    # [B, K]
        targets: torch.Tensor,   # [B, K]  binary multi-hot
        epoch: int,
    ) -> torch.Tensor:
        evidence = F.softplus(logits)
        alpha = evidence + 1
        S = alpha.sum(dim=1, keepdim=True)

        # Fit loss: expected binary cross-entropy under Dirichlet predictive
        probs = alpha / S
        fit_loss = F.binary_cross_entropy(probs, targets, reduction="none").sum(dim=1)

        # KL regularisation (uniform Dirichlet as prior)
        lam = min(1.0, epoch / self.annealing_step)
        kl_loss = _dirichlet_kl(alpha, targets, self.K)

        return (fit_loss + lam * kl_loss).mean()


def _dirichlet_kl(
    alpha: torch.Tensor,    # [B, K]
    targets: torch.Tensor,  # [B, K]
    K: int,
) -> torch.Tensor:
    """KL[ Dir(α̃) || Dir(1) ] where α̃ removes evidence for true classes."""
    # Remove evidence for ground-truth classes to not penalise them
    alpha_tilde = targets + (1 - targets) * alpha

    sum_alpha = alpha_tilde.sum(dim=1, keepdim=True)
    kl = (
        torch.lgamma(sum_alpha)
        - torch.lgamma(torch.tensor(float(K)))
        - torch.lgamma(alpha_tilde).sum(dim=1, keepdim=True)
        + ((alpha_tilde - 1) * (
            torch.digamma(alpha_tilde) - torch.digamma(sum_alpha)
        )).sum(dim=1, keepdim=True)
    )
    return kl.squeeze(1)


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EvidentialDenseNet(num_classes=14).to(device)

    x = torch.randn(4, 3, 224, 224, device=device)
    out = model.predict_with_uncertainty(x)

    print("probs      :", out["probs"].shape)       # [4, 14]
    print("vacuity    :", out["vacuity"].shape)     # [4]
    print("dissonance :", out["dissonance"].shape)  # [4]
    print("aleatoric  :", out["aleatoric"].shape)   # [4]
    print("Mean vacuity:", out["vacuity"].mean().item())
