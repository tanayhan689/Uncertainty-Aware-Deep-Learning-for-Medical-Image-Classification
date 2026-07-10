"""
mc_dropout.py
-------------
Monte Carlo Dropout implementation for uncertainty estimation.

Based on: Gal & Ghahramani (2016) "Dropout as a Bayesian Approximation"
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Tuple, Dict
import numpy as np


def enable_dropout(model: nn.Module) -> None:
    """Enable dropout layers during inference (MC Dropout)."""
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


class MCDropoutDenseNet(nn.Module):
    """
    DenseNet-121 with Monte Carlo Dropout for uncertainty estimation.

    Dropout is applied after the final pooling layer. At inference,
    dropout remains active across T stochastic forward passes.

    Args:
        num_classes:  Number of output classes (14 for ChestX-ray14)
        dropout_p:    Dropout probability
        pretrained:   Use ImageNet pretrained weights
    """

    def __init__(
        self,
        num_classes: int = 14,
        dropout_p: float = 0.3,
        pretrained: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.dropout_p = dropout_p

        densenet = models.densenet121(
            weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        )

        # Use DenseNet features (without original classifier)
        self.features = densenet.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout_p)
        self.classifier = nn.Linear(1024, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.features(x)
        out = self.pool(features)
        out = out.view(out.size(0), -1)
        out = self.dropout(out)          # Stochastic during both train & eval
        logits = self.classifier(out)
        return logits                    # Raw logits; apply sigmoid for probs

    @torch.no_grad()
    def predict_with_uncertainty(
        self,
        x: torch.Tensor,
        T: int = 50,
    ) -> Dict[str, torch.Tensor]:
        """
        Run T stochastic forward passes and compute uncertainty estimates.

        Args:
            x: Input tensor [B, C, H, W]
            T: Number of MC samples

        Returns:
            Dictionary with keys:
                mean_probs   : [B, C]  — mean prediction across T samples
                variance     : [B, C]  — predictive variance (total uncertainty)
                entropy      : [B]     — predictive entropy (total uncertainty)
                mutual_info  : [B]     — mutual information (epistemic uncertainty)
        """
        self.eval()
        enable_dropout(self)  # Keep dropout active

        # Collect T stochastic predictions
        # Shape: [T, B, C]
        stoch_preds = torch.stack(
            [torch.sigmoid(self.forward(x)) for _ in range(T)],
            dim=0,
        )

        mean_probs = stoch_preds.mean(dim=0)          # [B, C]
        variance = stoch_preds.var(dim=0)             # [B, C]

        # Predictive entropy: H[E_w[p(y|x,w)]]
        eps = 1e-8
        entropy = -(
            mean_probs * (mean_probs + eps).log()
            + (1 - mean_probs) * (1 - mean_probs + eps).log()
        ).mean(dim=1)  # [B]

        # Mutual information: H[p̄] − E_w[H[p_t]]
        sample_entropy = -(
            stoch_preds * (stoch_preds + eps).log()
            + (1 - stoch_preds) * (1 - stoch_preds + eps).log()
        ).mean(dim=2)                                 # [T, B]
        expected_entropy = sample_entropy.mean(dim=0) # [B]
        mutual_info = (entropy - expected_entropy).clamp(min=0.0)

        return {
            "mean_probs": mean_probs,
            "variance": variance,
            "entropy": entropy,
            "mutual_info": mutual_info,
            "samples": stoch_preds,                  # Full samples for analysis
        }


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MCDropoutDenseNet(num_classes=14, dropout_p=0.3).to(device)

    dummy = torch.randn(4, 3, 224, 224, device=device)
    out = model.predict_with_uncertainty(dummy, T=10)

    print("mean_probs shape :", out["mean_probs"].shape)   # [4, 14]
    print("entropy shape    :", out["entropy"].shape)      # [4]
    print("mutual_info shape:", out["mutual_info"].shape)  # [4]
    print("Mean entropy     :", out["entropy"].mean().item())
    print("Mean mutual info :", out["mutual_info"].mean().item())
