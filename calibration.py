"""
calibration.py
--------------
Model calibration analysis tools.

Implements:
  - Expected Calibration Error (ECE)
  - Maximum Calibration Error (MCE)
  - Temperature Scaling (post-hoc calibration)
  - Reliability diagram generation data

Reference: Guo et al. (2017) "On Calibration of Modern Neural Networks" ICML
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Dict


# ---------------------------------------------------------------------------
# Calibration Metrics
# ---------------------------------------------------------------------------

def expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> Tuple[float, Dict]:
    """
    Compute Expected Calibration Error (ECE) for binary multi-label predictions.

    ECE = Σ_b (|B_b| / n) * |acc(B_b) − conf(B_b)|

    Args:
        probs:   Predicted probabilities [N, C]
        labels:  Ground truth binary labels [N, C]
        n_bins:  Number of confidence bins

    Returns:
        ece:     Scalar ECE value
        bins:    Dict with per-bin stats for reliability diagram
    """
    probs = probs.flatten()
    labels = labels.flatten().astype(float)
    n = len(probs)

    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_edges[:-1]
    bin_uppers = bin_edges[1:]

    ece = 0.0
    bin_stats = {"acc": [], "conf": [], "count": [], "lower": [], "upper": []}

    for lower, upper in zip(bin_lowers, bin_uppers):
        in_bin = (probs >= lower) & (probs < upper)
        count = in_bin.sum()

        if count > 0:
            acc = labels[in_bin].mean()
            conf = probs[in_bin].mean()
            ece += (count / n) * abs(acc - conf)
        else:
            acc, conf = 0.0, (lower + upper) / 2

        bin_stats["acc"].append(acc)
        bin_stats["conf"].append(conf)
        bin_stats["count"].append(count)
        bin_stats["lower"].append(lower)
        bin_stats["upper"].append(upper)

    return float(ece), bin_stats


def maximum_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> float:
    """
    Compute Maximum Calibration Error (MCE).

    MCE = max_b |acc(B_b) − conf(B_b)|
    """
    _, bin_stats = expected_calibration_error(probs, labels, n_bins)
    errors = [
        abs(a - c)
        for a, c, cnt in zip(
            bin_stats["acc"], bin_stats["conf"], bin_stats["count"]
        )
        if cnt > 0
    ]
    return float(max(errors)) if errors else 0.0


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """
    Multi-label Brier Score: mean squared error between probs and binary labels.
    Lower is better. Perfect calibration → 0.0.
    """
    return float(np.mean((probs - labels.astype(float)) ** 2))


# ---------------------------------------------------------------------------
# Temperature Scaling (Post-hoc Calibration)
# ---------------------------------------------------------------------------

class TemperatureScaling(nn.Module):
    """
    Post-hoc calibration via a single learned temperature parameter T.

    Calibrated logit: logit_cal = logit / T
    T > 1 → soften predictions (reduce overconfidence)
    T < 1 → sharpen predictions

    Usage:
        ts = TemperatureScaling()
        ts.fit(val_logits, val_labels)
        calibrated_probs = ts(val_logits)
    """

    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(logits / self.temperature.clamp(min=0.05))

    def fit(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        n_iters: int = 50,
        lr: float = 0.01,
        verbose: bool = True,
    ) -> float:
        """
        Learn temperature on validation set by minimising NLL.

        Args:
            logits: Uncalibrated logits [N, C]
            labels: Binary ground truth [N, C]
            n_iters: Optimization steps

        Returns:
            Optimal temperature value
        """
        optimizer = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=n_iters)

        def closure():
            optimizer.zero_grad()
            cal_probs = self.forward(logits)
            loss = F.binary_cross_entropy(cal_probs, labels)
            loss.backward()
            return loss

        optimizer.step(closure)

        T = self.temperature.item()
        if verbose:
            print(f"Learned temperature: T = {T:.4f}")
        return T


# ---------------------------------------------------------------------------
# Calibration Evaluation Pipeline
# ---------------------------------------------------------------------------

def evaluate_calibration(
    model,
    data_loader,
    device: torch.device,
    n_bins: int = 15,
    temperature: float = 1.0,
) -> Dict:
    """
    Run full calibration evaluation on a data loader.

    Args:
        model:        Trained model (must have predict_with_uncertainty or forward)
        data_loader:  Validation/test DataLoader
        device:       Torch device
        n_bins:       Bins for ECE
        temperature:  Temperature scaling factor

    Returns:
        Dict with ECE, MCE, Brier score, and bin stats
    """
    all_probs, all_labels = [], []

    model.eval()
    with torch.no_grad():
        for imgs, labels in data_loader:
            imgs = imgs.to(device)
            logits = model(imgs)
            probs = torch.sigmoid(logits / temperature).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.numpy())

    all_probs = np.concatenate(all_probs, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    ece, bin_stats = expected_calibration_error(all_probs, all_labels, n_bins)
    mce = maximum_calibration_error(all_probs, all_labels, n_bins)
    bs = brier_score(all_probs, all_labels)

    results = {
        "ece": ece,
        "mce": mce,
        "brier_score": bs,
        "bin_stats": bin_stats,
        "n_samples": len(all_probs),
    }

    print(f"ECE          : {ece:.4f}")
    print(f"MCE          : {mce:.4f}")
    print(f"Brier Score  : {bs:.4f}")

    return results


# ---------------------------------------------------------------------------
# Reliability Diagram Data
# ---------------------------------------------------------------------------

def reliability_diagram_data(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> Dict:
    """
    Compute data needed to plot a reliability diagram.

    A perfectly calibrated model follows the diagonal: conf(B_b) == acc(B_b).

    Returns dict with 'confidence', 'accuracy', 'counts', 'ece' keys.
    """
    _, bin_stats = expected_calibration_error(probs, labels, n_bins)
    ece, _ = expected_calibration_error(probs, labels, n_bins)

    return {
        "confidence": [
            (l + u) / 2
            for l, u in zip(bin_stats["lower"], bin_stats["upper"])
        ],
        "accuracy": bin_stats["acc"],
        "counts": bin_stats["count"],
        "ece": ece,
    }


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    np.random.seed(42)
    N, C = 1000, 14

    # Simulate overconfident model
    probs = np.random.beta(5, 1, size=(N, C))
    labels = (np.random.rand(N, C) > 0.8).astype(float)

    ece, _ = expected_calibration_error(probs, labels)
    mce = maximum_calibration_error(probs, labels)
    bs = brier_score(probs, labels)

    print(f"ECE         : {ece:.4f}  (lower = better calibrated)")
    print(f"MCE         : {mce:.4f}")
    print(f"Brier Score : {bs:.4f}")
