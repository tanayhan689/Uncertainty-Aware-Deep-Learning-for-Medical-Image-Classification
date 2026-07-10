"""
ood_detection.py
----------------
Out-of-Distribution (OOD) detection using uncertainty scores.

Hypothesis: a well-calibrated uncertainty estimator should assign
higher uncertainty to OOD samples than in-distribution (ID) samples.

Evaluation:
  - AUROC: area under ROC curve treating OOD detection as binary classification
  - AUPR:  area under Precision-Recall curve
  - FPR@95TPR: false positive rate when TPR = 0.95 (standard benchmark)

OOD datasets used:
  - In-distribution:  NIH ChestX-ray14 (chest pathology)
  - OOD set 1:        Random Gaussian noise
  - OOD set 2:        Brain MRI (different anatomy)
  - OOD set 3:        Dermoscopy (skin lesion images)
"""

import torch
import numpy as np
from typing import Dict, Tuple
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve


# ---------------------------------------------------------------------------
# Core OOD Evaluation
# ---------------------------------------------------------------------------

def evaluate_ood_detection(
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
    uncertainty_type: str = "entropy",
) -> Dict[str, float]:
    """
    Evaluate OOD detection performance using uncertainty scores.

    Higher uncertainty should indicate OOD samples (label = 1).

    Args:
        id_scores:        Uncertainty scores for in-distribution data [N_id]
        ood_scores:       Uncertainty scores for OOD data [N_ood]
        uncertainty_type: Label for logging

    Returns:
        Dict with AUROC, AUPR-In, AUPR-Out, FPR@95TPR
    """
    # Binary labels: 0 = ID, 1 = OOD
    labels = np.concatenate([
        np.zeros(len(id_scores)),
        np.ones(len(ood_scores)),
    ])
    scores = np.concatenate([id_scores, ood_scores])

    auroc = roc_auc_score(labels, scores)
    aupr_out = average_precision_score(labels, scores)       # OOD as positive
    aupr_in = average_precision_score(1 - labels, -scores)  # ID as positive

    fpr95 = _fpr_at_tpr(id_scores, ood_scores, tpr_threshold=0.95)

    results = {
        "auroc": auroc,
        "aupr_out": aupr_out,
        "aupr_in": aupr_in,
        "fpr95": fpr95,
        "uncertainty_type": uncertainty_type,
    }

    print(f"\n[OOD Detection — {uncertainty_type}]")
    print(f"  AUROC       : {auroc:.4f}")
    print(f"  AUPR (OOD+) : {aupr_out:.4f}")
    print(f"  AUPR (ID+)  : {aupr_in:.4f}")
    print(f"  FPR@95TPR   : {fpr95:.4f}")

    return results


def _fpr_at_tpr(
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
    tpr_threshold: float = 0.95,
) -> float:
    """
    False positive rate (FPR) when OOD true positive rate (TPR) = tpr_threshold.

    Here:
      - "Positive" = OOD sample (correctly detected)
      - "Negative" = ID sample (incorrectly flagged as OOD)
    """
    # Threshold τ: OOD if score > τ
    # TPR = fraction of OOD correctly flagged
    # FPR = fraction of ID incorrectly flagged

    all_scores = np.sort(np.concatenate([id_scores, ood_scores]))[::-1]

    for tau in all_scores:
        tpr = (ood_scores >= tau).mean()
        if tpr >= tpr_threshold:
            fpr = (id_scores >= tau).mean()
            return float(fpr)

    return 1.0


# ---------------------------------------------------------------------------
# Collect Uncertainty Scores from Model
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_uncertainty_scores(
    model,
    data_loader,
    device: torch.device,
    method: str = "mc_dropout",
    mc_samples: int = 50,
) -> Dict[str, np.ndarray]:
    """
    Run model on a dataset and collect uncertainty scores.

    Args:
        model:        Trained uncertainty model
        data_loader:  DataLoader for ID or OOD dataset
        device:       Torch device
        method:       "mc_dropout", "ensemble", or "evidential"
        mc_samples:   T for MC Dropout

    Returns:
        Dict with arrays for entropy, mutual_info, variance, etc.
    """
    all_entropy, all_mutual_info, all_variance = [], [], []

    model.eval()

    for imgs, _ in data_loader:
        imgs = imgs.to(device)

        if method in ("mc_dropout", "ensemble"):
            out = model.predict_with_uncertainty(
                imgs,
                **({"T": mc_samples} if method == "mc_dropout" else {}),
            )
            all_entropy.append(out["entropy"].cpu().numpy())
            all_mutual_info.append(out["mutual_info"].cpu().numpy())
            all_variance.append(out["variance"].mean(dim=1).cpu().numpy())

        elif method == "evidential":
            out = model.predict_with_uncertainty(imgs)
            all_entropy.append(out["aleatoric"].cpu().numpy())
            all_mutual_info.append(out["dissonance"].cpu().numpy())
            all_variance.append(out["vacuity"].cpu().numpy())

    return {
        "entropy": np.concatenate(all_entropy),
        "mutual_info": np.concatenate(all_mutual_info),
        "variance": np.concatenate(all_variance),
    }


# ---------------------------------------------------------------------------
# Full OOD Benchmark
# ---------------------------------------------------------------------------

def run_ood_benchmark(
    model,
    id_loader,
    ood_loaders: Dict[str, object],
    device: torch.device,
    method: str = "mc_dropout",
    mc_samples: int = 50,
) -> Dict[str, Dict]:
    """
    Run OOD detection benchmark against multiple OOD datasets.

    Args:
        model:       Trained uncertainty model
        id_loader:   DataLoader for in-distribution test set
        ood_loaders: Dict of {name: DataLoader} for each OOD dataset
        device:      Torch device
        method:      Uncertainty method
        mc_samples:  MC Dropout samples

    Returns:
        Nested dict: {ood_name: {metric: value}}
    """
    print(f"\n{'='*60}")
    print(f"OOD BENCHMARK — Method: {method.upper()}")
    print(f"{'='*60}")

    # Collect ID uncertainty scores
    print("\nCollecting ID scores...")
    id_scores = collect_uncertainty_scores(
        model, id_loader, device, method, mc_samples
    )

    results = {}

    for ood_name, ood_loader in ood_loaders.items():
        print(f"\nCollecting OOD scores ({ood_name})...")
        ood_scores = collect_uncertainty_scores(
            model, ood_loader, device, method, mc_samples
        )

        # Evaluate with each uncertainty type
        results[ood_name] = {}
        for score_type in ["entropy", "mutual_info", "variance"]:
            metrics = evaluate_ood_detection(
                id_scores[score_type],
                ood_scores[score_type],
                uncertainty_type=score_type,
            )
            results[ood_name][score_type] = metrics

    _print_summary_table(results)
    return results


def _print_summary_table(results: Dict) -> None:
    print(f"\n{'='*60}")
    print("SUMMARY TABLE")
    print(f"{'='*60}")
    print(f"{'OOD Set':<20} {'Score':<15} {'AUROC':>8} {'FPR95':>8}")
    print("-" * 55)
    for ood_name, score_results in results.items():
        for score_type, metrics in score_results.items():
            print(
                f"{ood_name:<20} {score_type:<15} "
                f"{metrics['auroc']:>8.4f} {metrics['fpr95']:>8.4f}"
            )


# ---------------------------------------------------------------------------
# Quick test with synthetic data
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    np.random.seed(42)

    # Simulate: ID has lower uncertainty, OOD has higher
    id_entropy = np.random.beta(2, 8, size=500)   # Mostly low
    ood_entropy = np.random.beta(6, 2, size=200)  # Mostly high

    results = evaluate_ood_detection(id_entropy, ood_entropy, "entropy")
    print(f"\nExpected AUROC > 0.8, got: {results['auroc']:.4f}")
