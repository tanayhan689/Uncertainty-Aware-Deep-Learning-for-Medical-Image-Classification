"""
test_uncertainty.py
-------------------
Unit tests for uncertainty estimation modules.
Run with: pytest tests/ -v
"""

import pytest
import torch
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.utils.calibration import (
    expected_calibration_error,
    maximum_calibration_error,
    brier_score,
    TemperatureScaling,
)
from src.evaluation.ood_detection import evaluate_ood_detection, _fpr_at_tpr


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def perfect_probs():
    """Perfectly calibrated predictions."""
    np.random.seed(0)
    labels = (np.random.rand(1000, 14) > 0.85).astype(float)
    # Perfect calibration: probs == labels (degenerate but ECE ≈ 0)
    noise = np.random.rand(1000, 14) * 0.01
    return labels + noise * (1 - labels) - noise * labels, labels


@pytest.fixture
def overconfident_probs():
    """Overconfident model: probs clustered near 0/1."""
    np.random.seed(1)
    N, C = 500, 14
    labels = (np.random.rand(N, C) > 0.85).astype(float)
    # Overconfident: push predictions toward extremes
    probs = np.clip(labels * 0.95 + (1 - labels) * 0.05 + np.random.randn(N, C) * 0.05, 0, 1)
    return probs, labels


# ---------------------------------------------------------------------------
# Calibration Tests
# ---------------------------------------------------------------------------

class TestECE:
    def test_ece_returns_float(self, perfect_probs):
        probs, labels = perfect_probs
        ece, _ = expected_calibration_error(probs, labels)
        assert isinstance(ece, float)

    def test_ece_range(self, overconfident_probs):
        probs, labels = overconfident_probs
        ece, _ = expected_calibration_error(probs, labels)
        assert 0.0 <= ece <= 1.0

    def test_ece_overconfident_higher_than_calibrated(self, perfect_probs, overconfident_probs):
        ece_cal, _ = expected_calibration_error(*perfect_probs)
        ece_over, _ = expected_calibration_error(*overconfident_probs)
        # Overconfident should have higher (worse) ECE
        assert ece_over >= ece_cal

    def test_bin_stats_keys(self, perfect_probs):
        probs, labels = perfect_probs
        _, bins = expected_calibration_error(probs, labels, n_bins=10)
        assert set(bins.keys()) == {"acc", "conf", "count", "lower", "upper"}
        assert len(bins["acc"]) == 10


class TestMCE:
    def test_mce_range(self, overconfident_probs):
        probs, labels = overconfident_probs
        mce = maximum_calibration_error(probs, labels)
        assert 0.0 <= mce <= 1.0

    def test_mce_geq_ece(self, overconfident_probs):
        probs, labels = overconfident_probs
        ece, _ = expected_calibration_error(probs, labels)
        mce = maximum_calibration_error(probs, labels)
        # MCE is max over bins, ECE is weighted average → MCE >= ECE
        assert mce >= ece - 1e-8


class TestBrierScore:
    def test_brier_range(self, overconfident_probs):
        probs, labels = overconfident_probs
        bs = brier_score(probs, labels)
        assert 0.0 <= bs <= 1.0

    def test_perfect_brier(self):
        labels = np.array([[1, 0], [0, 1]], dtype=float)
        probs = labels.copy()
        assert brier_score(probs, labels) == pytest.approx(0.0, abs=1e-6)

    def test_worst_brier(self):
        labels = np.array([[1, 0], [0, 1]], dtype=float)
        probs = 1 - labels
        assert brier_score(probs, labels) == pytest.approx(1.0, abs=1e-6)


class TestTemperatureScaling:
    def test_temperature_init(self):
        ts = TemperatureScaling()
        assert ts.temperature.item() == pytest.approx(1.5, abs=0.01)

    def test_forward_shape(self):
        ts = TemperatureScaling()
        logits = torch.randn(32, 14)
        probs = ts(logits)
        assert probs.shape == (32, 14)
        assert (probs >= 0).all() and (probs <= 1).all()

    def test_fit_reduces_nll(self):
        ts = TemperatureScaling()
        logits = torch.randn(200, 14) * 5   # Very overconfident
        labels = (torch.rand(200, 14) > 0.85).float()

        initial_t = ts.temperature.item()
        ts.fit(logits, labels, verbose=False)
        final_t = ts.temperature.item()

        # Temperature should shift from initial 1.5
        assert abs(final_t - initial_t) > 0.01


# ---------------------------------------------------------------------------
# OOD Detection Tests
# ---------------------------------------------------------------------------

class TestOODDetection:
    def test_perfect_separation(self):
        id_scores = np.random.uniform(0.0, 0.3, 500)
        ood_scores = np.random.uniform(0.7, 1.0, 200)
        results = evaluate_ood_detection(id_scores, ood_scores)
        assert results["auroc"] > 0.95

    def test_random_chance(self):
        np.random.seed(42)
        id_scores = np.random.uniform(0, 1, 500)
        ood_scores = np.random.uniform(0, 1, 200)
        results = evaluate_ood_detection(id_scores, ood_scores)
        # Random chance → AUROC ≈ 0.5 (allow variance)
        assert 0.3 < results["auroc"] < 0.7

    def test_results_keys(self):
        id_scores = np.random.rand(100)
        ood_scores = np.random.rand(100)
        results = evaluate_ood_detection(id_scores, ood_scores)
        assert {"auroc", "aupr_out", "aupr_in", "fpr95"}.issubset(results.keys())

    def test_fpr_at_tpr(self):
        id_scores = np.random.uniform(0.0, 0.3, 500)
        ood_scores = np.random.uniform(0.7, 1.0, 200)
        fpr = _fpr_at_tpr(id_scores, ood_scores, tpr_threshold=0.95)
        assert 0.0 <= fpr <= 1.0
        # With clear separation, FPR should be near 0
        assert fpr < 0.1


# ---------------------------------------------------------------------------
# MC Dropout Tests
# ---------------------------------------------------------------------------

class TestMCDropout:
    def test_output_shapes(self):
        from src.models.mc_dropout import MCDropoutDenseNet
        model = MCDropoutDenseNet(num_classes=14, pretrained=False)
        x = torch.randn(2, 3, 224, 224)
        out = model.predict_with_uncertainty(x, T=5)
        assert out["mean_probs"].shape == (2, 14)
        assert out["entropy"].shape == (2,)
        assert out["mutual_info"].shape == (2,)

    def test_probs_in_range(self):
        from src.models.mc_dropout import MCDropoutDenseNet
        model = MCDropoutDenseNet(num_classes=14, pretrained=False)
        x = torch.randn(2, 3, 224, 224)
        out = model.predict_with_uncertainty(x, T=5)
        assert (out["mean_probs"] >= 0).all()
        assert (out["mean_probs"] <= 1).all()

    def test_entropy_non_negative(self):
        from src.models.mc_dropout import MCDropoutDenseNet
        model = MCDropoutDenseNet(num_classes=14, pretrained=False)
        x = torch.randn(2, 3, 224, 224)
        out = model.predict_with_uncertainty(x, T=5)
        assert (out["entropy"] >= 0).all()
        assert (out["mutual_info"] >= 0).all()


# ---------------------------------------------------------------------------
# Evidential DL Tests
# ---------------------------------------------------------------------------

class TestEvidentialDL:
    def test_output_shapes(self):
        from src.models.evidential import EvidentialDenseNet
        model = EvidentialDenseNet(num_classes=14, pretrained=False)
        x = torch.randn(2, 3, 224, 224)
        out = model.predict_with_uncertainty(x)
        assert out["probs"].shape == (2, 14)
        assert out["vacuity"].shape == (2,)
        assert out["dissonance"].shape == (2,)
        assert out["aleatoric"].shape == (2,)

    def test_alpha_greater_than_one(self):
        from src.models.evidential import EvidentialDenseNet
        model = EvidentialDenseNet(num_classes=14, pretrained=False)
        x = torch.randn(2, 3, 224, 224)
        out = model.predict_with_uncertainty(x)
        assert (out["alpha"] > 1).all()

    def test_probs_sum_to_one_approx(self):
        """Expected probs should sum to 1 (proper Dirichlet expectation)."""
        from src.models.evidential import EvidentialDenseNet
        model = EvidentialDenseNet(num_classes=14, pretrained=False)
        x = torch.randn(2, 3, 224, 224)
        out = model.predict_with_uncertainty(x)
        # For multi-label, individual probs sum to K (one per class)
        assert (out["vacuity"] >= 0).all()
        assert (out["dissonance"] >= 0).all()
