"""CPU unit tests for the classification metric plots (network/metrics/classification.py)."""
import matplotlib

matplotlib.use("Agg")
import numpy as np
import torch

from evenet.network.metrics.classification import ClassificationMetrics


def test_plot_logits_more_classes_than_palette():
    """14 classes (more than the 10-colour palette), one of them without events."""
    torch.manual_seed(0)
    num_classes = 14
    metrics = ClassificationMetrics(num_classes=num_classes, device="cpu", num_bins=20)
    y_true = torch.arange(num_classes - 1).repeat(20)  # last class empty
    metrics.update(y_true, torch.randn(len(y_true), num_classes))
    _, rocs, aucs, aucs_valid = metrics.plot_logits(class_names=[f"c{i}" for i in range(num_classes)])
    assert set(rocs) == set(aucs) == set(aucs_valid) == set(range(num_classes))
    assert all(np.isfinite(aucs[c]) for c in range(num_classes - 1))
    assert np.isnan(aucs[num_classes - 1])  # no true events: AUC undefined, no crash
