"""CPU unit tests for the generation statistics (network/metrics/generation_stats.py)."""
import matplotlib

matplotlib.use("Agg")
import numpy as np

from evenet.network.metrics.generation import GenerationMetrics
from evenet.network.metrics.generation_stats import (
    EventSummaryVectorizer,
    GaussianMoments,
    NeutrinoVectorizer,
    ResidualStats,
    wasserstein1_from_histograms,
)


def test_wasserstein1_matches_mean_shift():
    rng = np.random.default_rng(0)
    bins = np.linspace(-6, 6, 241)
    truth = np.histogram(rng.normal(0.0, 1.0, 200_000), bins)[0]
    generated = np.histogram(rng.normal(0.5, 1.0, 200_000), bins)[0]
    assert abs(wasserstein1_from_histograms(truth, generated, bins) - 0.5) < 0.02
    assert wasserstein1_from_histograms(truth, np.zeros_like(truth), bins) is None


def test_frechet_distance_standardized_and_ignores_empty_slots():
    rng = np.random.default_rng(1)
    truth = rng.normal(size=(50_000, 6))
    truth[:, 3:] = 0.0  # e.g. a process with one neutrino in a two-slot layout
    shifted = truth.copy()
    shifted[:, 0] += 1.0  # one truth standard deviation
    moments = GaussianMoments()
    moments.update("same", "truth", truth)
    moments.update("same", "generated", truth.copy())
    moments.update("shift", "truth", truth)
    moments.update("shift", "generated", shifted)
    values = moments.compute()
    assert values["same"] < 1e-6
    assert abs(values["shift"] - 1.0) < 0.05


def test_residuals_wrap_phi():
    residuals = ResidualStats()
    residuals.update("phi", np.array([3.1, -3.1]), np.array([-3.1, 3.1]), periodic=True)
    bias, resolution = residuals.compute()["phi"]
    assert abs(bias) < 1e-9
    assert abs(resolution - (2 * np.pi - 6.2)) < 1e-9


def test_vectorizers():
    neutrinos = NeutrinoVectorizer(["log_pt", "eta", "phi"])
    features = np.array([[[np.log1p(10.0), 0.0, 0.0], [1.0, 2.0, 3.0]]])
    np.testing.assert_allclose(neutrinos(features, np.array([[1, 0]])), [[10, 0, 0, 0, 0, 0]], atol=1e-9)

    names = ["log_energy", "log_pt", "eta", "phi", "btag", "isLepton", "charge"]
    summaries = EventSummaryVectorizer(names, range(len(names)))
    back_to_back = np.array([[
        [np.log1p(50), np.log1p(50), 0.0, 0.0, 1, 0, 1],
        [np.log1p(50), np.log1p(50), 0.0, np.pi, 0, 1, -1],
    ]])
    row = dict(zip(summaries.names, summaries(back_to_back, np.array([[1, 1]]))[0]))
    assert abs(row["log_mass_all"] - np.log1p(100)) < 1e-6
    assert abs(row["log_ht"] - np.log1p(100)) < 1e-6
    assert abs(row["log_recoil_pt"]) < 1e-6
    assert row["sum_btag"] == 1 and row["sum_isLepton"] == 1 and row["sum_charge"] == 0


def test_summary_from_accumulated_neutrinos():
    """GenerationMetrics.summary() on hand-filled accumulators (no model)."""
    metrics = GenerationMetrics(
        device="cpu", class_names=["a", "b"],
        sequential_feature_names=["log_pt", "eta", "phi"],
        invisible_feature_names=["log_pt", "eta", "phi"],
        target_global_names=[], target_global_index=[], target_event_index=[0, 1, 2],
        neutrino_generation=True,
    )
    rng = np.random.default_rng(2)
    histogram = np.histogram(rng.normal(size=1000), metrics.bins)[0].astype(float)
    name = "neutrino-eta"
    metrics.histogram[name] = {"a": histogram.copy(), "b": np.zeros_like(histogram)}
    metrics.truth_histogram[name] = {"a": histogram.copy(), "b": np.zeros_like(histogram)}
    metrics.pearson_stats[name] = {
        "a": {"sum_x": 0.0, "sum_y": 0.0, "sum_xx": 4.0, "sum_yy": 4.0, "sum_xy": 4.0, "n": 4},
        "b": {"sum_x": 0.0, "sum_y": 0.0, "sum_xx": 0.0, "sum_yy": 0.0, "sum_xy": 0.0, "n": 0},
    }
    metrics.residuals.update(f"{name}|a", np.array([1.0, 2.0]), np.array([0.0, 1.0]))
    summary = metrics.summary()
    assert summary["generation-invisible/jsd/eta-a"] < 1e-6
    assert summary["generation-invisible/w1/eta-a"] < 1e-9
    assert abs(summary["generation-invisible/pearson/eta-a"] - 1.0) < 1e-9
    assert summary["generation-invisible/bias/eta-a"] == 1.0
    assert not any(key.endswith("-b") for key in summary)
