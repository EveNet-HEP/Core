"""Additive statistics for generation quality.

Everything here accumulates sums that can be all-reduced once per epoch, so
the cost on many GPUs is one small collective per quantity:

``wasserstein1_from_histograms``
    1-D Wasserstein distance between two binned distributions, computed from
    the CDFs (``sum |CDF_p - CDF_q| * bin_width``). Uses the same histograms as
    the JSD, so it is free. Values outside the histogram range are not counted.

``ResidualStats``
    Event-level (paired) quality: mean and spread of ``generated - truth``.
    Only meaningful when generated and true objects correspond one-to-one
    (supervised generation of target slots, or masked generation of known
    objects).

``GaussianMoments`` / ``frechet_distance``
    Population-level joint quality: the Fréchet distance between Gaussians
    fitted to a fixed-length physics vector per event (FPD). Both sides are
    standardized with the truth's per-dimension spread, so the value is
    dimensionless and comparable between processes.
"""

from __future__ import annotations

import warnings
from typing import Optional, Sequence

import numpy as np
import torch
from scipy import linalg


def wasserstein1_from_histograms(truth_counts, generated_counts, bin_edges) -> Optional[float]:
    truth_counts = np.asarray(truth_counts, dtype=np.float64)
    generated_counts = np.asarray(generated_counts, dtype=np.float64)
    if truth_counts.sum() <= 0 or generated_counts.sum() <= 0:
        return None
    cdf_truth = np.cumsum(truth_counts) / truth_counts.sum()
    cdf_generated = np.cumsum(generated_counts) / generated_counts.sum()
    return float(np.sum(np.abs(cdf_truth - cdf_generated) * np.diff(bin_edges)))


def _all_reduce_numpy(array: np.ndarray, device) -> np.ndarray:
    tensor = torch.as_tensor(array, dtype=torch.float64, device=device)
    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)
    return tensor.cpu().numpy()


def _distributed() -> bool:
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def _key_union(local: dict) -> dict:
    """Keys are created lazily (per class seen), so ranks agree on the full
    key set before reducing in a fixed order. ``local``: key -> vector size."""
    gathered: list = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(gathered, local)
    union = {}
    for part in gathered:
        union.update(part)
    return union


class ResidualStats:
    """Per-key running sums of ``d = generated - truth`` (periodic keys wrapped)."""

    def __init__(self) -> None:
        self.sums: dict[str, np.ndarray] = {}  # key -> [n, sum d, sum d^2]

    def update(self, key: str, generated: np.ndarray, truth: np.ndarray, periodic: bool = False) -> None:
        if generated.size == 0:
            return
        delta = generated.astype(np.float64) - truth.astype(np.float64)
        if periodic:
            delta = (delta + np.pi) % (2 * np.pi) - np.pi
        stats = self.sums.setdefault(key, np.zeros(3))
        stats += (delta.size, delta.sum(), np.square(delta).sum())

    def reduce(self, device) -> None:
        if _distributed():
            for key in sorted(_key_union({key: 3 for key in self.sums})):
                self.sums[key] = _all_reduce_numpy(self.sums.get(key, np.zeros(3)), device)

    def compute(self) -> dict[str, tuple[float, float]]:
        """key -> (bias, resolution) with resolution the standard deviation of d."""
        results = {}
        for key, (n, total, total_sq) in self.sums.items():
            if n < 2:
                continue
            bias = total / n
            results[key] = (float(bias), float(np.sqrt(max(total_sq / n - bias ** 2, 0.0))))
        return results

    def reset(self) -> None:
        self.sums = {}


class GaussianMoments:
    """Per-key first and second moments of event vectors, for truth and generated."""

    def __init__(self) -> None:
        self.moments: dict[tuple[str, str], list[np.ndarray]] = {}  # (key, side) -> [n, s1, s2]

    def update(self, key: str, side: str, vectors: np.ndarray) -> None:
        if vectors.shape[0] == 0:
            return
        vectors = vectors.astype(np.float64)
        dim = vectors.shape[1]
        entry = self.moments.setdefault((key, side), [np.zeros(1), np.zeros(dim), np.zeros((dim, dim))])
        entry[0] += vectors.shape[0]
        entry[1] += vectors.sum(axis=0)
        entry[2] += vectors.T @ vectors

    def reduce(self, device) -> None:
        if _distributed():
            union = _key_union({key: entry[1].shape[0] for key, entry in self.moments.items()})
            for key in sorted(union):
                dim = union[key]
                entry = self.moments.setdefault(key, [np.zeros(1), np.zeros(dim), np.zeros((dim, dim))])
                self.moments[key] = [_all_reduce_numpy(part, device) for part in entry]

    def compute(self, min_events: int = 10) -> dict[str, float]:
        results = {}
        for key in sorted({key for key, _ in self.moments}):
            truth = self.moments.get((key, "truth"))
            generated = self.moments.get((key, "generated"))
            if truth is None or generated is None:
                continue
            if truth[0][0] < min_events or generated[0][0] < min_events:
                continue
            mean_t, cov_t = _mean_cov(truth)
            mean_g, cov_g = _mean_cov(generated)
            # Dimensions constant on both sides (empty neutrino slots of a
            # process) carry no information and make the covariance singular.
            var_t, var_g = np.diag(cov_t), np.diag(cov_g)
            keep = (var_t > 1e-12) | (var_g > 1e-12) | (np.abs(mean_t - mean_g) > 1e-12)
            if not keep.any():
                continue
            mean_t, mean_g = mean_t[keep], mean_g[keep]
            cov_t, cov_g = cov_t[np.ix_(keep, keep)], cov_g[np.ix_(keep, keep)]
            std_t = np.sqrt(np.clip(np.diag(cov_t), 0.0, None))
            scale = 1.0 / np.where(std_t > 1e-12, std_t, 1.0)
            results[key] = frechet_distance(
                mean_t * scale, cov_t * np.outer(scale, scale),
                mean_g * scale, cov_g * np.outer(scale, scale),
            )
        return results

    def reset(self) -> None:
        self.moments = {}


def _mean_cov(entry) -> tuple[np.ndarray, np.ndarray]:
    n, s1, s2 = entry
    n = float(n[0])
    mean = s1 / n
    cov = (s2 - n * np.outer(mean, mean)) / max(n - 1.0, 1.0)
    return mean, cov


def frechet_distance(mean1, cov1, mean2, cov2, eps: float = 1e-6) -> float:
    diff = mean1 - mean2
    with warnings.catch_warnings():
        # Nearly singular covariances (a quasi-constant target) are expected;
        # regularize instead of warning every epoch.
        warnings.simplefilter("ignore", linalg.LinAlgWarning)
        covmean = linalg.sqrtm(cov1 @ cov2)
        if not np.isfinite(covmean).all():
            offset = np.eye(cov1.shape[0]) * eps
            covmean = linalg.sqrtm((cov1 + offset) @ (cov2 + offset))
    covmean = np.real(covmean)
    value = float(diff @ diff + np.trace(cov1) + np.trace(cov2) - 2.0 * np.trace(covmean))
    return max(value, 0.0)  # tiny negative values are round-off


# --------------------------------------------------------------------------
# Fixed-length physics vectors per event


def _feature_index(names: Sequence[str], base: str) -> tuple[Optional[int], bool]:
    """Index of ``base`` or ``log_<base>`` (stored as log1p) in ``names``."""
    names = list(names)
    if base in names:
        return names.index(base), False
    if f"log_{base}" in names:
        return names.index(f"log_{base}"), True
    return None, False


def _linear(values: np.ndarray, is_log: bool) -> np.ndarray:
    return np.expm1(values) if is_log else values


def is_angle(feature_name: str) -> bool:
    """Periodic features (wrapped residuals, cos/sin in the FPD vector)."""
    return feature_name == "phi" or feature_name.endswith("_phi")


class TargetVectorizer:
    """Per event, a fixed-length vector of all supervised-generation slots.

    ``momentum``: when the targets have pt, eta and phi (e.g. neutrinos),
    (px, py, pz) per slot. ``raw`` otherwise: every feature as stored, with
    angles as (cos, sin). Empty slots are zero (and dropped by the FPD when
    constant). The FPD standardizes each dimension, so units do not matter.
    """

    def __init__(self, feature_names: Sequence[str]) -> None:
        self.feature_names = list(feature_names)
        self.pt, self.pt_log = _feature_index(feature_names, "pt")
        self.eta, _ = _feature_index(feature_names, "eta")
        self.phi, _ = _feature_index(feature_names, "phi")
        self.mode = "momentum" if None not in (self.pt, self.eta, self.phi) else "raw"
        self.available = bool(self.feature_names)

    def __call__(self, features: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """features: (B, N, F), mask: (B, N) -> (B, N * D)."""
        if self.mode == "momentum":
            pt = _linear(features[..., self.pt], self.pt_log)
            eta = np.clip(features[..., self.eta], -10, 10)
            phi = features[..., self.phi]
            columns = [pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)]
        else:
            columns = []
            for index, name in enumerate(self.feature_names):
                values = features[..., index]
                columns += [np.cos(values), np.sin(values)] if is_angle(name) else [values]
        vectors = np.stack(columns, axis=-1) * mask[..., None]
        return vectors.reshape(vectors.shape[0], -1)


NeutrinoVectorizer = TargetVectorizer  # backwards-compatible name


class EventSummaryVectorizer:
    """Per event, permutation-invariant summaries of the reconstructed objects.

    Used for unpaired (fully generated) point clouds, where object ``i`` of the
    generated event has no counterpart in the true event.
    """

    def __init__(self, feature_names: Sequence[str], generated_indices: Sequence[int]) -> None:
        generated = set(generated_indices)
        self.pt, self.pt_log = _feature_index(feature_names, "pt")
        self.eta, _ = _feature_index(feature_names, "eta")
        self.phi, _ = _feature_index(feature_names, "phi")
        self.energy, self.energy_log = _feature_index(feature_names, "energy")
        self.kinematics = all(i is not None and i in generated for i in (self.pt, self.eta, self.phi))
        self.with_mass = self.kinematics and self.energy is not None and self.energy in generated
        self.counts = [
            (name, list(feature_names).index(name)) for name in ("btag", "isLepton", "charge")
            if name in feature_names and list(feature_names).index(name) in generated
        ]
        self.names = []
        if self.kinematics:
            self.names += ["log_ht", "log_lead_pt", "log_sublead_pt", "log_recoil_pt"]
        if self.with_mass:
            self.names.append("log_mass_all")
        self.names += [f"sum_{name}" for name, _ in self.counts]
        self.available = bool(self.names)

    def __call__(self, features: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """features: (B, N, F), mask: (B, N) -> (B, len(names))."""
        mask = mask.astype(np.float64)
        columns = []
        if self.kinematics:
            pt = np.clip(_linear(features[..., self.pt], self.pt_log), 0.0, None) * mask
            phi = features[..., self.phi]
            px, py = pt * np.cos(phi), pt * np.sin(phi)
            ordered = -np.sort(-pt, axis=1)
            columns += [
                np.log1p(pt.sum(axis=1)),
                np.log1p(ordered[:, 0]),
                np.log1p(ordered[:, 1] if pt.shape[1] > 1 else np.zeros(pt.shape[0])),
                np.log1p(np.hypot(px.sum(axis=1), py.sum(axis=1))),
            ]
            if self.with_mass:
                eta = np.clip(features[..., self.eta], -10, 10)
                pz = pt * np.sinh(eta)
                energy = np.clip(_linear(features[..., self.energy], self.energy_log), 0.0, None) * mask
                mass_sq = energy.sum(1) ** 2 - px.sum(1) ** 2 - py.sum(1) ** 2 - pz.sum(1) ** 2
                columns.append(np.log1p(np.sqrt(np.clip(mass_sq, 0.0, None))))
        for _, index in self.counts:
            columns.append((features[..., index] * mask).sum(axis=1))
        return np.stack(columns, axis=1)
