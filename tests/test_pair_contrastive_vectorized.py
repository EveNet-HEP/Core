"""Vectorized pair-contrastive labels and loss match the loop implementation.

``PairRelationLabeler.build_labels`` and
``HierarchicalPairContrastiveLoss._level_loss`` used Python loops over
processes, truth slots and anchor chunks with data-dependent indexing (one
GPU->host sync per iteration). The reference classes below keep those
methods verbatim from core ``a2f8baf``; the current ones must give identical
labels and the same loss, metrics and gradients.
"""
import itertools
import types
import unittest

import torch
from torch import Tensor

from evenet.network.loss.pair_contrastive import (
    LEVELS,
    BUCKETS,
    HierarchicalPairContrastiveLoss,
    PairRelationLabeler,
    build_contrastive_masks,
)

# Synthetic topology covering all relation levels: direct mothers inside a
# root (t -> b W(q q)), distinct roots, and a heavy ancestor group (ZZ).
DIAGRAMS = {
    "TT": {"t1": {"b": None, "W": {"q1": None, "q2": None, "SYMMETRY": ["q1", "q2"]}},
           "t2": {"b": None, "W": {"l": None, "v": None}}},
    "WW": {"W1": {"q1": None, "q2": None}, "W2": {"l": None, "v": None}},
    "ZZ": {"Z1": {"l1": None, "l2": None}, "Z2": {"q1": None, "q2": None}},
}
PRODUCTS = {
    "TT": {"t1": ["b", "q1", "q2"], "t2": ["b", "l", "v"]},
    "WW": {"W1": ["q1", "q2"], "W2": ["l", "v"]},
    "ZZ": {"Z1": ["l1", "l2"], "Z2": ["q1", "q2"]},
}
CATEGORIES = {"top": ["t1", "t2"], "W": ["W", "W1", "W2"], "Z": ["Z1", "Z2"]}
HEAVY = {"ZZ": [["Z1", "Z2"]]}


def _event_info():
    names = list(DIAGRAMS)
    return types.SimpleNamespace(
        process_names=names,
        assignment_names={p: list(DIAGRAMS[p]) for p in names},
        product_particles={
            p: {root: types.SimpleNamespace(names=PRODUCTS[p][root]) for root in DIAGRAMS[p]}
            for p in names
        },
    )


def _process_info():
    return {p: {"diagram": DIAGRAMS[p]} for p in DIAGRAMS}


class ReferenceLabeler(PairRelationLabeler):
    """build_labels as in core a2f8baf (loop over processes and slots)."""

    def build_labels(
        self,
        assignments: Tensor,
        assignment_index_mask: Tensor,
        process_ids: Tensor,
        pair_mask: Tensor,
    ) -> dict[str, Tensor]:
        """Return valid upper-triangle pair labels in ``[A, B, S]`` order."""
        if assignments.ndim != 3 or assignment_index_mask.shape != assignments.shape:
            raise ValueError("Assignment tensors must share shape [B, R, K]")
        if (
            assignments.shape[1] < self.num_assignment_rows
            or assignments.shape[2] < self.num_assignment_daughters
        ):
            raise ValueError("Assignment tensor is smaller than the configured truth topology")
        batch_size, num_objects, _ = pair_mask.shape
        if assignments.shape[0] != batch_size or process_ids.numel() != batch_size:
            raise ValueError("Assignment targets and pair state use different batches")

        device = assignments.device
        instance_metadata = [
            torch.full((batch_size, num_objects), -1, dtype=torch.long, device=device)
            for _ in range(3)
        ]
        category_metadata = [
            torch.full((batch_size, num_objects), -1, dtype=torch.long, device=device)
            for _ in range(2)
        ]
        match_count = torch.zeros(
            (batch_size, num_objects), dtype=torch.long, device=device
        )

        for process_id, layout in self.layouts.items():
            event_indices = torch.nonzero(
                process_ids.reshape(-1).long().eq(process_id), as_tuple=False
            ).flatten()
            if event_indices.numel() == 0:
                continue
            for (
                row,
                daughter,
                direct_id,
                local_id,
                heavy_id,
                direct_category,
                local_category,
            ) in layout:
                object_indices = assignments[event_indices, row, daughter].long()
                valid = (
                    assignment_index_mask[event_indices, row, daughter].bool()
                    & object_indices.ge(0)
                    & object_indices.lt(num_objects)
                )
                event = event_indices[valid]
                obj = object_indices[valid]
                if event.numel() == 0:
                    continue
                match_count.index_put_(
                    (event, obj),
                    torch.ones_like(event),
                    accumulate=True,
                )
                for target, value in zip(
                    instance_metadata,
                    (direct_id, local_id, heavy_id),
                ):
                    target[event, obj] = value
                for target, value in zip(
                    category_metadata,
                    (direct_category, local_category),
                ):
                    target[event, obj] = value

        object_valid = match_count.eq(1)
        direct, local, heavy = instance_metadata
        direct_category, local_category = category_metadata
        valid_pairs = (
            pair_mask.bool()
            & object_valid.unsqueeze(2)
            & object_valid.unsqueeze(1)
            & torch.ones(
                (num_objects, num_objects), dtype=torch.bool, device=device
            ).triu(diagonal=1).unsqueeze(0)
        )
        same_direct = direct.unsqueeze(2).eq(direct.unsqueeze(1)) & valid_pairs
        same_local = local.unsqueeze(2).eq(local.unsqueeze(1)) & valid_pairs
        same_heavy = heavy.unsqueeze(2).eq(heavy.unsqueeze(1)) & valid_pairs
        inconsistent = (same_direct & ~same_local) | (same_local & ~same_heavy)
        valid_pairs = valid_pairs & ~inconsistent
        relations = torch.stack(
            (same_heavy, same_local, same_direct), dim=-1
        ) & valid_pairs.unsqueeze(-1)
        categories = torch.full(
            (*valid_pairs.shape, len(LEVELS)), -1, dtype=torch.long, device=device
        )
        categories[..., LEVELS["decay_system"]] = torch.where(
            same_local,
            local_category.unsqueeze(2).expand(-1, -1, num_objects),
            -1,
        )
        categories[..., LEVELS["sibling"]] = torch.where(
            same_direct,
            direct_category.unsqueeze(2).expand(-1, -1, num_objects),
            -1,
        )

        bucket = torch.full(
            valid_pairs.shape, -1, dtype=torch.long, device=device
        )
        bucket[valid_pairs & ~relations[..., 0]] = BUCKETS["unrelated"]
        bucket[relations[..., 0] & ~relations[..., 1]] = BUCKETS["heavy_ancestor"]
        bucket[relations[..., 1] & ~relations[..., 2]] = BUCKETS["decay_system"]
        bucket[relations[..., 2]] = BUCKETS["sibling"]
        return {
            "relations": relations,
            "categories": categories,
            "bucket": bucket,
            "valid": valid_pairs,
            "num_inconsistent_pairs": inconsistent.sum(),
        }


class ReferenceLoss(HierarchicalPairContrastiveLoss):
    """_level_loss as in core a2f8baf (filters anchors per chunk)."""

    def _level_loss(
        self,
        z: Tensor,
        local: dict[str, Tensor],
        level: int,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        anchors = torch.nonzero(
            local["relations"][:, level] & local["categories"][:, level].ge(0),
            as_tuple=False,
        ).flatten()
        loss_sum = z.sum() * 0.0
        valid_count = 0
        counts = {
            "num_same_event_positives": z.new_zeros(()),
            "num_cross_event_positives": z.new_zeros(()),
            "num_endpoint_negatives": z.new_zeros(()),
            "num_random_negatives": z.new_zeros(()),
        }

        for start in range(0, anchors.numel(), self.anchor_chunk_size):
            index = anchors[start:start + self.anchor_chunk_size]
            logits = z[index] @ z.transpose(0, 1) / self.temperature
            same_event, positive, endpoint_negative, random_candidates = (
                build_contrastive_masks(local, index, level)
            )
            random_negative = self._sample_random_negatives(random_candidates)
            negative = endpoint_negative | random_negative
            valid = positive.any(dim=1) & negative.any(dim=1)
            if not valid.any():
                continue
            # Filter before logsumexp: empty groups must not produce NaN gradients.
            per_anchor = self._anchor_losses(
                logits[valid], positive[valid], negative[valid],
            )
            loss_sum = loss_sum + per_anchor.sum()
            valid_count += int(valid.sum())
            counts["num_same_event_positives"] += (
                positive[valid] & same_event[valid]
            ).sum()
            counts["num_cross_event_positives"] += (
                positive[valid] & ~same_event[valid]
            ).sum()
            counts["num_endpoint_negatives"] += endpoint_negative[valid].sum()
            counts["num_random_negatives"] += random_negative[valid].sum()

        count = z.new_tensor(float(valid_count))
        return loss_sum / count.clamp_min(1.0), count, counts


def _batch(labeler, seed, batch=24, objects=10):
    generator = torch.Generator().manual_seed(seed)
    rows, daughters = labeler.num_assignment_rows, labeler.num_assignment_daughters
    # Extra rows/daughters and out-of-range indices must be ignored; duplicate
    # indices make objects ambiguous (matched twice).
    assignments = torch.randint(-2, objects + 2, (batch, rows + 1, daughters + 1), generator=generator)
    index_mask = torch.rand(batch, rows + 1, daughters + 1, generator=generator) < 0.85
    # Process ids include one unknown id (len(DIAGRAMS)).
    process_ids = torch.randint(0, len(DIAGRAMS) + 1, (batch,), generator=generator)
    present = torch.rand(batch, objects, generator=generator) < 0.8
    pair_mask = present[:, :, None] & present[:, None, :]
    return assignments, index_mask, process_ids, pair_mask


def _labels(labeler, seed):
    assignments, index_mask, process_ids, pair_mask = _batch(labeler, seed)
    return labeler.build_labels(assignments, index_mask, process_ids, pair_mask)


class VectorizedLabelerParityTest(unittest.TestCase):
    def setUp(self):
        args = dict(event_info=_event_info(), process_info=_process_info(),
                    truth_mother_categories=CATEGORIES, heavy_ancestor_groups=HEAVY)
        self.new = PairRelationLabeler(**args)
        self.reference = ReferenceLabeler(**args)

    def test_labels_identical(self):
        seen_buckets = set()
        for seed in range(40):
            new, reference = _labels(self.new, seed), _labels(self.reference, seed)
            self.assertEqual(set(new), set(reference))
            for key in reference:
                self.assertTrue(torch.equal(new[key], reference[key]), (seed, key))
            seen_buckets |= set(new["bucket"][new["valid"]].unique().tolist())
        # The random batches exercise every relation bucket.
        self.assertEqual(seen_buckets, set(BUCKETS.values()))

    def test_no_valid_objects(self):
        assignments, index_mask, process_ids, pair_mask = _batch(self.new, 0)
        index_mask.zero_()
        for labeler in (self.new, self.reference):
            labels = labeler.build_labels(assignments, index_mask, process_ids, pair_mask)
            self.assertFalse(labels["valid"].any())


class VectorizedLossParityTest(unittest.TestCase):
    def setUp(self):
        args = dict(event_info=_event_info(), process_info=_process_info(),
                    truth_mother_categories=CATEGORIES, heavy_ancestor_groups=HEAVY)
        self.labeler = PairRelationLabeler(**args)

    def _run(self, loss_cls, config, selected, z0, seed):
        z = z0.clone().requires_grad_(True)
        torch.manual_seed(seed)  # random negatives use the global generator
        loss, metrics = loss_cls(config)(z=z, selected=selected)
        loss.backward()
        return loss.detach(), metrics, z.grad

    def test_loss_metrics_gradients_match(self):
        levels = ["decay_system", "sibling"]
        for seed, balance, cap, chunk in itertools.product(
                range(6), ("none", "positive_negative"), (0, 2, 64), (3, 256)):
            config = dict(temperature=0.1, candidate_balance=balance, enabled_levels=levels,
                          level_weights={"decay_system": 1.0, "sibling": 0.5},
                          max_random_negatives_per_anchor=cap, anchor_chunk_size=chunk)
            selected = self.labeler.select_valid_pairs(_labels(self.labeler, seed))
            generator = torch.Generator().manual_seed(100 + seed)
            z0 = torch.nn.functional.normalize(
                torch.randn(selected["batch"].numel(), 16, generator=generator), dim=-1)
            new = self._run(HierarchicalPairContrastiveLoss, config, selected, z0, seed)
            reference = self._run(ReferenceLoss, config, selected, z0, seed)
            context = (seed, balance, cap, chunk)
            torch.testing.assert_close(new[0], reference[0], rtol=1e-5, atol=1e-6, msg=str(context))
            self.assertEqual(set(new[1]), set(reference[1]))
            for key in reference[1]:
                torch.testing.assert_close(new[1][key].float(), reference[1][key].float(),
                                           rtol=1e-5, atol=1e-6, msg=f"{context} {key}")
            torch.testing.assert_close(new[2], reference[2], rtol=1e-5, atol=1e-6, msg=str(context))
            self.assertTrue(torch.isfinite(new[2]).all())

    def test_has_anchors_without_partners(self):
        # Guard that the cases the stand-in handles actually occur above.
        selected = self.labeler.select_valid_pairs(_labels(self.labeler, 0))
        loss = HierarchicalPairContrastiveLoss(dict(max_random_negatives_per_anchor=0))
        level = LEVELS["sibling"]
        anchors = torch.nonzero(selected["relations"][:, level]
                                & selected["categories"][:, level].ge(0)).flatten()
        _, positive, endpoint_negative, _ = build_contrastive_masks(selected, anchors, level)
        valid = positive.any(1) & endpoint_negative.any(1)
        self.assertTrue(valid.any())
        self.assertFalse(valid.all())


if __name__ == "__main__":
    unittest.main()
