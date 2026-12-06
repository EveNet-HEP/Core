"""Predicted segmentation feedback for shared-weight recycling."""

import torch
from torch import nn


class SegmentationPairHypothesis(nn.Module):
    def __init__(self, num_classes: int, pair_dim: int):
        super().__init__()
        if num_classes < 2:
            raise ValueError("Refinement requires at least one non-null segmentation class")
        # Class zero is the existing segmentation no-object label.
        self.num_classes = num_classes
        self.projection = nn.Linear(num_classes - 1, pair_dim)

    def forward(self, prediction, pair_mask):
        shape = (*pair_mask.shape, self.num_classes - 1)
        if prediction is None:
            hypothesis = self.projection.weight.new_zeros(shape)
        else:
            masks = prediction["pred_masks"].detach().sigmoid()
            classes = prediction["pred_logits"].detach().softmax(-1)[..., 1:]
            if classes.shape[-1] != self.num_classes - 1:
                raise ValueError("Segmentation feedback class count does not match the model")
            hypothesis = torch.einsum("bqi,bqj,bqc->bijc", masks, masks, classes)
        hypothesis = hypothesis.masked_fill(~pair_mask[..., None], 0)
        update = self.projection(hypothesis)
        # Keep the projection in the graph at depth zero, with exactly zero feedback.
        update = update * float(prediction is not None)
        return update.masked_fill(~pair_mask[..., None], 0)


class RecycleSampler:
    """Refinement depth per training forward, identical on every distributed
    worker without communication.

    Every rank draws from a CPU generator seeded with the same value, once
    per training forward, so the sequences agree as long as the ranks run
    the same number of training forwards (which DDP requires anyway). This
    replaces a per-step broadcast from rank 0 plus ``.item()``, which made
    every rank wait for the network and for its own GPU queue.

    The seed defaults to ``torch.initial_seed()`` (set by
    ``seed_everything`` with the same ``Training.seed`` on every rank). The
    first draw checks once, with one all-reduce, that all ranks hold the
    same seed.
    """

    def __init__(self, max_recycles: int, seed=None):
        self.max_recycles = int(max_recycles)
        self.seed = int(torch.initial_seed() if seed is None else seed) % (2 ** 63)
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(self.seed)
        self.draws = 0
        self._ranks_checked = False

    def __call__(self) -> int:
        if not self._ranks_checked:
            self._check_ranks_agree()
            self._ranks_checked = True
        self.draws += 1
        return int(torch.randint(self.max_recycles + 1, (), generator=self.generator))

    def _check_ranks_agree(self) -> None:
        if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
            return
        device = torch.device("cpu")
        if torch.distributed.get_backend() == "nccl":
            device = torch.device("cuda", torch.cuda.current_device())
        # MAX of (seed, -seed) gives (max seed, -min seed) in one call.
        values = torch.tensor([self.seed, -self.seed], dtype=torch.int64, device=device)
        torch.distributed.all_reduce(values, op=torch.distributed.ReduceOp.MAX)
        highest, lowest = int(values[0]), -int(values[1])
        if highest != lowest:
            raise RuntimeError(
                f"Refinement recycle seeds differ across ranks ({lowest}..{highest}); "
                "set Refinement.seed or seed every worker identically"
            )
