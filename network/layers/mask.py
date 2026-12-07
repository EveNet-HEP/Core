import torch
from torch import nn


def event_token_read_mask(object_mask, attn_mask=None):
    """Objects may read all-event summaries only if no valid source is blocked."""
    valid = object_mask.squeeze(-1).bool()
    if attn_mask is None:
        return valid[..., None]
    if attn_mask.ndim == 2:
        attn_mask = attn_mask[None, None]
    elif attn_mask.ndim == 3:
        attn_mask = attn_mask[:, None]
    elif attn_mask.ndim != 4:
        raise ValueError("attn_mask must have shape [N,N], [B,N,N], or [B,H,N,N]")
    blocked = attn_mask if attn_mask.dtype == torch.bool else (
        torch.isneginf(attn_mask) | (attn_mask == torch.finfo(attn_mask.dtype).min)
    )
    # Summaries mix heads, so a restriction in any head applies to the readout.
    restricted = (blocked & valid[:, None, None, :]).any(dim=-1).any(dim=1)
    return (valid & ~restricted)[..., None]


# noinspection PyMethodMayBeStatic
class IdentityMasking(nn.Module):
    def forward(self, values, sequence_mask):
        return values


# noinspection PyMethodMayBeStatic
class MultiplicativeMasking(nn.Module):
    def forward(self, values, sequence_mask):
        return values * sequence_mask.to(values.dtype)


# noinspection PyMethodMayBeStatic
class FillingMasking(nn.Module):
    def forward(self, values, sequence_mask):
        return torch.masked_fill(values, ~sequence_mask, 0.0)


# noinspection SpellCheckingInspection
def create_masking(masking: str) -> nn.Module:
    masking = masking.lower().replace("_", "").replace(" ", "")

    if masking == "multiplicative":
        return MultiplicativeMasking()
    elif masking == "filling":
        return FillingMasking()
    else:
        return IdentityMasking()

