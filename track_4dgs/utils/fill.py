"""Scatter packed valid rows back onto a dense mask."""

import torch


def fill_invalid(
        valid_values: torch.Tensor,
        valid_mask: torch.Tensor,
        fill_value: float) -> torch.Tensor:
    """Write packed ``valid_values`` onto the slots selected by ``valid_mask``.

    ``valid_mask`` is ``[N]`` bool. ``valid_values`` is ``[V, ...]`` and holds
    one row per true mask entry, with ``V == valid_mask.sum()``. The result is
    ``[N, ...]``. Slots where ``valid_mask`` is false are ``fill_value``.
    """
    full_values = valid_values.new_full(
        (valid_mask.shape[0],) + tuple(valid_values.shape[1:]),
        fill_value,
    )
    full_values[valid_mask] = valid_values
    return full_values
