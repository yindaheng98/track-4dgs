"""Gradient helpers."""

import torch


class ClampGradient(torch.autograd.Function):
    """Identity in forward, element-wise clamp in backward."""

    @staticmethod
    def forward(ctx, value: torch.Tensor, min: float | None, max: float | None) -> torch.Tensor:
        ctx.min = min
        ctx.max = max
        return value

    @staticmethod
    def backward(ctx, gradient: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        if ctx.min is None and ctx.max is None:
            return gradient, None, None
        return gradient.clamp(min=ctx.min, max=ctx.max), None, None
