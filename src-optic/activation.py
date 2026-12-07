"""Sine encoding, with optional clipping."""
import torch

class SinActivation:
    def __init__(self, limit=None):
        self.limit = limit

    def compute(self, x):
        return torch.sin(torch.clamp(x, -self.limit, self.limit) if self.limit is not None else x)

    def derivative(self, x):
        if self.limit is None:
            return torch.cos(x)
        return torch.where(torch.abs(x) <= self.limit, torch.cos(x), torch.zeros_like(x))
