"""Quadratic potential V(s) = alpha/2 * sum(s**2)."""
import torch


class OriginalPotential:
    def __init__(self, k=2, constant=1, phase=0):
        if k != 2 or phase != 0:
            raise ValueError("Only k=2 and phase=0 are supported")
        self.k = k
        self.constant = constant
        self.phase = phase

    def compute(self, states):
        return self.constant / self.k * torch.sum((states - self.phase) ** self.k, dim=1)

    def derivative(self, states_in_layer):
        return self.constant * (states_in_layer - self.phase) ** (self.k - 1)
