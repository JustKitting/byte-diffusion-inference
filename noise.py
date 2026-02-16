"""Noise schedule for discrete diffusion."""

import torch


class GeometricNoise:
    """Geometric noise schedule: sigma(t) = sigma_min^(1-t) * sigma_max^t."""

    def __init__(self, sigma_min=1e-4, sigma_max=25):
        self.sigmas = 1.0 * torch.tensor([sigma_min, sigma_max])

    def rate_noise(self, t):
        s = self.sigmas.to(t.device) if t.is_cuda else self.sigmas
        return s[0] ** (1 - t) * s[1] ** t * (s[1].log() - s[0].log())

    def total_noise(self, t):
        s = self.sigmas.to(t.device) if t.is_cuda else self.sigmas
        return s[0] ** (1 - t) * s[1] ** t

    def __call__(self, t):
        return self.total_noise(t), self.rate_noise(t)
