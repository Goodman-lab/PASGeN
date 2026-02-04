# util/augment.py
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

def vertical_noise(y: torch.Tensor) -> torch.Tensor:
    sigma = 0.05 * y.max().item()
    noise = torch.normal(mean=1.0, std=sigma, size=y.shape, device=y.device)
    return torch.clamp(y * noise, 0., 1.)

def gaussian_smooth(y: torch.Tensor) -> torch.Tensor:
    sigma = 1.25
    y_np = gaussian_filter1d(y.cpu().numpy(), sigma=float(sigma))
    return torch.tensor(y_np, dtype=y.dtype, device=y.device)

def horizontal_shift(y: torch.Tensor, n_pixels: int = 1) -> torch.Tensor:
    shift = np.random.choice([-n_pixels, +n_pixels])
    y_shifted = torch.roll(y, shifts=shift, dims=0)
    return y_shifted, shift

def offset(y: torch.Tensor) -> torch.Tensor:
    mu = 0.2 * y.max().item()
    sigma = 0.05 * y.max().item()
    c = torch.normal(mean=mu, std=sigma, size=(1,), device=y.device)
    return torch.clamp(y + c, 0., 1.)

def multiplicative(y: torch.Tensor) -> torch.Tensor:
    mu = 1.0 + y.std().item()
    noise = torch.normal(mean=mu, std=0.2, size=y.shape, device=y.device)
    return torch.clamp(y * noise, 0., 1.)


AUG_FUNCS = [
    gaussian_smooth,
    horizontal_shift
]

class SpectralAugmentor:
    """
    Randomly picks one of the operators _twice_ and
    returns a list [aug1, aug2].
    """

    def __init__(self):
        self.fns = AUG_FUNCS

    def __call__(self, y: torch.Tensor, mask: torch.Tensor):
        outs = []
        for _ in range(2):
            fn = np.random.choice(self.fns)
            if fn is horizontal_shift:
                y_aug, shift = fn(y)
                mask_i = torch.roll(mask, shifts=shift, dims=0)
            else:
                y_aug = fn(y)
                mask_i = mask.clone()
            outs.append((y_aug, mask_i))
        return outs
