from __future__ import annotations

import numpy as np
import torch

from .film_blocks import apply_film


def modulate_latent_embeddings(
    stage3_tensor: np.ndarray | torch.Tensor,
    film_parameters: dict[str, np.ndarray | torch.Tensor],
) -> np.ndarray | torch.Tensor:
    gamma = film_parameters["gamma"]
    beta = film_parameters["beta"]
    if isinstance(stage3_tensor, torch.Tensor):
        if not isinstance(gamma, torch.Tensor) or not isinstance(beta, torch.Tensor):
            raise TypeError("Torch path requires torch gamma/beta tensors.")
        return apply_film(stage3_tensor, gamma=gamma, beta=beta)
    gamma = np.asarray(gamma, dtype=np.float32)
    beta = np.asarray(beta, dtype=np.float32)
    return apply_film(stage3_tensor, gamma=gamma, beta=beta)
