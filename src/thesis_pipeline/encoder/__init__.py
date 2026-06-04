"""Stage 5 encoder modules."""

from .adaptive_conditioning import FailureAwareEncoder, FailureAwareEncoderTorch
from .film_blocks import apply_film
from .latent_modulation import modulate_latent_embeddings

__all__ = [
    "FailureAwareEncoder",
    "FailureAwareEncoderTorch",
    "apply_film",
    "modulate_latent_embeddings",
]
