from __future__ import annotations

import numpy as np


def apply_dropout(signal, config):
    """Apply a single zero-dropout window AFTER additive noise.

    Mandatory reference implementation (extended to support 1D/2D signals).

    Config expects:
      - prob: probability of applying dropout
      - length: dropout length in samples

    Optional:
      - fill_value: value to write (default 0.0)
      - lead_indices: list of lead indices for localized 2D dropout
    """
    prob = float(config.get("prob", 0.0))
    length = int(config.get("length", 0))
    fill_value = float(config.get("fill_value", 0.0))
    lead_indices = config.get("lead_indices", None)

    if length <= 0 or prob <= 0.0:
        return signal

    # Reproducibility note:
    # If a caller wants strict seed control, they should pass a numpy Generator via config["rng"].
    rng = config.get("rng", None)
    if rng is None:
        rand = np.random.rand
        randint = np.random.randint
    else:
        if not isinstance(rng, np.random.Generator):
            raise TypeError("config['rng'] must be a numpy.random.Generator")
        rand = rng.random
        randint = rng.integers

    if rand() < prob:
        n = int(signal.shape[0])
        if n <= length:
            start = 0
        else:
            start = int(randint(0, n - length))

        if signal.ndim == 1:
            signal[start : start + length] = fill_value
        elif signal.ndim == 2:
            if lead_indices is None:
                signal[start : start + length, :] = fill_value
            else:
                signal[start : start + length, lead_indices] = fill_value
        else:
            raise ValueError(f"Unsupported signal ndim={signal.ndim}; expected 1D or 2D")

    return signal
