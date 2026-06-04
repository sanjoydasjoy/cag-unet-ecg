from __future__ import annotations


class ConditionMapper:
    """Map hidden state variables into additive-corruption parameters."""

    def _interpolate(self, value: float, bounds: tuple[float, float]) -> float:
        best, worst = bounds
        return float(best - value * (best - worst))

    def map(self, state: dict[str, float]) -> dict[str, float]:
        return {
            "emg": self._interpolate(float(state["motion_level"]), (30.0, -5.0)),
            "bw": self._interpolate(1.0 - float(state["contact_quality"]), (30.0, -5.0)),
            "dropout": float(state["electrode_stability"]) * 0.5,
        }
