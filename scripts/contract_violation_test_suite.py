from __future__ import annotations

import numpy as np

from thesis_pipeline.pipeline.tensor_contracts import Stage4Outputs, Stage5Inputs


def _expect_fail(name: str, fn) -> None:
    try:
        fn()
    except Exception as e:  # expected
        print(f"[PASS] {name}: {type(e).__name__}: {e}")
        return
    raise RuntimeError(f"[FAIL] {name}: expected failure but code passed")


def main() -> None:
    t, c = 100, 12
    valid_u = np.abs(np.random.default_rng(0).normal(size=(t, c)).astype(np.float32))
    valid_p = np.ones(c, dtype=np.float32) / float(c)
    valid_e = np.ones(c, dtype=np.float32) * 0.1
    valid_a = np.ones(c, dtype=np.float32) * 0.1
    valid_g = np.ones(c, dtype=np.float32)
    valid_b = np.zeros(c, dtype=np.float32)

    # Baseline valid construction should pass.
    s4 = Stage4Outputs(
        uncertainty_maps=valid_u,
        corruption_probs=valid_p,
        epistemic_scores=valid_e,
        aleatoric_scores=valid_a,
        film_gamma=valid_g,
        film_beta=valid_b,
    )
    _ = Stage5Inputs(ecg_tensor=np.zeros((t, c), dtype=np.float32), uncertainty_outputs=s4)
    print("[PASS] valid Stage4/Stage5 contracts")

    _expect_fail(
        "Stage4 bad probs range",
        lambda: Stage4Outputs(
            uncertainty_maps=valid_u,
            corruption_probs=np.ones(c, dtype=np.float32) * 1.2,
            epistemic_scores=valid_e,
            aleatoric_scores=valid_a,
            film_gamma=valid_g,
            film_beta=valid_b,
        ),
    )
    _expect_fail(
        "Stage4 bad gamma bounds",
        lambda: Stage4Outputs(
            uncertainty_maps=valid_u,
            corruption_probs=valid_p,
            epistemic_scores=valid_e,
            aleatoric_scores=valid_a,
            film_gamma=np.ones(c, dtype=np.float32) * 2.0,
            film_beta=valid_b,
        ),
    )
    _expect_fail(
        "Stage5 lead mismatch",
        lambda: Stage5Inputs(ecg_tensor=np.zeros((t, c - 1), dtype=np.float32), uncertainty_outputs=s4),
    )
    _expect_fail(
        "Stage5 temporal mismatch",
        lambda: Stage5Inputs(ecg_tensor=np.zeros((t - 1, c), dtype=np.float32), uncertainty_outputs=s4),
    )
    print("contract_violation_test_suite=OK")


if __name__ == "__main__":
    main()
