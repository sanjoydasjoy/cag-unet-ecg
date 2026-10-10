"""Exact electrode <-> 12-lead geometry (WORK_PLAN 3.1) and the dipole projection (3.5).

Electrodes: RA, LA, LL (limb), RL (right-leg ground, drives common mode only), V1-V6 (chest).
Signal electrodes (9) carry potentials; RL is not measured.

Leads from electrode potentials phi (any common offset cancels):
    I = LA - RA            II = LL - RA           III = LL - LA
    aVR = RA - (LA+LL)/2   aVL = LA - (RA+LL)/2   aVF = LL - (RA+LA)/2
    V_k = phi_Vk - WCT,    WCT = (RA + LA + LL) / 3

so every limb-lead relation (Einthoven, Goldberger) holds exactly for anything produced by this matrix.
A clean recording fixes WCT = 0 (gauge), which makes the 9 potentials recoverable from I, II, V1-V6.
"""

from __future__ import annotations

import numpy as np

LEAD_NAMES: tuple[str, ...] = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
ELECTRODES: tuple[str, ...] = ("RA", "LA", "LL", "RL", "V1", "V2", "V3", "V4", "V5", "V6")
SIGNAL_ELECTRODES: tuple[str, ...] = ("RA", "LA", "LL", "V1", "V2", "V3", "V4", "V5", "V6")
# Column of each signal electrode inside the 10-electrode ordering.
SIGNAL_TO_ELECTRODE_INDEX: tuple[int, ...] = tuple(ELECTRODES.index(e) for e in SIGNAL_ELECTRODES)
RL_INDEX = ELECTRODES.index("RL")
N_SIGNAL = len(SIGNAL_ELECTRODES)
N_ELECTRODES = len(ELECTRODES)
N_LEADS = len(LEAD_NAMES)
_LIMB = (0, 1, 2)  # RA, LA, LL columns inside the signal ordering


def _build_lead_matrix(wct_propagation: bool) -> np.ndarray:
    m = np.zeros((N_LEADS, N_SIGNAL), dtype=np.float64)
    ra, la, ll = _LIMB
    m[0, [ra, la]] = [-1.0, 1.0]
    m[1, [ra, ll]] = [-1.0, 1.0]
    m[2, [la, ll]] = [-1.0, 1.0]
    m[3, [ra, la, ll]] = [1.0, -0.5, -0.5]
    m[4, [ra, la, ll]] = [-0.5, 1.0, -0.5]
    m[5, [ra, la, ll]] = [-0.5, -0.5, 1.0]
    for k in range(6):
        row = 6 + k
        m[row, 3 + k] = 1.0
        if wct_propagation:
            m[row, list(_LIMB)] = -1.0 / 3.0
    return m


LEAD_FROM_ELECTRODES: np.ndarray = _build_lead_matrix(wct_propagation=True)  # (12, 9)
LEAD_FROM_ELECTRODES_NO_WCT: np.ndarray = _build_lead_matrix(wct_propagation=False)


def lead_matrix(wct_propagation: bool = True) -> np.ndarray:
    return LEAD_FROM_ELECTRODES if wct_propagation else LEAD_FROM_ELECTRODES_NO_WCT


def leads_to_electrodes(leads: np.ndarray) -> np.ndarray:
    """(T, 12) leads -> (T, 9) signal-electrode potentials in the WCT = 0 gauge."""
    x = np.asarray(leads, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != N_LEADS:
        raise ValueError(f"Expected (T, 12) leads; got {x.shape}")
    lead_i, lead_ii = x[:, 0], x[:, 1]
    e = np.empty((x.shape[0], N_SIGNAL), dtype=np.float64)
    e[:, 0] = -(lead_i + lead_ii) / 3.0
    e[:, 1] = (2.0 * lead_i - lead_ii) / 3.0
    e[:, 2] = (2.0 * lead_ii - lead_i) / 3.0
    e[:, 3:] = x[:, 6:]
    return e


def electrodes_to_leads(electrodes: np.ndarray, wct_propagation: bool = True) -> np.ndarray:
    """(T, 9) electrode potentials -> (T, 12) leads (float64)."""
    e = np.asarray(electrodes, dtype=np.float64)
    if e.ndim != 2 or e.shape[1] != N_SIGNAL:
        raise ValueError(f"Expected (T, 9) electrode potentials; got {e.shape}")
    return e @ lead_matrix(wct_propagation).T


# ---- Dipole (VCG) projection -------------------------------------------------------------------
# Inverse Dower matrix (Edenbrandt & Pahlm, J Electrocardiol 1988): 8 independent leads -> Frank X, Y, Z.
# Order of the 8 leads: I, II, V1, V2, V3, V4, V5, V6. Coefficients: Table 2 of PMC9106114.
_INVERSE_DOWER = np.array(
    [
        [0.156, -0.010, -0.172, -0.074, 0.122, 0.231, 0.239, 0.194],
        [-0.227, 0.887, 0.057, -0.019, -0.106, -0.022, 0.041, 0.048],
        [0.022, 0.102, -0.229, -0.310, -0.246, -0.063, 0.055, 0.108],
    ],
    dtype=np.float64,
)
_DOWER_FORWARD = np.linalg.pinv(_INVERSE_DOWER)  # (8, 3): VCG -> 8 independent leads
_INDEPENDENT_LEADS = (0, 1, 6, 7, 8, 9, 10, 11)


def _build_dipole_projection() -> np.ndarray:
    """(12, 3) matrix mapping a dipole (X, Y, Z) to all 12 leads; limb relations hold exactly."""
    p = np.zeros((N_LEADS, 3), dtype=np.float64)
    for row8, lead in enumerate(_INDEPENDENT_LEADS):
        p[lead] = _DOWER_FORWARD[row8]
    p[2] = p[1] - p[0]
    p[3] = -(p[0] + p[1]) / 2.0
    p[4] = p[0] - p[1] / 2.0
    p[5] = p[1] - p[0] / 2.0
    return p


DIPOLE_TO_LEADS: np.ndarray = _build_dipole_projection()  # (12, 3)
LEADS_TO_DIPOLE: np.ndarray = _INVERSE_DOWER  # (3, 8) over INDEPENDENT_LEADS


def independent_lead_indices() -> tuple[int, ...]:
    return _INDEPENDENT_LEADS
