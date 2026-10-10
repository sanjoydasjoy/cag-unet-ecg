"""Electrode-level acquisition-failure simulation (C1) and the dipole-correlated comparison arm."""

from .engine import (
    DipoleCorruptionEngine,
    ElectrodeCorruptionEngine,
    default_dipole_config,
    default_electrode_config,
)
from .lead_matrix import (
    DIPOLE_TO_LEADS,
    ELECTRODES,
    LEAD_FROM_ELECTRODES,
    LEAD_NAMES,
    SIGNAL_ELECTRODES,
    electrodes_to_leads,
    leads_to_electrodes,
)

__all__ = [
    "DIPOLE_TO_LEADS",
    "DipoleCorruptionEngine",
    "ELECTRODES",
    "ElectrodeCorruptionEngine",
    "LEAD_FROM_ELECTRODES",
    "LEAD_NAMES",
    "SIGNAL_ELECTRODES",
    "default_dipole_config",
    "default_electrode_config",
    "electrodes_to_leads",
    "leads_to_electrodes",
]
