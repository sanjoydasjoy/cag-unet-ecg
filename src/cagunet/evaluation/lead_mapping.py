"""PTB-XL lead index mapping used by evaluation metrics."""

from __future__ import annotations

# PTB-XL stores 12-lead ECG in standard WFDB channel order.
# `read_clean_ecg_time_lead()` preserves WFDB `sig_name` order as columns in `(T, 12)`.
# Official PTB-XL channel order (index -> lead name):
PTBXL_LEAD_NAMES: tuple[str, ...] = (
    "I",      # index 0
    "II",     # index 1
    "III",    # index 2
    "aVR",    # index 3
    "aVL",    # index 4
    "aVF",    # index 5
    "V1",     # index 6
    "V2",     # index 7
    "V3",     # index 8
    "V4",     # index 9
    "V5",     # index 10
    "V6",     # index 11
)

DEFAULT_EVAL_LEAD_INDEX = 1  # Lead II


def lead_name_for_index(lead_index: int) -> str:
    """Return PTB-XL lead name for a 0-based channel index."""
    if 0 <= lead_index < len(PTBXL_LEAD_NAMES):
        return PTBXL_LEAD_NAMES[lead_index]
    return f"unknown_index_{lead_index}"
