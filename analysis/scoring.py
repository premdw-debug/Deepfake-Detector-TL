"""Turn a model score into wording for the UI.

IMPORTANT: `p_fake` is a softmax output of a fine-tuned network. It is NOT a calibrated probability:
"0.97" does not mean "97% chance this is fake". The band edges below are provisional placeholders
(see config/settings.py) until we choose them on labelled validation data.
"""
from __future__ import annotations

from config.settings import SETTINGS

REAL = "Real-looking"
FAKE = "AI-manipulated"
INCONCLUSIVE = "Inconclusive"


def interpret_score(p_fake: float, low: float | None = None, high: float | None = None) -> str:
    low = SETTINGS.uncertain_low if low is None else low
    high = SETTINGS.uncertain_high if high is None else high
    if not 0.0 <= low <= high <= 1.0:
        raise ValueError("Need 0 <= low <= high <= 1")
    if p_fake >= high:
        return FAKE
    if p_fake <= low:
        return REAL
    return INCONCLUSIVE
