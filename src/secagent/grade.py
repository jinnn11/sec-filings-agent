"""Score answers against the XBRL-derived gold answer, and label failures."""

from __future__ import annotations

UNIT_SLIP_POWERS = (-9, -6, -3, -2, -1, 1, 2, 3, 6, 9)


def correct(pred: float | None, gold: float, tol: float) -> bool:
    return pred is not None and abs(pred - gold) <= tol


def unit_slip(pred: float | None, gold: float, tol: float) -> bool:
    """Right digits, wrong power of ten (e.g. millions read as thousands)."""
    if pred is None or correct(pred, gold, tol):
        return False
    return any(abs(pred * 10.0**k - gold) <= tol * 10.0**max(k, 0) for k in UNIT_SLIP_POWERS)


def sign_slip(pred: float | None, gold: float, tol: float) -> bool:
    return pred is not None and gold != 0 and abs(-pred - gold) <= tol
