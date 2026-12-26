"""Manipulation risk score. PLACEHOLDER: the real classifier is built in step 3."""

RISK_MODEL = "placeholder"  # logged with every score, so fake scores can't pass as real ones


def score_risk(message: str) -> float:
    """Return 0.0 (looks honest) to 1.0 (looks manipulative). For now, always 0.0."""
    return 0.0
