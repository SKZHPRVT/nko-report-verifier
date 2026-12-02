"""NKO Processor — интеллектуальный помощник по управлению социальными проектами."""

from .pipeline import extract_indicators, verify_claims, detect_mismatches, verify_claim_pairs

__all__ = [
    "extract_indicators",
    "verify_claims",
    "detect_mismatches",
    "verify_claim_pairs",
]
