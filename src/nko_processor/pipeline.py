"""Пайплайн обработки данных НКО: объединение всех шагов."""

from .text_processor import extract_indicators
from .claims_processor import verify_claims, verify_claim_pairs
from .mismatches_processor import detect_mismatches

__all__ = [
    "extract_indicators",
    "verify_claims",
    "verify_claim_pairs",
    "detect_mismatches",
]
