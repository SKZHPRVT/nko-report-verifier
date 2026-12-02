"""Загрузка и кэширование справочных данных из catalog.json."""

import json
from pathlib import Path

# Глобальный кэш
_CATALOG: dict | None = None


def load_catalog(path: str | Path | None = None) -> dict:
    """Загружает catalog.json один раз и кэширует результат.

    Args:
        path: Путь к файлу catalog.json. Если None — ищет в корне проекта.

    Returns:
        Словарь с полями indicator_types, units, deviation_threshold, claim_tolerance.
    """
    global _CATALOG
    if _CATALOG is not None:
        return _CATALOG

    if path is None:
        path = Path(__file__).resolve().parents[2] / "catalog.json"
    else:
        path = Path(path)

    with open(path, "r", encoding="utf-8") as f:
        _CATALOG = json.load(f)

    return _CATALOG


def get_units() -> list[str]:
    """Возвращает список канонических единиц измерения из catalog.json."""
    cat = load_catalog()
    return cat["units"]


def get_deviation_threshold() -> float:
    """Возвращает порог отклонения (deviation_threshold) из catalog.json."""
    return load_catalog()["deviation_threshold"]


def get_claim_tolerance() -> float:
    """Возвращает допуск при сверке утверждений (claim_tolerance) из catalog.json."""
    return load_catalog()["claim_tolerance"]


def get_indicator_ranges() -> dict[str, dict[str, float | None]]:
    """Возвращает диапазоны для каждого типа показателей."""
    return load_catalog()["indicator_types"]
