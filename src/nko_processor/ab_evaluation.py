"""A/B-эксперименты и анализ чувствительности порогов."""

import random
import time
import json
from pathlib import Path
from typing import Any

from .catalog_loader import load_catalog, get_claim_tolerance, get_deviation_threshold


# ====================================================================
# Утилиты метрик
# ====================================================================

def _compute_metrics(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    """Вычисляет Accuracy, Precision, Recall, F1 для мультиклассовой классификации.

    Args:
        y_true: Истинные метки.
        y_pred: Предсказанные метки.

    Returns:
        Словарь с метриками.
    """
    n = len(y_true)
    if n == 0:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    # Accuracy
    accuracy = sum(1 for t, p in zip(y_true, y_pred) if t == p) / n

    # Для каждого класса считаем TP, FP, FN
    classes = set(y_true) | set(y_pred)
    precisions = []
    recalls = []
    f1s = []

    for cls in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    return {
        "accuracy": accuracy,
        "precision": sum(precisions) / len(precisions) if precisions else 0.0,
        "recall": sum(recalls) / len(recalls) if recalls else 0.0,
        "f1": sum(f1s) / len(f1s) if f1s else 0.0,
    }


# ====================================================================
# Эксперимент A/B №1: verify_claims Baseline vs Production
# ====================================================================

def _baseline_normalize(text: str) -> str:
    """Наивная нормализация: только нижний регистр, без стемминга."""
    return text.lower().strip()


def _baseline_find_match(claim: str, records: list[dict]) -> tuple[bool, str | None]:
    """Baseline: точное совпадение слов без стемминга, tolerance=0.0."""
    from .claims_processor import _extract_claim_value
    import re

    claim_value, claim_text = _extract_claim_value(claim)
    if claim_value is None:
        return False, None

    claim_words = set(_baseline_normalize(claim_text).split())
    best_score = 0.0
    best_record = None
    best_id = None

    for record in records:
        record_name = _baseline_normalize(record.get("name", ""))
        record_words = set(record_name.split())

        if not claim_words or not record_words:
            continue

        intersection = claim_words & record_words
        union = claim_words | record_words
        score = len(intersection) / len(union) if union else 0.0

        if score > best_score:
            best_score = score
            best_record = record
            best_id = record.get("id")

    if best_score < 0.3:
        return False, None

    # Tolerance = 0.0 (строгое совпадение)
    record_value = best_record.get("value", 0.0)
    if abs(claim_value - record_value) <= 1e-9:
        return True, best_id
    return False, best_id


def _production_find_match(claim: str, records: list[dict]) -> tuple[bool, str | None]:
    """Production: нормализация/стемминг + claim_tolerance=0.05."""
    from .claims_processor import (
        _extract_claim_value,
        _simple_lemma,
        _normalize_text,
        _compute_lemma_intersection,
    )

    claim_value, claim_text = _extract_claim_value(claim)
    if claim_value is None:
        return False, None

    normalized_claim = _normalize_text(claim_text)
    claim_words = [_simple_lemma(w) for w in normalized_claim.split() if w]

    tolerance = get_claim_tolerance()
    best_score = 0.0
    best_record = None
    best_id = None

    for record in records:
        record_name = _normalize_text(record.get("name", ""))
        record_words = [_simple_lemma(w) for w in record_name.split() if w]

        score = _compute_lemma_intersection(claim_words, record_words)
        if score > best_score:
            best_score = score
            best_record = record
            best_id = record.get("id")

    if best_score < 0.2:
        return False, None

    record_value = best_record.get("value", 0.0)
    denominator = max(abs(record_value), 1e-9)
    deviation = abs(claim_value - record_value) / denominator

    if deviation <= tolerance:
        return True, best_id
    return False, best_id


def _generate_verification_benchmark(seed: int = 42) -> list[dict]:
    """Генерирует 20 размеченных кейсов для верификации."""
    rng = random.Random(seed)

    templates = [
        ("Консультаций было {n}", "консультации", "confirmed"),
        ("Выдано {n} наборов", "наборы выданы", "confirmed"),
        ("Обучено {n} волонтёров", "волонтёров обучено", "confirmed"),
        ("Участников {n}", "участники акции", "confirmed"),
        ("Собрано {n} кг", "вторсырьё", "confirmed"),
        ("Качество {n} баллов", "качество", "confirmed"),
        ("Оценка {n}", "оценка", "confirmed"),
        ("Детей {n}", "дети", "confirmed"),
        ("Заготовок {n}", "заготовки", "confirmed"),
        ("Часов {n}", "часы занятий", "confirmed"),
        ("Семей {n}", "семьи охвачено", "confirmed"),
        ("Фото {n}", "фотоотчёты", "confirmed"),
        ("Акций {n}", "акции", "confirmed"),
        ("Специалистов {n}", "специалисты", "confirmed"),
        ("Сотрудников {n}", "сотрудники", "confirmed"),
        ("Посетителей {n}", "посетители", "confirmed"),
        ("Мероприятий {n}", "мероприятия", "confirmed"),
        ("Отзывов {n}", "отзывы", "confirmed"),
        ("Проектов {n}", "проекты", "confirmed"),
        ("Ресурсов {n}", "ресурсы", "confirmed"),
    ]

    cases = []
    for i, (template, record_name, expected) in enumerate(templates):
        value = rng.uniform(1.0, 50.0)
        # Иногда добавляем шум в claim
        if rng.random() < 0.3:
            noise_words = ["было", "проведено", "получено", "выдано", "собрано"]
            claim = f"{rng.choice(noise_words)} {template.format(n=value)}"
        else:
            claim = template.format(n=value)

        # Иногда добавляем погрешность
        if rng.random() < 0.2:
            noise = rng.uniform(-0.04, 0.04)
            value = value + noise

        record_value = round(value, 1)
        cases.append({
            "id": f"v{i}",
            "claim": claim,
            "records": [{"id": f"r{i}", "name": record_name, "value": record_value}],
            "expected_status": expected,
        })

    # Добавляем кейсы с "contradicted"
    for i in range(5):
        value = rng.uniform(10.0, 100.0)
        record_value = round(value * rng.uniform(0.5, 0.8), 1)
        cases.append({
            "id": f"v20_{i}",
            "claim": f"было {value} консультаций",
            "records": [{"id": f"r20_{i}", "name": "консультации", "value": record_value}],
            "expected_status": "contradicted",
        })

    # Добавляем кейсы без чисел
    for i in range(3):
        cases.append({
            "id": f"v25_{i}",
            "claim": rng.choice(["получены положительные отзывы", "мероприятие проведено", "все довольны"]),
            "records": [{"id": f"r25_{i}", "name": "отзывы", "value": 5.0}],
            "expected_status": "unverifiable",
        })

    return cases[:60]


def experiment_ab1_verification() -> dict[str, Any]:
    """Эксперимент A/B №1: Baseline vs Production для verify_claims.

    Returns:
        Словарь с результатами эксперимента.
    """
    cases = _generate_verification_benchmark(42)

    # Baseline
    baseline_results = []
    baseline_times = []
    for case in cases:
        start = time.perf_counter()
        match, evidence_id = _baseline_find_match(case["claim"], case["records"])
        elapsed = (time.perf_counter() - start) * 1000
        baseline_times.append(elapsed)

        if not match:
            pred_status = "unverifiable"
        else:
            # Baseline: если нашли запись, но значение не совпало точно
            record_value = case["records"][0]["value"]
            # Извлекаем значение из claim
            from .claims_processor import _extract_claim_value
            claim_value, _ = _extract_claim_value(case["claim"])
            if claim_value is not None and abs(claim_value - record_value) > 1e-9:
                pred_status = "contradicted"
            else:
                pred_status = "confirmed"

        baseline_results.append(pred_status)

    # Production
    from .claims_processor import verify_claims

    production_results = []
    production_times = []
    for case in cases:
        start = time.perf_counter()
        result = verify_claims([case["claim"]], case["records"])
        elapsed = (time.perf_counter() - start) * 1000
        production_times.append(elapsed)
        production_results.append(result[0]["status"])

    # Метрики
    true_labels = [c["expected_status"] for c in cases]

    baseline_metrics = _compute_metrics(true_labels, baseline_results)
    production_metrics = _compute_metrics(true_labels, production_results)

    return {
        "experiment": "A/B №1: verify_claims",
        "cases_count": len(cases),
        "baseline": {
            "accuracy": baseline_metrics["accuracy"],
            "precision": baseline_metrics["precision"],
            "recall": baseline_metrics["recall"],
            "f1": baseline_metrics["f1"],
            "avg_latency_ms": sum(baseline_times) / len(baseline_times) if baseline_times else 0,
        },
        "production": {
            "accuracy": production_metrics["accuracy"],
            "precision": production_metrics["precision"],
            "recall": production_metrics["recall"],
            "f1": production_metrics["f1"],
            "avg_latency_ms": sum(production_times) / len(production_times) if production_times else 0,
        },
    }


# ====================================================================
# Эксперимент A/B №2: Чувствительность deviation_threshold
# ====================================================================

def experiment_ab2_sensitivity() -> dict[str, Any]:
    """Эксперимент A/B №2: анализ чувствительности deviation_threshold.

    Returns:
        Словарь с результатами анализа.
    """
    from .mismatches_processor import detect_mismatches

    # Загружаем реальный датасет
    base = Path(__file__).resolve().parents[2]
    dataset_path = base / "dataset.json"
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    indicators = dataset["part3_indicators"]

    thresholds = [0.10, 0.20, 0.30, 0.50]
    results = {}

    for threshold in thresholds:
        # Временно подменяем порог
        from . import mismatches_processor as mp_module
        original_get_threshold = mp_module.get_deviation_threshold

        def patched_get_threshold() -> float:
            return threshold

        mp_module.get_deviation_threshold = patched_get_threshold

        issues = detect_mismatches(indicators)

        # Сбрасываем
        mp_module.get_deviation_threshold = original_get_threshold

        big_dev_count = sum(1 for i in issues if i["issue"] == "big_deviation")
        no_target_count = sum(1 for i in issues if i["issue"] == "no_target")
        no_unit_count = sum(1 for i in issues if i["issue"] == "no_unit")
        out_of_range_count = sum(1 for i in issues if i["issue"] == "out_of_range")
        total_issues = len(issues)

        # FP Rate: оцениваем как долю big_deviation от общего числа показателей
        fp_rate = big_dev_count / len(indicators) if indicators else 0.0

        results[f"threshold={threshold}"] = {
            "total_issues": total_issues,
            "big_deviation": big_dev_count,
            "no_target": no_target_count,
            "no_unit": no_unit_count,
            "out_of_range": out_of_range_count,
            "fp_rate": fp_rate,
        }

    return {
        "experiment": "A/B №2: Чувствительность deviation_threshold",
        "results": results,
    }


# ====================================================================
# Запуск всех экспериментов
# ====================================================================

def run_all_experiments() -> dict[str, Any]:
    """Запускает все A/B-эксперименты.

    Returns:
        Словарь со всеми результатами.
    """
    exp1 = experiment_ab1_verification()
    exp2 = experiment_ab2_sensitivity()

    return {
        "experiment_ab1_verification": exp1,
        "experiment_ab2_sensitivity": exp2,
    }
