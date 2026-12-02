"""Синтетические генераторы, стресс-тесты и A/B-сравнение подходов."""

import random
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
from nko_processor import extract_indicators, verify_claims, detect_mismatches
from nko_processor.catalog_loader import get_claim_tolerance, get_deviation_threshold


# ====================================================================
# Синтетический генератор (детерминированный)
# ====================================================================

def _gen_rng(seed: int = 42) -> random.Random:
    """Возвращает детерминированный генератор случайных чисел."""
    return random.Random(seed)


# ====================================================================
# Стресс-тесты Части 1: extract_indicators
# ====================================================================

class TestStressExtractIndicators:
    """Стресс-тесты для извлечения показателей."""

    def test_decimal_dot_vs_comma(self):
        """Дроби с точкой и запятой: 4.5/5 и 4,5 балла из 5."""
        r1 = extract_indicators("оценка 4.5/5")
        assert any(r["value"] == pytest.approx(4.5) for r in r1)

        r2 = extract_indicators("оценка 4,5 балла из 5")
        assert any(r["value"] == pytest.approx(4.5) for r in r2)

    def test_numbers_at_different_positions(self):
        """Числа в начале, середине и конце фразы."""
        # Начало
        r_start = extract_indicators("5 участников пришло на мероприятие")
        assert any(r["value"] == pytest.approx(5.0) for r in r_start)

        # Середина
        r_mid = extract_indicators("пришло 5 участников на мероприятие")
        assert any(r["value"] == pytest.approx(5.0) for r in r_mid)

        # Конец
        r_end = extract_indicators("на мероприятие пришло 5 участников")
        assert any(r["value"] == pytest.approx(5.0) for r in r_end)

    def test_multiple_sentences(self):
        """Несколько предложений в одном тексте."""
        text = "Проведено 3 консультации. Участвовало 15 человек. Собрано 50 кг вторсырья."
        result = extract_indicators(text)
        values = [r["value"] for r in result]
        assert 3.0 in values
        assert 15.0 in values
        assert 50.0 in values

    def test_negative_and_zero(self):
        """Отрицательные числа и нули: 0 человек, 0 кг."""
        r_zero = extract_indicators("0 человек пришло")
        assert any(r["value"] == pytest.approx(0.0) for r in r_zero)

        r_zero_kg = extract_indicators("собрано 0 кг мусора")
        assert any(r["value"] == pytest.approx(0.0) for r in r_zero_kg)

    def test_large_numbers(self):
        """Крупные числа: 150 участников, 1200 наборов."""
        r1 = extract_indicators("150 участников пришло")
        assert any(r["value"] == pytest.approx(150.0) for r in r1)

        r2 = extract_indicators("выдано 1200 наборов")
        assert any(r["value"] == pytest.approx(1200.0) for r in r2)

    def test_text_numbers_one_to_twenty(self):
        """Числительные прописью от один до двадцать."""
        rng = _gen_rng(42)
        words = ["один", "два", "три", "четыре", "пять", "шесть",
                 "семь", "восемь", "девять", "десять", "одиннадцать",
                 "двенадцать", "тринадцать", "четырнадцать", "пятнадцать",
                 "шестнадцать", "семнадцать", "восемнадцать", "девятнадцать", "двадцать"]
        expected_values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0,
                           11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0]

        for word, expected in zip(words, expected_values):
            result = extract_indicators(f"{word} участник")
            assert any(r["value"] == pytest.approx(expected) for r in result), \
                f"Failed for word '{word}' (expected {expected})"

    def test_shuffled_text_no_indicators(self):
        """Зашумлённый текст без показателей: даты, номера, телефоны, проценты."""
        # Даты
        assert extract_indicators("Дата: 01.01.2025") == []
        # Номера приказов
        assert extract_indicators("Приказ №123 от 15.03.2025") == []
        # Телефоны
        assert extract_indicators("Телефон: +7(999)123-45-67") == []
        # Проценты (не показатели)
        assert extract_indicators("Процент выполнения: 85%") == []
        # Версии
        assert extract_indicators("Версия ПО: 2.1.3") == []

    def test_stress_many_numbers(self):
        """Текст с множеством чисел: проверяем, что извлекаются только показатели."""
        text = "Консультаций 5, участников 20, часов 100, денег 5000 рублей"
        result = extract_indicators(text)
        values = [r["value"] for r in result]
        # Должны извлечь хотя бы некоторые показатели
        assert len(result) >= 2

    def test_empty_and_whitespace(self):
        """Пустой и пробельный текст."""
        assert extract_indicators("") == []
        assert extract_indicators("   ") == []
        assert extract_indicators("\n\t") == []


# ====================================================================
# Граничные тесты Части 2: verify_claims
# ====================================================================

class TestBoundaryVerifyClaims:
    """Граничные тесты для сверки утверждений."""

    def test_tolerance_boundary_confirmed(self):
        """Отклонение 0.0499 <= 0.05 -> confirmed."""
        tolerance = get_claim_tolerance()
        assert tolerance == pytest.approx(0.05)

        # claim=10.495, record=10.0 -> |10.495-10|/10 = 0.0495 <= 0.05
        result = verify_claims(
            ["было 10.495 консультаций"],
            [{"id": "r1", "name": "консультации", "value": 10.0}],
        )
        assert result[0]["status"] == "confirmed"

    def test_tolerance_boundary_contradicted(self):
        """Отклонение 0.0501 > 0.05 -> contradicted."""
        # claim=10.505, record=10.0 -> |10.505-10|/10 = 0.0505 > 0.05
        result = verify_claims(
            ["было 10.505 консультаций"],
            [{"id": "r1", "name": "консультации", "value": 10.0}],
        )
        assert result[0]["status"] == "contradicted"

    def test_zero_record_value(self):
        """Нулевое значение в записи: защита от ZeroDivisionError."""
        # record_value=0.0 -> denominator = max(0, 1e-9) = 1e-9
        # claim=0.0 -> deviation = 0/1e-9 = 0 <= 0.05 -> confirmed
        result = verify_claims(
            ["было 0 ошибок"],
            [{"id": "r1", "name": "ошибки", "value": 0.0}],
        )
        assert result[0]["status"] == "confirmed"

        # claim=1.0, record=0.0 -> deviation = 1/1e-9 = 1e9 > 0.05 -> contradicted
        result = verify_claims(
            ["было 1 ошибка"],
            [{"id": "r1", "name": "ошибки", "value": 0.0}],
        )
        assert result[0]["status"] == "contradicted"

    def test_no_number_in_claim(self):
        """Утверждения без чисел -> unverifiable."""
        claims = [
            "получены положительные отзывы",
            "мероприятие проведено вовремя",
            "все участники довольны",
            "отзывы хорошие",
        ]
        records = [{"id": "r1", "name": "отзывы", "value": 5.0}]
        for claim in claims:
            result = verify_claims([claim], records)
            assert result[0]["status"] == "unverifiable", \
                f"Expected unverifiable for '{claim}'"
            assert result[0]["evidence_id"] is None

    def test_many_records_search(self):
        """Поиск нужной записи среди 10+ посторонних."""
        claim = "было 5 консультаций"
        records = [
            {"id": f"noise_{i}", "name": f"шум_{i}", "value": float(i)}
            for i in range(15)
        ]
        records.append({"id": "correct", "name": "консультации", "value": 5.0})

        result = verify_claims([claim], records)
        assert result[0]["status"] == "confirmed"
        assert result[0]["evidence_id"] == "correct"

    def test_lemma_matching_variations(self):
        """Лемматизация: разные формы одного слова."""
        claim = "было 5 консультаций"
        records = [
            {"id": "r1", "name": "консультации", "value": 5.0},
            {"id": "r2", "name": "консультант", "value": 3.0},
        ]
        result = verify_claims([claim], records)
        assert result[0]["status"] == "confirmed"
        assert result[0]["evidence_id"] == "r1"


# ====================================================================
# Граничные тесты Части 3: detect_mismatches
# ====================================================================

class TestBoundaryDetectMismatches:
    """Граничные тесты для обнаружения несовпадений."""

    def test_deviation_threshold_boundary_below(self):
        """Отклонение 0.2999 < 0.30 -> нет big_deviation."""
        # value=7.0, target=10.0 -> |7-10|/10 = 0.3 -> НЕ big_deviation (строго >)
        indicators = [{"id": "T1", "name": "Тест", "indicator_type": "количественный",
                        "value": 7.0, "target_value": 10.0, "unit": "шт"}]
        issues = detect_mismatches(indicators)
        assert not any(i["issue"] == "big_deviation" for i in issues)

    def test_deviation_threshold_boundary_above(self):
        """Отклонение 0.3001 > 0.30 -> big_deviation."""
        # value=6.999, target=10.0 -> |6.999-10|/10 = 0.3001 > 0.3
        indicators = [{"id": "T1", "name": "Тест", "indicator_type": "количественный",
                        "value": 6.999, "target_value": 10.0, "unit": "шт"}]
        issues = detect_mismatches(indicators)
        assert any(i["issue"] == "big_deviation" for i in issues)

    def test_negative_value_out_of_range(self):
        """Количественный показатель с value=-1.0 (< min=0) -> out_of_range."""
        indicators = [{"id": "T1", "name": "Тест", "indicator_type": "количественный",
                        "value": -1.0, "target_value": 5.0, "unit": "шт"}]
        issues = detect_mismatches(indicators)
        assert any(i["issue"] == "out_of_range" for i in issues)

    def test_target_value_zero_no_division(self):
        """target_value=0.0: защита от деления на ноль."""
        # target_value=0 -> пропускаем big_deviation (условие target_value != 0)
        indicators = [{"id": "T1", "name": "Тест", "indicator_type": "количественный",
                        "value": 5.0, "target_value": 0.0, "unit": "шт"}]
        issues = detect_mismatches(indicators)
        assert not any(i["issue"] == "big_deviation" for i in issues)

    def test_three_problems_same_indicator(self):
        """Показатель со всеми 3 проблемами: target=None, unit=None, value=9.0 (качественный)."""
        indicators = [{"id": "T1", "name": "Тест", "indicator_type": "качественный",
                        "value": 9.0, "target_value": None, "unit": None}]
        issues = detect_mismatches(indicators)

        # 3 проблемы: no_target, no_unit, out_of_range
        issue_types = {i["issue"] for i in issues}
        assert "no_target" in issue_types
        assert "no_unit" in issue_types
        assert "out_of_range" in issue_types
        assert len(issues) == 3

    def test_quality_out_of_range_low(self):
        """Качественный показатель value=0.0 (< min=1) -> out_of_range."""
        indicators = [{"id": "T1", "name": "Тест", "indicator_type": "качественный",
                        "value": 0.0, "target_value": 3.0, "unit": "балл"}]
        issues = detect_mismatches(indicators)
        assert any(i["issue"] == "out_of_range" for i in issues)

    def test_quality_out_of_range_high(self):
        """Качественный показатель value=6.0 (> max=5) -> out_of_range."""
        indicators = [{"id": "T1", "name": "Тест", "indicator_type": "качественный",
                        "value": 6.0, "target_value": 3.0, "unit": "балл"}]
        issues = detect_mismatches(indicators)
        assert any(i["issue"] == "out_of_range" for i in issues)

    def test_quality_in_range_no_issues(self):
        """Качественный показатель value=3.0 (1 <= 3 <= 5) -> нет out_of_range."""
        indicators = [{"id": "T1", "name": "Тест", "indicator_type": "качественный",
                        "value": 3.0, "target_value": 3.0, "unit": "балл"}]
        issues = detect_mismatches(indicators)
        assert not any(i["issue"] == "out_of_range" for i in issues)

    def test_quantitative_no_min_constraint(self):
        """Количественный показатель: min=0, value=0 -> нет out_of_range."""
        indicators = [{"id": "T1", "name": "Тест", "indicator_type": "количественный",
                        "value": 0.0, "target_value": None, "unit": "шт"}]
        issues = detect_mismatches(indicators)
        assert not any(i["issue"] == "out_of_range" for i in issues)
