"""Полный набор автотестов для nko_processor."""

import json
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nko_processor import (
    extract_indicators,
    verify_claims,
    verify_claim_pairs,
    detect_mismatches,
)
from nko_processor.catalog_loader import (
    load_catalog,
    get_claim_tolerance,
    get_deviation_threshold,
    get_units,
    get_indicator_ranges,
)


# ====================================================================
# Тесты загрузки каталога
# ====================================================================

class TestCatalogLoader:
    """Тесты загрузки и кэширования catalog.json."""

    def test_load_catalog_returns_dict(self):
        """load_catalog возвращает словарь."""
        catalog = load_catalog()
        assert isinstance(catalog, dict)

    def test_catalog_has_required_keys(self):
        """catalog.json содержит все обязательные ключи."""
        catalog = load_catalog()
        assert "indicator_types" in catalog
        assert "units" in catalog
        assert "deviation_threshold" in catalog
        assert "claim_tolerance" in catalog

    def test_deviation_threshold_is_0_3(self):
        """deviation_threshold = 0.3 загружается из catalog.json."""
        assert get_deviation_threshold() == pytest.approx(0.3)

    def test_claim_tolerance_is_0_05(self):
        """claim_tolerance = 0.05 загружается из catalog.json."""
        assert get_claim_tolerance() == pytest.approx(0.05)

    def test_units_contains_all_expected(self):
        """units содержит все канонические единицы."""
        units = get_units()
        assert "шт" in units
        assert "набор" in units
        assert "чел" in units
        assert "кг" in units
        assert "балл" in units
        assert "семья" in units

    def test_indicator_ranges(self):
        """indicator_types содержит диапазоны для обоих типов."""
        ranges = get_indicator_ranges()
        assert "количественный" in ranges
        assert "качественный" in ranges
        assert ranges["качественный"]["min"] == 1
        assert ranges["качественный"]["max"] == 5

    def test_catalog_is_cached(self):
        """load_catalog кэширует результат (второй вызов не читает файл)."""
        cat1 = load_catalog()
        cat2 = load_catalog()
        assert cat1 is cat2


# ====================================================================
# Тесты extract_indicators — R1–R8
# ====================================================================

class TestExtractIndicators:
    """Тесты извлечения показателей из текстов R1–R8."""

    def _load_dataset(self) -> dict:
        """Загружает dataset.json."""
        with open(
            Path(__file__).resolve().parents[1] / "dataset.json",
            encoding="utf-8",
        ) as f:
            return json.load(f)

    # --- R1 ---
    def test_r1_extracted_count(self):
        """R1: извлекается минимум 2 показателя."""
        text = self._load_dataset()["part1_texts"][0]["text"]
        result = extract_indicators(text)
        assert len(result) >= 2

    def test_r1_consultations(self):
        """R1: консультации = 5, unit=чел."""
        text = self._load_dataset()["part1_texts"][0]["text"]
        result = extract_indicators(text)
        consult = [r for r in result if "консульт" in r["name"].lower()]
        assert len(consult) >= 1
        c = consult[0]
        assert c["value"] == pytest.approx(5.0)
        assert c["unit"] == "чел"
        assert c["indicator_type"] == "количественный"

    def test_r1_satisfaction(self):
        """R1: удовлетворённость = 4.0, unit=балл, type=качественный."""
        text = self._load_dataset()["part1_texts"][0]["text"]
        result = extract_indicators(text)
        sat = [r for r in result if "удовлетвор" in r["name"].lower()]
        assert len(sat) >= 1
        s = sat[0]
        assert s["value"] == pytest.approx(4.0)
        assert s["unit"] == "балл"
        assert s["indicator_type"] == "качественный"

    # --- R2 ---
    def test_r2_sets_count(self):
        """R2: наборы = 20, unit=набор."""
        text = self._load_dataset()["part1_texts"][1]["text"]
        result = extract_indicators(text)
        sets = [r for r in result if "набор" in r["name"].lower()]
        assert len(sets) >= 1
        assert sets[0]["value"] == pytest.approx(20.0)
        assert sets[0]["unit"] == "набор"

    def test_r2_participants_count(self):
        """R2: участники = 12, unit=чел."""
        text = self._load_dataset()["part1_texts"][1]["text"]
        result = extract_indicators(text)
        parts = [r for r in result if "участник" in r["name"].lower()]
        assert len(parts) >= 1
        assert parts[0]["value"] == pytest.approx(12.0)
        assert parts[0]["unit"] == "чел"

    # --- R3 ---
    def test_r3_volunteers_text_number(self):
        """R3: специалисты = 10.0 (числительное прописью «десять»)."""
        text = self._load_dataset()["part1_texts"][2]["text"]
        result = extract_indicators(text)
        specs = [r for r in result if "специалист" in r["name"].lower()]
        assert len(specs) >= 1
        assert specs[0]["value"] == pytest.approx(10.0)

    def test_r3_scale_value(self):
        """R3: оценка = 4.5 (извлекается числитель, не знаменатель)."""
        text = self._load_dataset()["part1_texts"][2]["text"]
        result = extract_indicators(text)
        evals = [r for r in result if "оценка" in r["name"].lower()]
        assert len(evals) >= 1
        assert evals[0]["value"] == pytest.approx(4.5)
        assert evals[0]["unit"] == "балл"
        assert evals[0]["indicator_type"] == "качественный"

    # --- R4 ---
    def test_r4_participants(self):
        """R4: участники = 8, unit=None."""
        text = self._load_dataset()["part1_texts"][3]["text"]
        result = extract_indicators(text)
        parts = [r for r in result if "участник" in r["name"].lower()]
        assert len(parts) >= 1
        assert parts[0]["value"] == pytest.approx(8.0)
        assert parts[0]["unit"] is None

    def test_r4_recycling(self):
        """R4: вторсырьё = 35, unit=кг."""
        text = self._load_dataset()["part1_texts"][3]["text"]
        result = extract_indicators(text)
        rec = [r for r in result if "вторсырь" in r["name"].lower()]
        assert len(rec) >= 1
        assert rec[0]["value"] == pytest.approx(35.0)
        assert rec[0]["unit"] == "кг"

    # --- R5 ---
    def test_r5_no_numbers(self):
        """R5: нет чисел — возвращает пустой список."""
        text = self._load_dataset()["part1_texts"][4]["text"]
        result = extract_indicators(text)
        assert result == []

    # --- R6 ---
    def test_r6_consultations(self):
        """R6: консультации = 7, unit=None."""
        text = self._load_dataset()["part1_texts"][5]["text"]
        result = extract_indicators(text)
        consults = [r for r in result if "консульт" in r["name"].lower()]
        assert len(consults) >= 1
        assert consults[0]["value"] == pytest.approx(7.0)

    def test_r6_sets(self):
        """R6: наборы = 25, unit=шт."""
        text = self._load_dataset()["part1_texts"][5]["text"]
        result = extract_indicators(text)
        sets = [r for r in result if "набор" in r["name"].lower()]
        assert len(sets) >= 1
        assert sets[0]["value"] == pytest.approx(25.0)
        assert sets[0]["unit"] == "шт"

    def test_r6_quality(self):
        """R6: качество = 3, unit=балл, type=качественный."""
        text = self._load_dataset()["part1_texts"][5]["text"]
        result = extract_indicators(text)
        quality = [r for r in result if "качество" in r["name"].lower()]
        assert len(quality) >= 1
        assert quality[0]["value"] == pytest.approx(3.0)
        assert quality[0]["unit"] == "балл"
        assert quality[0]["indicator_type"] == "качественный"

    # --- R7 ---
    def test_r7_children(self):
        """R7: дети = 14, unit=None."""
        text = self._load_dataset()["part1_texts"][6]["text"]
        result = extract_indicators(text)
        children = [r for r in result if "дет" in r["name"].lower()]
        assert len(children) >= 1
        assert children[0]["value"] == pytest.approx(14.0)
        assert children[0]["unit"] is None

    def test_r7_preparations(self):
        """R7: заготовки = 28, unit=шт."""
        text = self._load_dataset()["part1_texts"][6]["text"]
        result = extract_indicators(text)
        prep = [r for r in result if "заготов" in r["name"].lower()]
        assert len(prep) >= 1
        assert prep[0]["value"] == pytest.approx(28.0)
        assert prep[0]["unit"] == "шт"

    # --- R8 ---
    def test_r8_participants(self):
        """R8: участники = 6, unit=None."""
        text = self._load_dataset()["part1_texts"][7]["text"]
        result = extract_indicators(text)
        parts = [r for r in result if "участник" in r["name"].lower()]
        assert len(parts) >= 1
        assert parts[0]["value"] == pytest.approx(6.0)
        assert parts[0]["unit"] is None

    def test_r8_no_materials_or_errors(self):
        """R8: нет чисел для материалов/ошибок — они не извлекаются."""
        text = self._load_dataset()["part1_texts"][7]["text"]
        result = extract_indicators(text)
        names = [r["name"].lower() for r in result]
        assert not any("материал" in n for n in names)
        assert not any("ошибк" in n for n in names)

    # --- Общие тесты ---
    def test_empty_text(self):
        """Пустой текст возвращает пустой список."""
        assert extract_indicators("") == []

    def test_no_numbers(self):
        """Текст без чисел возвращает пустой список."""
        assert extract_indicators("Ничего не произошло.") == []

    def test_all_results_have_required_keys(self):
        """Каждый результат содержит все обязательные ключи."""
        text = "Консультаций 5, участников 10."
        result = extract_indicators(text)
        for r in result:
            assert "name" in r
            assert "indicator_type" in r
            assert "value" in r
            assert "unit" in r
            assert r["indicator_type"] in ("количественный", "качественный")
            assert isinstance(r["name"], str)
            assert isinstance(r["value"], float)

    def test_unit_normalization_chel(self):
        """Единица 'чел.' нормализуется в 'чел'."""
        result = extract_indicators("консультаций 5 чел.")
        assert any(r["unit"] == "чел" for r in result)

    def test_unit_normalization_chelovek(self):
        """Единица 'человек' нормализуется в 'чел'."""
        result = extract_indicators("участников 12 человек")
        assert any(r["unit"] == "чел" for r in result)

    def test_unit_normalization_shtuk(self):
        """Единица 'штук' нормализуется в 'шт'."""
        result = extract_indicators("заготовок 28 штук")
        assert any(r["unit"] == "шт" for r in result)

    def test_unit_normalization_balla(self):
        """Единица 'балла' нормализуется в 'балл'."""
        result = extract_indicators("качество 3 балла")
        assert any(r["unit"] == "балл" for r in result)

    def test_scale_fraction_4_5_over_5(self):
        """Шкала '4.5/5' извлекает 4.5, а не 5."""
        result = extract_indicators("оценка 4.5/5")
        assert any(r["value"] == pytest.approx(4.5) for r in result)
        assert not any(r["value"] == pytest.approx(5.0) for r in result)

    def test_scale_text_four_out_of_five(self):
        """Шкала '4 балла из 5' извлекает 4.0."""
        result = extract_indicators("оценка 4 балла из 5")
        assert any(r["value"] == pytest.approx(4.0) for r in result)

    def test_text_number_one(self):
        """Числительное 'один' преобразуется в 1.0."""
        result = extract_indicators("один участник")
        assert any(r["value"] == pytest.approx(1.0) for r in result)

    def test_text_number_twelve(self):
        """Числительное 'двенадцать' преобразуется в 12.0."""
        result = extract_indicators("двенадцать волонтёров")
        assert any(r["value"] == pytest.approx(12.0) for r in result)


# ====================================================================
# Тесты verify_claims — C1–C8
# ====================================================================

class TestVerifyClaims:
    """Тесты сверки утверждений с записями."""

    def _load_dataset(self) -> dict:
        """Загружает dataset.json."""
        with open(
            Path(__file__).resolve().parents[1] / "dataset.json",
            encoding="utf-8",
        ) as f:
            return json.load(f)

    def test_c1_confirmed(self):
        """C1: 5 vs 5.0 -> confirmed."""
        pairs = self._load_dataset()["part2_claims"]
        c1 = [p for p in pairs if p["id"] == "C1"][0]
        result = verify_claim_pairs([c1])[0]
        assert result["status"] == "confirmed"
        assert result["evidence_id"] == "rec1"

    def test_c2_contradicted(self):
        """C2: 50 vs 20.0 -> contradicted."""
        pairs = self._load_dataset()["part2_claims"]
        c2 = [p for p in pairs if p["id"] == "C2"][0]
        result = verify_claim_pairs([c2])[0]
        assert result["status"] == "contradicted"
        assert result["evidence_id"] == "rec2"

    def test_c3_confirmed(self):
        """C3: 4 vs 4.0 -> confirmed."""
        pairs = self._load_dataset()["part2_claims"]
        c3 = [p for p in pairs if p["id"] == "C3"][0]
        result = verify_claim_pairs([c3])[0]
        assert result["status"] == "confirmed"
        assert result["evidence_id"] == "rec3"

    def test_c4_contradicted(self):
        """C4: 12 vs 10.0 -> contradicted."""
        pairs = self._load_dataset()["part2_claims"]
        c4 = [p for p in pairs if p["id"] == "C4"][0]
        result = verify_claim_pairs([c4])[0]
        assert result["status"] == "contradicted"
        assert result["evidence_id"] == "rec4"

    def test_c5_unverifiable_empty_records(self):
        """C5: пустой список записей -> unverifiable."""
        pairs = self._load_dataset()["part2_claims"]
        c5 = [p for p in pairs if p["id"] == "C5"][0]
        result = verify_claim_pairs([c5])[0]
        assert result["status"] == "unverifiable"
        assert result["evidence_id"] is None

    def test_c6_confirmed(self):
        """C6: 7 vs 7.0 -> confirmed."""
        pairs = self._load_dataset()["part2_claims"]
        c6 = [p for p in pairs if p["id"] == "C6"][0]
        result = verify_claim_pairs([c6])[0]
        assert result["status"] == "confirmed"
        assert result["evidence_id"] == "rec6"

    def test_c7_confirmed(self):
        """C7: 6 vs 6.0 -> confirmed."""
        pairs = self._load_dataset()["part2_claims"]
        c7 = [p for p in pairs if p["id"] == "C7"][0]
        result = verify_claim_pairs([c7])[0]
        assert result["status"] == "confirmed"
        assert result["evidence_id"] == "rec7"

    def test_c8_contradicted(self):
        """C8: 5 vs 3.0 -> contradicted."""
        pairs = self._load_dataset()["part2_claims"]
        c8 = [p for p in pairs if p["id"] == "C8"][0]
        result = verify_claim_pairs([c8])[0]
        assert result["status"] == "contradicted"
        assert result["evidence_id"] == "rec8"

    def test_verify_claim_pairs_returns_correct_count(self):
        """verify_claim_pairs возвращает по одному результату на пару."""
        pairs = self._load_dataset()["part2_claims"]
        results = verify_claim_pairs(pairs)
        assert len(results) == len(pairs)

    def test_verify_claim_pairs_has_all_statuses(self):
        """Среди результатов есть confirmed, contradicted, unverifiable."""
        pairs = self._load_dataset()["part2_claims"]
        results = verify_claim_pairs(pairs)
        statuses = {r["status"] for r in results}
        assert "confirmed" in statuses
        assert "contradicted" in statuses
        assert "unverifiable" in statuses

    def test_verify_claims_no_number_in_claim(self):
        """Утверждение без числа -> unverifiable."""
        result = verify_claims(
            ["благодарные отзывы родителей"],
            [{"id": "r1", "name": "отзывы", "value": 5.0}],
        )
        assert result[0]["status"] == "unverifiable"
        assert result[0]["evidence_id"] is None

    def test_verify_claims_empty_records(self):
        """Пустой список записей -> unverifiable."""
        result = verify_claims(
            ["было 5 консультаций"],
            [],
        )
        assert result[0]["status"] == "unverifiable"

    def test_verify_claims_result_keys(self):
        """Результат содержит все обязательные ключи."""
        result = verify_claims(
            ["было 5 консультаций"],
            [{"id": "r1", "name": "консультации", "value": 5.0}],
        )
        assert "claim" in result[0]
        assert "status" in result[0]
        assert "evidence_id" in result[0]
        assert result[0]["status"] in ("confirmed", "contradicted", "unverifiable")

    def test_verify_claims_batch(self):
        """verify_claims обрабатывает батч из нескольких утверждений."""
        claims = [
            "было 5 консультаций",
            "было 100 волонтёров",
            "нет числа",
        ]
        records = [
            {"id": "r1", "name": "консультации", "value": 5.0},
            {"id": "r2", "name": "волонтёры", "value": 10.0},
        ]
        results = verify_claims(claims, records)
        assert len(results) == 3
        assert results[0]["status"] == "confirmed"
        assert results[1]["status"] == "contradicted"
        assert results[2]["status"] == "unverifiable"

    def test_claim_tolerance_from_catalog(self):
        """claim_tolerance = 0.05 используется из catalog.json."""
        tolerance = get_claim_tolerance()
        assert tolerance == pytest.approx(0.05)

        # Значения в пределах допуска -> confirmed
        result = verify_claims(
            ["было 10.4 консультаций"],
            [{"id": "r1", "name": "консультации", "value": 10.0}],
        )
        assert result[0]["status"] == "confirmed"

        # Значения за пределами допуска -> contradicted
        result = verify_claims(
            ["было 11.0 консультаций"],
            [{"id": "r1", "name": "консультации", "value": 10.0}],
        )
        assert result[0]["status"] == "contradicted"


# ====================================================================
# Тесты detect_mismatches — I1–I15
# ====================================================================

class TestDetectMismatches:
    """Тесты обнаружения несовпадений показателей."""

    def _load_dataset(self) -> dict:
        """Загружает dataset.json."""
        with open(
            Path(__file__).resolve().parents[1] / "dataset.json",
            encoding="utf-8",
        ) as f:
            return json.load(f)

    def test_no_target(self):
        """I5: target_value=None -> no_target."""
        indicators = [{"id": "I5", "name": "Вторсырьё", "indicator_type": "количественный",
                        "value": 35.0, "target_value": None, "unit": "кг"}]
        issues = detect_mismatches(indicators)
        assert any(i["issue"] == "no_target" for i in issues)

    def test_no_unit(self):
        """I7: unit=None -> no_unit."""
        indicators = [{"id": "I7", "name": "Участники", "indicator_type": "количественный",
                        "value": 8.0, "target_value": 10.0, "unit": None}]
        issues = detect_mismatches(indicators)
        assert any(i["issue"] == "no_unit" for i in issues)

    def test_out_of_range_high(self):
        """I6: value=7.0 > max=5 -> out_of_range."""
        indicators = [{"id": "I6", "name": "Оценка качества", "indicator_type": "качественный",
                        "value": 7.0, "target_value": 4.0, "unit": "балл"}]
        issues = detect_mismatches(indicators)
        assert any(i["issue"] == "out_of_range" for i in issues)

    def test_out_of_range_low(self):
        """I9: value=0.0 < min=1 -> out_of_range."""
        indicators = [{"id": "I9", "name": "Отзывы", "indicator_type": "качественный",
                        "value": 0.0, "target_value": 4.0, "unit": "балл"}]
        issues = detect_mismatches(indicators)
        assert any(i["issue"] == "out_of_range" for i in issues)

    def test_big_deviation_i3(self):
        """I3: |3.0-4.5|/4.5 = 0.333 > 0.3 -> big_deviation."""
        indicators = [{"id": "I3", "name": "Удовлетворённость", "indicator_type": "качественный",
                        "value": 3.0, "target_value": 4.5, "unit": "балл"}]
        issues = detect_mismatches(indicators)
        assert any(i["issue"] == "big_deviation" for i in issues)

    def test_big_deviation_i1(self):
        """I1: |5.0-10.0|/10.0 = 0.5 > 0.3 -> big_deviation."""
        indicators = [{"id": "I1", "name": "Консультации", "indicator_type": "количественный",
                        "value": 5.0, "target_value": 10.0, "unit": "шт"}]
        issues = detect_mismatches(indicators)
        assert any(i["issue"] == "big_deviation" for i in issues)

    def test_big_deviation_i2(self):
        """I2: |20.0-50.0|/50.0 = 0.6 > 0.3 -> big_deviation."""
        indicators = [{"id": "I2", "name": "Наборы", "indicator_type": "количественный",
                        "value": 20.0, "target_value": 50.0, "unit": "набор"}]
        issues = detect_mismatches(indicators)
        assert any(i["issue"] == "big_deviation" for i in issues)

    def test_big_deviation_i10(self):
        """I10: |3.0-2.0|/2.0 = 0.5 > 0.3 -> big_deviation."""
        indicators = [{"id": "I10", "name": "Акций", "indicator_type": "количественный",
                        "value": 3.0, "target_value": 2.0, "unit": "шт"}]
        issues = detect_mismatches(indicators)
        assert any(i["issue"] == "big_deviation" for i in issues)

    def test_big_deviation_i13(self):
        """I13: |40.0-30.0|/30.0 = 0.333 > 0.3 -> big_deviation."""
        indicators = [{"id": "I13", "name": "Семей охвачено", "indicator_type": "количественный",
                        "value": 40.0, "target_value": 30.0, "unit": "семья"}]
        issues = detect_mismatches(indicators)
        assert any(i["issue"] == "big_deviation" for i in issues)

    def test_no_deviation_when_target_matches(self):
        """I8: value=28.0, target=28.0 -> нет big_deviation."""
        indicators = [{"id": "I8", "name": "Заготовки", "indicator_type": "количественный",
                        "value": 28.0, "target_value": 28.0, "unit": "шт"}]
        issues = detect_mismatches(indicators)
        assert not any(i["issue"] == "big_deviation" for i in issues)

    def test_no_deviation_when_targets_match(self):
        """I15: value=10.0, target=10.0 -> нет big_deviation."""
        indicators = [{"id": "I15", "name": "Фотоотчётов", "indicator_type": "количественный",
                        "value": 10.0, "target_value": 10.0, "unit": "шт"}]
        issues = detect_mismatches(indicators)
        assert not any(i["issue"] == "big_deviation" for i in issues)

    def test_multiple_issues_same_indicator(self):
        """I9: одновременно out_of_range и big_deviation."""
        indicators = [{"id": "I9", "name": "Отзывы", "indicator_type": "качественный",
                        "value": 0.0, "target_value": 4.0, "unit": "балл"}]
        issues = detect_mismatches(indicators)
        issues_i9 = [i for i in issues if i["id"] == "I9"]
        issue_types = {i["issue"] for i in issues_i9}
        assert "out_of_range" in issue_types
        assert "big_deviation" in issue_types

    def test_i6_multiple_issues(self):
        """I6: value=7.0 -> out_of_range + big_deviation."""
        indicators = [{"id": "I6", "name": "Оценка качества", "indicator_type": "качественный",
                        "value": 7.0, "target_value": 4.0, "unit": "балл"}]
        issues = detect_mismatches(indicators)
        issues_i6 = [i for i in issues if i["id"] == "I6"]
        issue_types = {i["issue"] for i in issues_i6}
        assert "out_of_range" in issue_types
        assert "big_deviation" in issue_types

    def test_full_dataset_part3(self):
        """Прогон всего part3_indicators из dataset.json."""
        dataset = self._load_dataset()
        indicators = dataset["part3_indicators"]
        issues = detect_mismatches(indicators)

        issue_ids = {i["id"] for i in issues}

        # I1: big_deviation
        assert "I1" in issue_ids
        # I2: big_deviation
        assert "I2" in issue_ids
        # I3: big_deviation
        assert "I3" in issue_ids
        # I5: no_target
        assert "I5" in issue_ids
        # I6: out_of_range + big_deviation
        assert "I6" in issue_ids
        # I7: no_unit
        assert "I7" in issue_ids
        # I9: out_of_range + big_deviation
        assert "I9" in issue_ids
        # I10: big_deviation
        assert "I10" in issue_ids
        # I11: no_unit
        assert "I11" in issue_ids
        # I13: big_deviation
        assert "I13" in issue_ids

    def test_detect_mismatches_result_keys(self):
        """Результат содержит все обязательные ключи."""
        indicators = [{"id": "I1", "name": "Тест", "indicator_type": "количественный",
                        "value": 5.0, "target_value": None, "unit": None}]
        issues = detect_mismatches(indicators)
        for issue in issues:
            assert "id" in issue
            assert "issue" in issue
            assert "detail" in issue
            assert issue["issue"] in ("no_target", "big_deviation", "no_unit", "out_of_range")

    def test_deviation_threshold_from_catalog(self):
        """deviation_threshold = 0.3 используется из catalog.json."""
        threshold = get_deviation_threshold()
        assert threshold == pytest.approx(0.3)

        # Граничный случай: отклонение ровно 0.3 -> НЕ big_deviation (строго >)
        indicators = [{"id": "T1", "name": "Тест", "indicator_type": "количественный",
                        "value": 3.5, "target_value": 5.0, "unit": "шт"}]
        issues = detect_mismatches(indicators)
        assert not any(i["issue"] == "big_deviation" for i in issues)

        # Отклонение 0.301 -> big_deviation
        indicators = [{"id": "T2", "name": "Тест", "indicator_type": "количественный",
                        "value": 3.49, "target_value": 5.0, "unit": "шт"}]
        issues = detect_mismatches(indicators)
        assert any(i["issue"] == "big_deviation" for i in issues)

    def test_empty_indicators(self):
        """Пустой список показателей -> пустой список проблем."""
        assert detect_mismatches([]) == []

    def test_no_issues_when_all_clean(self):
        """Все показатели в порядке -> нет проблем."""
        indicators = [
            {"id": "T1", "name": "Тест", "indicator_type": "количественный",
             "value": 10.0, "target_value": 10.0, "unit": "шт"},
            {"id": "T2", "name": "Тест2", "indicator_type": "качественный",
             "value": 3.0, "target_value": 3.0, "unit": "балл"},
        ]
        issues = detect_mismatches(indicators)
        assert issues == []
