#!/usr/bin/env python3
"""Единая точка входа: прогон всех 3 частей на dataset.json и catalog.json."""

import json
import sys
from pathlib import Path

# Добавляем src в путь для импорта
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from nko_processor import extract_indicators, verify_claim_pairs, detect_mismatches


def _load_json(path: str | Path) -> dict:
    """Загружает JSON-файл.

    Args:
        path: Путь к файлу.

    Returns:
        Загруженный словарь.
    """
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _print_section(title: str) -> None:
    """Выводит заголовок секции."""
    print()
    print("=" * 80)
    print(f"  {title}")
    print("=" * 80)


def _print_table(headers: list[str], rows: list[list[str]]) -> None:
    """Выводит таблицу в консоль.

    Args:
        headers: Заголовки столбцов.
        rows: Строки таблицы.
    """
    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            col_widths[i] = max(col_widths[i], len(cell))

    fmt = " | ".join(f"{{:<{w}}}" for w in col_widths)
    separator = "-+-".join("-" * w for w in col_widths)

    print(fmt.format(*headers))
    print(separator)
    for row in rows:
        print(fmt.format(*row))


def main() -> None:
    """Основная функция: прогон пайплайна."""
    base = Path(__file__).resolve().parent
    dataset_path = base / "dataset.json"
    catalog_path = base / "catalog.json"

    dataset = _load_json(dataset_path)
    print("=" * 80)
    print("  ИНТЕЛЛЕКТУАЛЬНЫЙ ПОМОЩНИК ПО УПРАВЛЕНИЮ СОЦИАЛЬНЫМИ ПРОЕКТАМИ И НКО")
    print("=" * 80)

    # ====================================================================
    # ЧАСТЬ 1: Извлечение показателей (extract_indicators)
    # ====================================================================
    _print_section("ЧАСТЬ 1: Извлечение показателей из текстов (extract_indicators)")

    part1_texts = dataset["part1_texts"]
    all_extracted: list[dict] = []

    for item in part1_texts:
        rid = item["id"]
        text = item["text"]
        indicators = extract_indicators(text)

        print(f"\n--- {rid}: {text}")
        if indicators:
            for ind in indicators:
                print(f"  name={ind['name']}, type={ind['indicator_type']}, "
                      f"value={ind['value']}, unit={ind['unit']}")
            all_extracted.extend(indicators)
        else:
            print("  (нет извлечённых показателей)")

    # ====================================================================
    # ЧАСТЬ 2: Сверка утверждений (verify_claims)
    # ====================================================================
    _print_section("ЧАСТЬ 2: Сверка утверждений (verify_claims)")

    part2_claims = dataset["part2_claims"]
    claim_results = verify_claim_pairs(part2_claims)

    print(f"\n{'ID':<5} | {'Статус':<15} | {'evidence_id':<12} | {'Утверждение'}")
    print("-" * 80)
    for cr in claim_results:
        print(f"{cr['pair_id']:<5} | {cr['status']:<15} | {str(cr['evidence_id']):<12} | {cr['claim']}")

    # ====================================================================
    # ЧАСТЬ 3: Обнаружение несовпадений (detect_mismatches)
    # ====================================================================
    _print_section("ЧАСТЬ 3: Обнаружение несовпадений (detect_mismatches)")

    part3_indicators = dataset["part3_indicators"]
    mismatches = detect_mismatches(part3_indicators)

    if mismatches:
        headers = ["ID", "Проблема", "Детали"]
        rows: list[list[str]] = []
        for m in mismatches:
            rows.append([m["id"], m["issue"], m["detail"]])
        _print_table(headers, rows)
    else:
        print("\nНесовпадения не обнаружены.")

    # ====================================================================
    # ИТОГИ
    # ====================================================================
    _print_section("ИТОГИ")
    print(f"  Извлечено показателей: {len(all_extracted)}")
    print(f"  Проверено утверждений: {len(claim_results)}")
    print(f"  Найдено несовпадений:  {len(mismatches)}")
    print()

    confirmed = sum(1 for c in claim_results if c["status"] == "confirmed")
    contradicted = sum(1 for c in claim_results if c["status"] == "contradicted")
    unverifiable = sum(1 for c in claim_results if c["status"] == "unverifiable")
    print(f"  Утверждения: подтверждено={confirmed}, противоречит={contradicted}, "
          f"неподтверждаемо={unverifiable}")

    no_target = sum(1 for m in mismatches if m["issue"] == "no_target")
    no_unit = sum(1 for m in mismatches if m["issue"] == "no_unit")
    out_of_range = sum(1 for m in mismatches if m["issue"] == "out_of_range")
    big_dev = sum(1 for m in mismatches if m["issue"] == "big_deviation")
    print(f"  Несовпадения: no_target={no_target}, no_unit={no_unit}, "
          f"out_of_range={out_of_range}, big_deviation={big_dev}")
    print()
    print("Готово.")


if __name__ == "__main__":
    main()
