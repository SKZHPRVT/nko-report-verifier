#!/usr/bin/env python3
"""Запуск A/B-экспериментов и вывод сводных таблиц в консоль."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from nko_processor.ab_evaluation import run_all_experiments


def _print_header(title: str) -> None:
    print()
    print("=" * 80)
    print(f"  {title}")
    print("=" * 80)


def _print_subheader(title: str) -> None:
    print(f"\n--- {title}")


def _print_table(headers: list[str], rows: list[list[str]]) -> None:
    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            col_widths[i] = max(col_widths[i], len(str(cell)))

    fmt = " | ".join(f"{{:<{w}}}" for w in col_widths)
    separator = "-+-".join("-" * w for w in col_widths)

    print(fmt.format(*headers))
    print(separator)
    for row in rows:
        print(fmt.format(*row))


def _format_pct(v: float) -> str:
    return f"{v:.1%}"


def _format_ms(v: float) -> str:
    return f"{v:.3f}"


def main() -> None:
    _print_header("A/B-ЭКСПЕРИМЕНТЫ: ИНТЕЛЛЕКТУАЛЬНЫЙ ПОМОЩНИК НКО")

    results = run_all_experiments()

    # ====================================================================
    # Эксперимент A/B №1: verify_claims Baseline vs Production
    # ====================================================================
    _print_subheader("A/B №1: verify_claims — Baseline vs Production")

    exp1 = results["experiment_ab1_verification"]
    cases_count = exp1["cases_count"]
    bl = exp1["baseline"]
    pr = exp1["production"]

    _print_table(
        ["Метрика", "Baseline", "Production", "Прирост"],
        [
            ["Accuracy", _format_pct(bl["accuracy"]), _format_pct(pr["accuracy"]),
             _format_pct(pr["accuracy"] - bl["accuracy"])],
            ["Precision", _format_pct(bl["precision"]), _format_pct(pr["precision"]),
             _format_pct(pr["precision"] - bl["precision"])],
            ["Recall", _format_pct(bl["recall"]), _format_pct(pr["recall"]),
             _format_pct(pr["recall"] - bl["recall"])],
            ["F1", _format_pct(bl["f1"]), _format_pct(pr["f1"]),
             _format_pct(pr["f1"] - bl["f1"])],
            ["Ср. задержка (мс)", _format_ms(bl["avg_latency_ms"]),
             _format_ms(pr["avg_latency_ms"]),
             f"{pr['avg_latency_ms']/bl['avg_latency_ms']:.1f}x" if bl["avg_latency_ms"] > 0 else "N/A"],
        ],
    )
    print(f"\nКейсов в бенчмарке: {cases_count}")
    print(f"Baseline: точное совпадение без нормализации, tolerance=0.0")
    print(f"Production: лемматизация + стемминг, claim_tolerance=0.05")

    # ====================================================================
    # Эксперимент A/B №2: Чувствительность deviation_threshold
    # ====================================================================
    _print_subheader("A/B №2: Чувствительность deviation_threshold")

    exp2 = results["experiment_ab2_sensitivity"]
    exp2_results = exp2["results"]

    _print_table(
        ["Порог", "Всего проблем", "big_deviation", "no_target", "no_unit", "out_of_range", "FP_rate"],
        [
            [
                k,
                str(v["total_issues"]),
                str(v["big_deviation"]),
                str(v["no_target"]),
                str(v["no_unit"]),
                str(v["out_of_range"]),
                f"{v['fp_rate']:.3f}",
            ]
            for k, v in exp2_results.items()
        ],
    )
    print("\nАнализ на реальном датасете (part3_indicators, 15 показателей).")
    print("FP_rate = big_deviation / общее_число_показателей.")

    # ====================================================================
    # ИТОГИ
    # ====================================================================
    _print_subheader("ИТОГИ")
    print(f"  Экспериментов запущено: 2")
    print(f"  A/B №1: Baseline vs Production для verify_claims ({cases_count} кейсов)")
    print(f"  A/B №2: Sensitivity analysis для deviation_threshold (4 значения)")
    print()
    print("Готово.")


if __name__ == "__main__":
    main()
