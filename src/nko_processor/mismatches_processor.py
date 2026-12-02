"""Обнаружение несовпадений показателей (detect_mismatches)."""

from .catalog_loader import get_deviation_threshold, get_indicator_ranges


def detect_mismatches(indicators: list[dict]) -> list[dict]:
    """Обнаруживает проблемные показатели по заданным правилам.

    Проверяет каждый показатель на:
    - no_target: target_value is None
    - no_unit: unit is None или пустая строка
    - out_of_range: value выходит за пределы [min, max] для indicator_type
    - big_deviation: |value - target| / |target| > deviation_threshold

    При нескольких проблемах у одного показателя — возвращается
    по отдельной записи на каждую проблему.

    Args:
        indicators: Список показателей вида:
            {"id": str, "name": str, "indicator_type": str,
             "value": float, "target_value": float | None, "unit": str | None}

    Returns:
        Список словарей с ключами:
        - id (str): id показателя
        - issue ("no_target" | "big_deviation" | "no_unit" | "out_of_range")
        - detail (str): описание проблемы
    """
    threshold = get_deviation_threshold()
    ranges = get_indicator_ranges()
    issues: list[dict] = []

    for ind in indicators:
        ind_id = ind["id"]
        ind_name = ind["name"]
        ind_type = ind["indicator_type"]
        value = ind["value"]
        target_value = ind.get("target_value")
        unit = ind.get("unit")

        # --- no_target ---
        if target_value is None:
            issues.append({
                "id": ind_id,
                "issue": "no_target",
                "detail": f"Показатель '{ind_name}' ({ind_id}) не имеет target_value.",
            })

        # --- no_unit ---
        if not unit or unit.strip() == "":
            issues.append({
                "id": ind_id,
                "issue": "no_unit",
                "detail": f"Показатель '{ind_name}' ({ind_id}) не имеет единицы измерения.",
            })

        # --- out_of_range ---
        if ind_type in ranges:
            type_range = ranges[ind_type]
            min_val = type_range.get("min")
            max_val = type_range.get("max")

            if min_val is not None and value < min_val:
                issues.append({
                    "id": ind_id,
                    "issue": "out_of_range",
                    "detail": (
                        f"Показатель '{ind_name}' ({ind_id}) имеет значение {value}, "
                        f"выходит за нижнюю границу [{min_val}, {max_val}] "
                        f"для типа '{ind_type}'."
                    ),
                })

            if max_val is not None and value > max_val:
                issues.append({
                    "id": ind_id,
                    "issue": "out_of_range",
                    "detail": (
                        f"Показатель '{ind_name}' ({ind_id}) имеет значение {value}, "
                        f"выходит за верхнюю границу [{min_val}, {max_val}] "
                        f"для типа '{ind_type}'."
                    ),
                })

        # --- big_deviation ---
        if target_value is not None and target_value != 0:
            denominator = abs(target_value)
            deviation = abs(value - target_value) / denominator

            if deviation > threshold:
                issues.append({
                    "id": ind_id,
                    "issue": "big_deviation",
                    "detail": (
                        f"Показатель '{ind_name}' ({ind_id}): "
                        f"value={value}, target={target_value}, "
                        f"относительное отклонение={deviation:.3f} "
                        f"(порог={threshold})."
                    ),
                })

    return issues
