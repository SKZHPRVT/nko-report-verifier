"""Обработка текста: извлечение показателей из текстов НКО."""

import re
from typing import Optional

# --- Числительные прописью (1-20 + 100) ---
NUMBERS: dict[str, float] = {
    "ноль": 0.0,
    "один": 1.0, "одна": 1.0,
    "два": 2.0, "две": 2.0,
    "три": 3.0,
    "четыре": 4.0,
    "пять": 5.0,
    "шесть": 6.0,
    "семь": 7.0,
    "восемь": 8.0,
    "девять": 9.0,
    "десять": 10.0,
    "одиннадцать": 11.0,
    "двенадцать": 12.0,
    "тринадцать": 13.0,
    "четырнадцать": 14.0,
    "пятнадцать": 15.0,
    "шестнадцать": 16.0,
    "семнадцать": 17.0,
    "восемнадцать": 18.0,
    "девятнадцать": 19.0,
    "двадцать": 20.0,
    "сто": 100.0,
}

# Все формы единиц -> каноническая
_UNIT_FORMS: dict[str, str] = {
    "чел.": "чел", "человека": "чел", "человек": "чел",
    "шт": "шт", "шт.": "шт", "штука": "шт", "штуки": "шт", "штук": "шт",
    "набор": "набор", "набора": "набор", "наборов": "набор", "наборы": "набор",
    "кг": "кг", "килограмм": "кг", "килограмма": "кг", "килограммов": "кг",
    "балл": "балл", "балла": "балл", "баллов": "балл", "баллы": "балл",
    "семья": "семья", "семьи": "семья", "семей": "семья",
}

# Ключевые слова для качественных показателей
_QUALITATIVE_KEYWORDS: list[str] = [
    "удовлетворённость", "удовлетворенность",
    "качество", "оценка",
    "отзыв", "отзывы",
    "шкала",
]

# Известные показатели (форма в тексте -> каноническое имя)
_KNOWN_INDICATORS: dict[str, str] = {
    "консультаций": "консультации", "консультации": "консультации",
    "консультация": "консультации", "консультациям": "консультации",
    "наборов": "наборы", "наборы": "наборы", "набора": "наборы",
    "набор": "наборы", "набору": "наборы",
    "участников": "участники", "участник": "участники",
    "участники": "участники", "участникам": "участники",
    "волонтёров": "волонтёры", "волонтёр": "волонтёры",
    "волонтёры": "волонтёры", "волонтёрам": "волонтёры",
    "специалистов": "специалисты", "специалист": "специалисты",
    "специалисты": "специалисты", "специалистам": "специалисты",
    "вторсырья": "вторсырьё", "вторсырьё": "вторсырьё",
    "детей": "дети", "ребят": "дети",
    "заготовок": "заготовки", "заготовка": "заготовки",
    "акций": "акции", "акция": "акции",
    "часов": "часы", "час": "часы",
    "фотоотчётов": "фотоотчёты", "фотоотчёт": "фотоотчёты",
    "семей": "семьи", "семья": "семьи",
    "отзывов": "отзывы", "отзыв": "отзывы",
    "качество": "качество",
    "удовлетворённость": "удовлетворённость",
    "удовлетворенность": "удовлетворённость",
    "оценка": "оценка",
    "продуктовых": "продуктовых наборов",
    "семинар": "семинар",
    "занятие": "занятие",
    "резьбе": "занятие по резьбе",
    "мероприятие": "мероприятие",
    "материалов": "материалов",
    "ошибок": "ошибок",
    "мусора": "мусор",
    "квест": "эко-квест",
}

# Разделители предложений
_SENTENCE_BOUNDARY = re.compile(r'[.,;:!—\n]')


def _normalize_unit(raw: str | None) -> Optional[str]:
    """Приводит единицу измерения к канонической форме.

    Args:
        raw: Сырая строка единицы из текста.

    Returns:
        Каноническая единица или None.
    """
    if not raw:
        return None

    raw_lower = raw.strip().lower()
    canonical_units = ["шт", "набор", "чел", "кг", "балл", "семья"]
    if raw_lower in canonical_units:
        return raw_lower

    for key, canonical in _UNIT_FORMS.items():
        if raw_lower == key or raw_lower.startswith(key):
            return canonical

    return None


def _is_qualitative(text: str) -> bool:
    """Определяет, является ли показатель качественным.

    Args:
        text: Текст, содержащий показатель.

    Returns:
        True если показатель качественный.
    """
    text_lower = text.lower()
    for kw in _QUALITATIVE_KEYWORDS:
        if kw in text_lower:
            return True
    if "балл" in text_lower:
        return True
    return False


def _find_indicator_for_number(text: str, num_pos: int) -> str | None:
    """Находит имя показателя для конкретного числа.

    Ищет в двух зонах и выбирает ближайшее:
    1. Назад до 30 символов (типичный порядок: "участников 8")
    2. Вперёд до 35 символов (для случаев "35 кг вторсырья")

    Качественные показатели (качество, оценка, удовлетворённость)
    ищутся только назад — они стоят ПЕРЕД своим числом.

    Args:
        text: Полный текст.
        num_pos: Позиция числа.

    Returns:
        Имя показателя или None.
    """
    best_name: str | None = None
    best_dist = 999

    # Зона назад: до 30 символов
    ctx_start_before = max(0, num_pos - 30)
    context_before = text[ctx_start_before:num_pos].lower()

    for word, canonical in _KNOWN_INDICATORS.items():
        idx = context_before.rfind(word)
        if idx >= 0:
            dist = len(context_before) - idx - len(word)
            if dist < best_dist:
                best_dist = dist
                best_name = canonical

    # Зона вперёд: до 35 символов
    # Пропускаем качественные показатели — они стоят перед числом
    ctx_end_after = min(len(text), num_pos + 35)
    context_after = text[num_pos:ctx_end_after].lower()

    qualitative_words = {"качество", "оценка", "удовлетворённость", "удовлетворенность"}
    for word, canonical in _KNOWN_INDICATORS.items():
        if word in qualitative_words:
            continue
        idx = context_after.find(word)
        if idx >= 0:
            dist = idx
            if dist < best_dist:
                best_dist = dist
                best_name = canonical

    # Если ни одно известное слово не найдено — возвращаем None,
    # fallback на "показатель" обрабатывается в extract_indicators
    return best_name


def extract_indicators(text: str) -> list[dict]:
    """Извлекает показатели из текста отчёта НКО.

    Args:
        text: Текст отчёта на русском языке.

    Returns:
        Список словарей с ключами:
        - name (str): имя показателя
        - indicator_type ("количественный" | "качественный")
        - value (float): числовое значение
        - unit (str | None): каноническая единица измерения
    """
    results: list[dict] = []
    used_positions: set[int] = set()

    # --- Шаг 1: извлекаем шкалы вида "X.Y/Z" или "X балла из Z" ---
    # Поддержка точки и запятой как разделителя дробной части
    for m in re.finditer(r'(\d+(?:[.,]\d+)?)\s*/\s*(\d+(?:[.,]\d+)?)', text):
        start, end = m.start(), m.end()
        if start in used_positions:
            continue

        value_str = m.group(1).replace(',', '.')
        value = float(value_str)
        name = _find_indicator_for_number(text, start) or "Оценка"

        results.append({
            "name": name,
            "indicator_type": "качественный",
            "value": value,
            "unit": "балл",
        })
        used_positions.update(range(start, end))

    for m in re.finditer(r'(\d+(?:[.,]\d+)?)\s*(?:балла?\s+)?из\s+(\d+(?:[.,]\d+)?)', text):
        start, end = m.start(), m.end()
        if start in used_positions:
            continue

        value_str = m.group(1).replace(',', '.')
        value = float(value_str)
        name = _find_indicator_for_number(text, start) or "Оценка"

        results.append({
            "name": name,
            "indicator_type": "качественный",
            "value": value,
            "unit": "балл",
        })
        used_positions.update(range(start, end))

    # --- Шаг 2: извлекаем арабские числа ---
    # Поддержка нуля и дробей с запятой/точкой
    for m in re.finditer(r'\b(\d+(?:[.,]\d+)?|\.\d+)\b', text):
        start, end = m.start(), m.end()
        if start in used_positions:
            continue

        value_str = m.group(1).replace(',', '.')
        value = float(value_str)

        # Ищем единицу ПОСЛЕ числа (1-2 слова)
        unit = _extract_unit_after(text, end)

        # Ищем имя показателя
        name = _find_indicator_for_number(text, start)
        if not name:
            # Fallback: если рядом найдена единица измерения — используем generic name
            if unit is not None:
                name = "показатель"
            else:
                continue

        # Определяем тип: проверяем только контекст ПЕРЕД числом
        context = text[max(0, start - 15):start]
        indicator_type = "качественный" if _is_qualitative(context) else "количественный"

        results.append({
            "name": name,
            "indicator_type": indicator_type,
            "value": value,
            "unit": unit,
        })
        used_positions.update(range(start, end))

    # --- Шаг 3: извлекаем числительные прописью ---
    for word, num_val in NUMBERS.items():
        if num_val == 0.0:
            continue
        pattern = r'\b' + re.escape(word) + r'\b'
        for m in re.finditer(pattern, text, re.IGNORECASE):
            start, end = m.start(), m.end()
            if start in used_positions:
                continue

            value = num_val
            unit = _extract_unit_after(text, end)
            name = _find_indicator_for_number(text, start)
            if not name:
                # Fallback: если рядом найдена единица измерения — используем generic name
                if unit is not None:
                    name = "показатель"
                else:
                    continue

            context = text[max(0, start - 15):start]
            indicator_type = "качественный" if _is_qualitative(context) else "количественный"

            results.append({
                "name": name,
                "indicator_type": indicator_type,
                "value": value,
                "unit": unit,
            })
            used_positions.update(range(start, end))

    return results


def _extract_unit_after(text: str, pos: int) -> Optional[str]:
    """Извлекает единицу измерения, стоящую после позиции pos.

    Args:
        text: Полный текст.
        pos: Позиция после числа.

    Returns:
        Каноническая единица или None.
    """
    # Берём 2 слова после числа
    rest = text[pos:].strip()
    words = re.findall(r'\b\w+(?:\.\w+)?\b', rest)
    if not words:
        return None

    for word in words[:2]:
        # Пропускаем пунктуацию
        word_clean = word.lower().rstrip('.')
        if not word_clean:
            continue

        # Пропускаем слова, которые являются ТОЛЬКО показателями (не единицами)
        is_indicator = word_clean in _KNOWN_INDICATORS
        is_unit = word_clean in _UNIT_FORMS
        if is_indicator and not is_unit:
            continue

        # Для слов, которые являются И показателем, И единицей (напр. "наборов"),
        # проверяем: если между числом и словом есть запятая — это показатель
        if is_indicator and is_unit:
            word_pos_in_rest = rest.find(word)
            if word_pos_in_rest > 0:
                segment_before = rest[:word_pos_in_rest]
                if ',' in segment_before:
                    continue

        normalized = _normalize_unit(word)
        if normalized:
            return normalized

    return None
