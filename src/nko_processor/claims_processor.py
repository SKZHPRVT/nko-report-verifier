"""Сверка утверждений с записями (verify_claims)."""

import re
from typing import Optional

from .catalog_loader import get_claim_tolerance

# Словарь известных слов: форма → лемма (для сложных случаев)
_KNOWN_LEMMAS: dict[str, str] = {
    "консультаций": "консульт",
    "консультации": "консульт",
    "консультация": "консульт",
    "консультант": "консульт",
    "заготовок": "заготов",
    "заготовки": "заготов",
    "заготовка": "заготов",
    "детей": "дит",
    "дети": "дит",
    "ребят": "дит",
    "вторсырья": "вторсырь",
    "вторсырьё": "вторсырь",
    "качество": "качеств",
    "работы": "работ",
    "оценено": "оцен",
    "баллов": "балл",
    "продуктовых": "продукт",
    "наборов": "набор",
    "наборы": "набор",
    "набор": "набор",
    "акций": "акц",
    "акция": "акц",
    "участников": "участник",
    "участники": "участник",
    "участник": "участник",
    "волонтёров": "волонтёр",
    "волонтёры": "волонтёр",
    "волонтёр": "волонтёр",
    "специалистов": "специалист",
    "специалисты": "специалист",
    "специалист": "специалист",
    "выдано": "выд",
    "обучено": "обуч",
    "проведено": "провед",
    "собрано": "собр",
    "удовлетворённость": "удовлетвор",
    "удовлетворенность": "удовлетвор",
    "оценка": "оцен",
    "отзывов": "отзыв",
    "отзывы": "отзыв",
    "отзыв": "отзыв",
    "часов": "час",
    "час": "час",
    "фотоотчётов": "фотоотчёт",
    "фотоотчёт": "фотоотчёт",
    "семей": "семь",
    "семья": "семь",
    "материалов": "материал",
    "ошибок": "ошибк",
    "квест": "квест",
    "семинар": "семинар",
    "занятие": "занят",
    "резьбе": "резьб",
    "мероприятие": "мероприят",
}


def _normalize_text(text: str) -> str:
    """Нормализует текст: нижний регистр, удаление пунктуации.

    Args:
        text: Исходный текст.

    Returns:
        Нормализованная строка.
    """
    return re.sub(r'[^\w\s]', '', text.lower(), flags=re.UNICODE)


def _simple_lemma(word: str) -> str:
    """Простая лемматизация для русского языка: убирает типичные окончания.

    Сначала проверяет словарь известных слов, затем пробует stripping окончаний.

    Args:
        word: Слово для лемматизации.

    Returns:
        Лемма слова.
    """
    w = word.lower().strip()
    if not w:
        return w

    # Сначала проверяем словарь известных слов
    if w in _KNOWN_LEMMAS:
        return _KNOWN_LEMMAS[w]

    # Пробуем stripping окончаний (сортированы по длине, сначала длинные)
    all_endings = [
        "ование", "ение", "ствие", "ство",
        "ый", "ий", "ая", "яя", "ое", "ее", "ые", "ие",
        "ых", "их", "ого", "его", "ому", "ему",
        "ами", "ями",
        "ам", "ям",
        "ов", "ев", "ёв",
        "а", "я", "о", "е", "ы", "и", "у", "ю", "ё",
        "но", "ть", "ла", "ло", "ли",
    ]

    best_lemma = w
    for ending in all_endings:
        if w.endswith(ending) and len(w) > len(ending) + 2:
            lemma = w[:-len(ending)]
            if len(lemma) < len(best_lemma):
                best_lemma = lemma

    return best_lemma


def _extract_claim_value(claim: str) -> tuple[Optional[float], str]:
    """Извлекает числовое значение из утверждения.

    Args:
        claim: Текст утверждения.

    Returns:
        Кортеж (числовое значение, текст без числа).
    """
    # Ищем арабские числа
    m = re.search(r'(\d+(?:\.\d+)?)', claim)
    if m:
        val = float(m.group(1))
        text_without_num = claim[:m.start()] + claim[m.end():]
        return val, text_without_num

    # Ищем числительные прописью
    from .text_processor import NUMBERS
    words = claim.split()
    for word in words:
        clean = word.lower().rstrip('.,;:!')
        if clean in NUMBERS and NUMBERS[clean] > 0:
            return NUMBERS[clean], claim.replace(word, '', 1)

    return None, claim


def _compute_lemma_intersection(claim_words: list[str], record_words: list[str]) -> float:
    """Вычисляет пересечение лемм между двумя списками слов.

    Args:
        claim_words: Слова из утверждения (уже лемматизированные).
        record_words: Слова из записи (уже лемматизированные).

    Returns:
        Коэффициент пересечения от 0.0 до 1.0.
    """
    set_claim = set(claim_words)
    set_record = set(record_words)

    if not set_claim or not set_record:
        return 0.0

    intersection = set_claim & set_record
    union = set_claim | set_record

    return len(intersection) / len(union) if union else 0.0


def _find_matching_record(
    claim: str,
    records: list[dict],
    claim_value: Optional[float],
) -> tuple[Optional[dict], Optional[str]]:
    """Находит релевантную запись среди records для данного утверждения.

    Использует лемматизацию для сопоставления слов.

    Args:
        claim: Текст утверждения.
        records: Список записей для сверки.
        claim_value: Числовое значение из утверждения.

    Returns:
        Кортеж (наиболее релевантная запись, её id) или (None, None).
    """
    _, claim_text = _extract_claim_value(claim)
    normalized_claim = _normalize_text(claim_text)
    claim_words = [_simple_lemma(w) for w in normalized_claim.split() if w]

    best_record = None
    best_evidence_id = None
    best_score = 0.0

    for record in records:
        record_name = _normalize_text(record.get("name", ""))
        record_words = [_simple_lemma(w) for w in record_name.split() if w]

        score = _compute_lemma_intersection(claim_words, record_words)

        if score > best_score:
            best_score = score
            best_record = record
            best_evidence_id = record.get("id")

    # Минимальный порог релевантности — хотя бы одна общая лемма
    if best_score < 0.2:
        return None, None

    return best_record, best_evidence_id


def verify_claims(
    claims: list[str],
    records: list[dict],
) -> list[dict]:
    """Сверяет список утверждений с записями.

    Для каждого утверждения:
    - Извлекает числовое значение
    - Ищет релевантную запись по пересечению лемм ключевых слов
    - Сравнивает значения с допуском claim_tolerance (0.05 из catalog.json)

    Args:
        claims: Список текстов утверждений.
        records: Список записей вида {"id": str, "name": str, "value": float}.

    Returns:
        Список словарей с ключами:
        - claim (str): текст утверждения
        - status ("confirmed" | "contradicted" | "unverifiable")
        - evidence_id (str | None): id релевантной записи
    """
    tolerance = get_claim_tolerance()
    results: list[dict] = []

    for claim in claims:
        claim_value, claim_text_without_num = _extract_claim_value(claim)

        # Если в утверждении нет числового значения — unverifiable
        if claim_value is None:
            results.append({
                "claim": claim,
                "status": "unverifiable",
                "evidence_id": None,
            })
            continue

        # Ищем релевантную запись
        matching_record, evidence_id = _find_matching_record(claim, records, claim_value)

        if matching_record is None:
            results.append({
                "claim": claim,
                "status": "unverifiable",
                "evidence_id": None,
            })
            continue

        record_value = matching_record.get("value", 0.0)

        # Вычисляем относительное расхождение
        denominator = max(abs(record_value), 1e-9)
        deviation = abs(claim_value - record_value) / denominator

        if deviation <= tolerance:
            status = "confirmed"
        else:
            status = "contradicted"

        results.append({
            "claim": claim,
            "status": status,
            "evidence_id": evidence_id,
        })

    return results


def verify_claim_pairs(pairs: list[dict]) -> list[dict]:
    """Обёртка для прогона батча из dataset.json.

    Каждая пара имеет вид: {"id": str, "claim": str, "records": list[dict]}.

    Args:
        pairs: Список пар claim + records из dataset.json.

    Returns:
        Список результатов верификации.
    """
    all_results: list[dict] = []
    for pair in pairs:
        claim = pair["claim"]
        records = pair["records"]
        result = verify_claims([claim], records)[0]
        result["pair_id"] = pair["id"]
        all_results.append(result)
    return all_results
