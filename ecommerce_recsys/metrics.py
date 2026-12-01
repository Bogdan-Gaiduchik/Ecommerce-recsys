"""Метрики качества рекомендаций: Precision@k, Recall@k, NDCG@k, HitRate@k, Coverage@k.

Почему не Accuracy: из сотен товаров релевантны единицы, «ответить мимо» почти всегда
правильно. Precision/Recall не учитывают ПОРЯДОК, а NDCG учитывает (релевантный товар
на 1-м месте лучше, чем на 10-м). Coverage показывает разнообразие выдачи:
система, рекомендующая всем одни и те же хиты, имеет низкое покрытие.
"""
from __future__ import annotations  # современные аннотации типов

import math  # нужен логарифм для NDCG
from collections.abc import Mapping, Sequence  # типы «словарь» и «последовательность» для подсказок


def precision_at_k(recs: Sequence[int], relevant: set[int], k: int) -> float:  # доля верных товаров среди первых k
    if k <= 0:  # k должно быть положительным
        raise ValueError("k должно быть положительным")  # иначе деление на ноль/бессмыслица
    return sum(1 for item in recs[:k] if item in relevant) / k  # число попаданий в топ-k делим на k


def recall_at_k(recs: Sequence[int], relevant: set[int], k: int) -> float:  # какую долю «верных» товаров мы нашли
    if not relevant:  # если у пользователя нет верных товаров
        return 0.0  # доля не определена, возвращаем 0
    return sum(1 for item in recs[:k] if item in relevant) / len(relevant)  # попадания / общее число верных


def ndcg_at_k(recs: Sequence[int], relevant: set[int], k: int) -> float:  # метрика с учётом порядка в выдаче
    """NDCG с бинарной релевантностью."""
    if not relevant:  # нет верных товаров
        return 0.0  # метрика не определена -> 0
    dcg = sum(1.0 / math.log2(pos + 2) for pos, item in enumerate(recs[:k]) if item in relevant)  # за попадание: вес тем больше, чем выше позиция
    ideal = sum(1.0 / math.log2(pos + 2) for pos in range(min(k, len(relevant))))  # идеальный случай: все верные стоят первыми
    return dcg / ideal  # нормируем на идеал, получаем число от 0 до 1


def hit_rate_at_k(recs: Sequence[int], relevant: set[int], k: int) -> float:  # есть ли хотя бы одно попадание
    return 1.0 if any(item in relevant for item in recs[:k]) else 0.0  # 1, если нашли хоть один верный товар, иначе 0


def evaluate(  # сводная оценка по всем пользователям
    recs: Mapping[int, Sequence[int]],  # рекомендации: {user_id: [item_id, ...]}
    truth: Mapping[int, set[int]],  # правильные ответы: {user_id: {item_id, ...}}
    k: int,  # длина выдачи для метрик
    n_catalog_items: int,  # размер каталога (нужен для Coverage)
) -> dict[str, float]:  # возвращает словарь «название метрики -> значение»
    """Усредняет метрики по пользователям из `truth`. Coverage считается по тем же пользователям."""
    users = [u for u, rel in truth.items() if rel]  # берём только пользователей, у которых есть верные товары
    if not users:  # если оценивать некого
        return {"precision": 0.0, "recall": 0.0, "ndcg": 0.0, "hit_rate": 0.0, "coverage": 0.0, "n_users": 0}  # возвращаем нули
    n = len(users)  # сколько пользователей оцениваем
    shown: set[int] = set()  # множество всех показанных товаров (для Coverage)
    sums = {"precision": 0.0, "recall": 0.0, "ndcg": 0.0, "hit_rate": 0.0}  # накопители сумм метрик
    for u in users:  # проходим по каждому пользователю
        lst = list(recs.get(u, []))[:k]  # его выдача, обрезанная до k (если рекомендаций нет — пустой список)
        rel = truth[u]  # множество его верных товаров
        shown.update(lst)  # запоминаем, какие товары показали
        sums["precision"] += precision_at_k(lst, rel, k)  # прибавляем Precision этого пользователя
        sums["recall"] += recall_at_k(lst, rel, k)  # прибавляем Recall
        sums["ndcg"] += ndcg_at_k(lst, rel, k)  # прибавляем NDCG
        sums["hit_rate"] += hit_rate_at_k(lst, rel, k)  # прибавляем HitRate
    out = {name: value / n for name, value in sums.items()}  # делим суммы на число пользователей = средние значения
    out["coverage"] = len(shown) / max(n_catalog_items, 1)  # покрытие = доля каталога, показанная хоть кому-то
    out["n_users"] = n  # записываем, по скольким пользователям считали
    return out  # отдаём итоговый словарь метрик
