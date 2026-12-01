"""ОФЛАЙН-КОНТУР: подготовка данных -> обучение -> валидация -> сохранение артефактов.

Запуск:  python -m ecommerce_recsys.train

Что делает скрипт (по шагам, их же вы увидите в логе):
 1. Читает data/events.parquet и data/items.parquet, проверяет их.
 2. Режет события ПО ВРЕМЕНИ на train / label / test и проверяет отсутствие утечек.
 3. Обучает базовые модели (Item-to-Item, ALS) на train и по ним строит кандидатов.
 4. Размечает кандидатов будущим окном label и обучает ранкер (градиентный бустинг).
 5. Пересчитывает всё по истории «train + label» и формирует офлайн-рекомендации.
 6. Сравнивает Baseline и модели на test (Precision/Recall/NDCG/Coverage @k).
 7. Сохраняет артефакты в папку artifacts/ — их потом загружает онлайн-сервис.
"""
from __future__ import annotations  # современные аннотации типов

import argparse  # аргументы командной строки
import json  # запись и чтение JSON
import logging  # служебные сообщения с временем
import time  # замер времени работы
from datetime import datetime, timezone  # работа с датами
from pathlib import Path  # пути к файлам

import joblib  # сохранение Python-объектов (модели) в файл
import numpy as np  # массивы
import pandas as pd  # таблицы
import scipy  # нужен только для записи версии в meta.json
import sklearn  # то же самое: версия scikit-learn
from scipy import sparse  # разреженные матрицы

from . import __version__  # версия проекта
from .config import (  # настройки проекта
    ARTIFACTS_DIR, BLEND_OFFLINE_WEIGHT, DATA_DIR, EVENTS_FILE, ITEMS_FILE, LABEL_FRACTION,  # пути, вес смешивания, имена файлов, доля label
    N_OFFLINE_RECS, SEED, TOP_K, TRAIN_FRACTION,  # число офлайн-рекомендаций, «зерно», k, доля train
)
from .data import load_events, load_items, strong_truth, temporal_split  # функции загрузки и разбиения
from .features import HistoryState  # признаки истории
from .metrics import evaluate  # расчёт метрик
from .models import ALSModel, ItemToItem, PopularityBaseline  # три модели
from .ranker import FEATURES, add_labels, build_candidates, rank_candidates, train_ranker  # двухэтапная схема

log = logging.getLogger("train")  # логгер этого модуля


def _recs_from_scores(state: HistoryState, scores: np.ndarray, k: int) -> dict[int, list[int]]:  # из матрицы оценок делает списки рекомендаций
    """Top-k товаров для каждого пользователя из матрицы оценок (купленное исключаем)."""
    masked = np.where(state.P.toarray() > 0, -np.inf, scores)  # купленным товарам ставим -бесконечность, чтобы их не рекомендовать
    k = min(k, masked.shape[1])  # k не больше числа товаров
    top = np.argpartition(-masked, k - 1, axis=1)[:, :k]  # индексы k лучших товаров (пока не по порядку)
    order = np.argsort(-np.take_along_axis(masked, top, axis=1), axis=1, kind="stable")  # порядок внутри этих k по убыванию оценки
    top = np.take_along_axis(top, order, axis=1)  # расставляем k лучших по порядку
    return {int(state.user_ids[r]): [int(state.item_ids[j]) for j in top[r]] for r in range(state.n_users)}  # словарь {id пользователя: список id товаров}


def _eval_systems(systems: dict[str, dict[int, list[int]]], truth_all: dict[int, set[int]],  # считает метрики для всех систем
                  warm_users: set[int], cold_recs: list[int], k: int, n_items: int) -> dict:  # «тёплые» пользователи, список для «холодных», k, размер каталога
    truth_warm = {u: r for u, r in truth_all.items() if u in warm_users}  # правильные ответы только для пользователей с историей
    result: dict[str, dict] = {}  # сюда сложим результаты
    for name, recs in systems.items():  # по каждой системе (Baseline, i2i, ALS, основная)
        full = dict(recs)  # копия её рекомендаций
        for u in truth_all:  # холодным пользователям все системы отдают популярное
            if u not in warm_users:  # если у пользователя нет истории
                full[u] = cold_recs  # даём ему список популярного
        result[name] = {  # записываем метрики этой системы
            "warm_users": evaluate(full, truth_warm, k, n_items),  # для пользователей с историей
            "all_users": evaluate(full, truth_all, k, n_items),  # для всех пользователей
        }
    return result  # возвращаем словарь с метриками


def run_pipeline(  # весь офлайн-пайплайн целиком
    events_path: Path, items_path: Path, out_dir: Path, k: int = TOP_K,  # пути к данным, куда сохранять, длина выдачи
    als_factors: int = 32, als_iterations: int = 12, seed: int = SEED,  # параметры ALS и «зерно»
) -> dict:  # возвращает словарь с метриками
    t_start = time.time()  # запоминаем время старта
    out_dir = Path(out_dir)  # на случай строки превращаем в Path
    out_dir.mkdir(parents=True, exist_ok=True)  # создаём папку для артефактов

    # ---- 1. Данные
    log.info("Шаг 1/7. Загрузка данных")  # сообщение о шаге
    items = load_items(items_path)  # читаем каталог
    events = load_events(events_path, items)  # читаем и чистим события
    log.info("  событий: %d | пользователей: %d | товаров: %d",  # сообщаем размеры данных
             len(events), events["user_id"].nunique(), len(items))  # значения для сообщения

    # ---- 2. Временное разбиение
    log.info("Шаг 2/7. Временное разбиение (Temporal Split) и проверка на утечки")  # сообщение о шаге
    split = temporal_split(events)  # режем события на три окна (внутри уже есть проверка утечек)
    fmt = lambda t: datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")  # noqa: E731  # функция: секунды -> читаемая дата
    log.info("  train: %d событий (< %s) | label: %d (до %s) | test: %d (>= %s)",  # сообщаем размеры окон и границы
             len(split.train), fmt(split.t1), len(split.label), fmt(split.t2), len(split.test), fmt(split.t2))  # значения для сообщения
    log.info("  проверка утечек пройдена: max(train) < t1 <= label < t2 <= test")  # подтверждаем проверку

    # ---- 3-4. Базовые модели на train, ранкер на разметке из label
    log.info("Шаг 3/7. Базовые модели на train (Item-to-Item, ALS)")  # сообщение о шаге
    state1 = HistoryState(split.train, items)  # признаки по истории train
    assert state1.max_timestamp < split.t1, "Утечка: признаки посчитаны по событиям >= t1"  # страховка: в признаках нет событий из будущего
    i2i1 = ItemToItem().fit(state1.R)  # обучаем Item-to-Item на train
    als1 = ALSModel(factors=als_factors, iterations=als_iterations, seed=seed).fit(state1.R)  # обучаем ALS на train

    log.info("Шаг 4/7. Генерация кандидатов, разметка окном label и обучение ранкера (бустинг)")  # сообщение о шаге
    cands1, _, _ = build_candidates(state1, i2i1, als1)  # кандидаты и признаки (матрицы оценок здесь не нужны)
    labeled = add_labels(cands1, split.label)  # размечаем кандидатов по окну label
    log.info("  строк для ранкера: %d | доля положительных: %.3f", len(labeled), labeled["label"].mean())  # сообщаем размер и долю положительных
    ranker = train_ranker(labeled, seed=seed)  # обучаем ранкер

    # ---- 5. Итоговые модели по истории до t2 и офлайн-рекомендации
    log.info("Шаг 5/7. Пересчёт по истории train+label и офлайн-рекомендации (top-%d)", N_OFFLINE_RECS)  # сообщение о шаге
    state2 = HistoryState(split.history_for_final, items)  # признаки по истории train+label
    assert state2.max_timestamp < split.t2, "Утечка: в историю попали события теста"  # страховка: тест в историю не попал
    i2i2 = ItemToItem().fit(state2.R)  # переобучаем Item-to-Item на более длинной истории
    als2 = ALSModel(factors=als_factors, iterations=als_iterations, seed=seed).fit(state2.R)  # переобучаем ALS
    cands2, s_i2i, s_als = build_candidates(state2, i2i2, als2)  # кандидаты и матрицы оценок
    ranked = rank_candidates(ranker, cands2)  # сортируем кандидатов обученным ранкером
    offline = ranked[ranked["rank"] <= N_OFFLINE_RECS].reset_index(drop=True)  # оставляем top-100 каждого пользователя

    # ---- 6. Оценка на test
    log.info("Шаг 6/7. Оценка качества на test (метрики @%d)", k)  # сообщение о шаге
    truth = strong_truth(split.test, state2.item_ids)  # правильные ответы из окна test
    warm_users = set(map(int, state2.user_ids))  # множество пользователей с историей
    baseline = PopularityBaseline().fit(state2.item_ids, state2.pop)  # Baseline по популярности
    pop_tile = np.tile(state2.pop.astype(np.float32), (state2.n_users, 1))  # популярность, повторённая для каждого пользователя
    two_stage = {  # рекомендации основного решения
        int(u): list(map(int, g["item_id"].head(k)))  # первые k товаров пользователя из офлайн-таблицы
        for u, g in offline.groupby("user_id", sort=False)  # по каждому пользователю
    }
    systems = {  # все сравниваемые системы
        "baseline_popular": _recs_from_scores(state2, pop_tile, k),  # Baseline
        "item_to_item": _recs_from_scores(state2, s_i2i, k),  # только Item-to-Item
        "als": _recs_from_scores(state2, s_als, k),  # только ALS
        "two_stage_i2i_als_boosting": two_stage,  # основное решение
    }
    results = _eval_systems(systems, truth, warm_users, baseline.recommend(k), k, len(items))  # считаем метрики всех систем
    n_cold = sum(1 for u in truth if u not in warm_users)  # сколько «холодных» пользователей в test

    # ---- 7. Артефакты
    log.info("Шаг 7/7. Сохранение артефактов в %s", out_dir)  # сообщение о шаге
    items.to_parquet(out_dir / "items.parquet", index=False)  # сохраняем каталог
    popular = pd.DataFrame({"item_id": state2.item_ids, "score": state2.pop})  # таблица популярности товаров
    popular = popular.sort_values("score", ascending=False, kind="stable").reset_index(drop=True)  # сортируем по убыванию популярности
    popular["rank"] = np.arange(1, len(popular) + 1)  # номер места в рейтинге популярности
    popular.to_parquet(out_dir / "popular.parquet", index=False)  # сохраняем популярное
    offline.to_parquet(out_dir / "offline_recs.parquet", index=False)  # сохраняем офлайн-рекомендации
    pu, pi = state2.P.nonzero()  # координаты ненулевых элементов матрицы покупок
    pd.DataFrame({"user_id": state2.user_ids[pu], "item_id": state2.item_ids[pi]}).to_parquet(  # таблица «кто что купил»
        out_dir / "user_purchases.parquet", index=False)  # сохраняем покупки
    sparse.save_npz(out_dir / "item_similarity.npz", i2i2.sim)  # сохраняем матрицу сходства товаров
    joblib.dump({"model": ranker, "features": FEATURES}, out_dir / "ranker.joblib")  # сохраняем ранкер и список его признаков
    joblib.dump({"user_factors": als2.user_factors, "item_factors": als2.item_factors,  # сохраняем векторы ALS
                 "user_ids": state2.user_ids, "item_ids": state2.item_ids}, out_dir / "als_model.joblib")  # и соответствующие id

    metrics = {"k": k, "n_test_users_with_relevant": len(truth), "n_cold_users_in_test": n_cold, "results": results}  # итоговый словарь метрик
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")  # записываем метрики в JSON
    meta = {  # метаданные запуска
        "project_version": __version__,  # версия проекта
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),  # время создания
        "split": {  # сведения о разбиении
            "t1": split.t1, "t2": split.t2, "train_fraction": TRAIN_FRACTION, "label_fraction": LABEL_FRACTION,  # границы и доли
            "train_max_ts": int(split.train["timestamp"].max()),  # последнее событие train
            "label_min_ts": int(split.label["timestamp"].min()),  # первое событие label
            "label_max_ts": int(split.label["timestamp"].max()),  # последнее событие label
            "test_min_ts": int(split.test["timestamp"].min()),  # первое событие test
            "leakage_checks": "passed",  # отметка, что проверки на утечки пройдены
        },
        "counts": {"events": len(events), "train": len(split.train), "label": len(split.label),  # размеры данных
                   "test": len(split.test), "items": len(items), "warm_users": int(state2.n_users),  # размеры окон, каталога, пользователей
                   "offline_rows": len(offline)},  # число строк офлайн-таблицы
        "params": {"als_factors": als_factors, "als_iterations": als_iterations,  # параметры обучения
                   "blend_offline_weight": BLEND_OFFLINE_WEIGHT, "seed": seed},  # вес смешивания и «зерно»
        "libs": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,  # версии библиотек
                 "scikit-learn": sklearn.__version__},  # для воспроизводимости
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")  # записываем метаданные в JSON

    _print_table(metrics)  # печатаем таблицу метрик в консоль
    log.info("Готово за %.1f c. Теперь можно запускать сервис.", time.time() - t_start)  # сообщаем время работы
    return metrics  # возвращаем метрики


def _print_table(metrics: dict) -> None:  # красиво печатает метрики
    k = metrics["k"]  # длина выдачи
    print(f"\nМЕТРИКИ НА TEST (k={k}); пользователей с «верными» товарами: "  # заголовок таблицы
          f"{metrics['n_test_users_with_relevant']} (из них холодных: {metrics['n_cold_users_in_test']})")  # продолжение заголовка
    for scope, title in (("warm_users", "Пользователи с историей"), ("all_users", "Все пользователи")):  # две таблицы: для «тёплых» и для всех
        print(f"\n{title}:")  # название таблицы
        print(f"{'Модель':<30}{'Precision':>10}{'Recall':>9}{'NDCG':>9}{'HitRate':>9}{'Coverage':>10}")  # шапка с выравниванием колонок
        for name, res in metrics["results"].items():  # по каждой модели
            m = res[scope]  # её метрики в нужном срезе
            print(f"{name:<30}{m['precision']:>10.4f}{m['recall']:>9.4f}{m['ndcg']:>9.4f}"  # строка таблицы: название и первые три метрики
                  f"{m['hit_rate']:>9.4f}{m['coverage']:>10.4f}")  # остальные две метрики
    print()  # пустая строка в конце


def main() -> None:  # точка входа при запуске из командной строки
    parser = argparse.ArgumentParser(description="Обучение рекомендательной системы (офлайн-контур)")  # разборщик аргументов
    parser.add_argument("--events", type=Path, default=DATA_DIR / EVENTS_FILE)  # аргумент: файл событий
    parser.add_argument("--items", type=Path, default=DATA_DIR / ITEMS_FILE)  # аргумент: файл каталога
    parser.add_argument("--out-dir", type=Path, default=ARTIFACTS_DIR)  # аргумент: куда сохранять артефакты
    parser.add_argument("--k", type=int, default=TOP_K)  # аргумент: длина выдачи
    parser.add_argument("--als-factors", type=int, default=32)  # аргумент: размер векторов ALS
    parser.add_argument("--als-iterations", type=int, default=12)  # аргумент: число итераций ALS
    args = parser.parse_args()  # читаем аргументы
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")  # настраиваем вывод сообщений: время и текст
    run_pipeline(args.events, args.items, args.out_dir, args.k, args.als_factors, args.als_iterations)  # запускаем весь пайплайн


if __name__ == "__main__":  # выполняется, только если файл запущен напрямую
    main()  # запускаем главную функцию
