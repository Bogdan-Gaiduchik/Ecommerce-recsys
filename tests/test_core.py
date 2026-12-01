"""Модульные тесты: метрики, временной сплит (отсутствие утечек), загрузка данных, модели."""
from __future__ import annotations  # современные аннотации типов

import math  # логарифм для проверки NDCG

import numpy as np  # массивы
import pandas as pd  # таблицы
import pytest  # фреймворк тестирования
from scipy import sparse  # разреженные матрицы

from ecommerce_recsys.data import TemporalSplit, assert_no_leakage, load_events, temporal_split  # функции работы с данными
from ecommerce_recsys.features import HistoryState  # признаки истории
from ecommerce_recsys.metrics import evaluate, ndcg_at_k, precision_at_k, recall_at_k  # метрики
from ecommerce_recsys.models import ALSModel, ItemToItem, PopularityBaseline  # модели


# ----------------------------------------------------------------------------- метрики
def test_precision_recall_ndcg_known_values():  # проверка метрик на примере с известным ответом
    recs, relevant = [5, 7, 9, 1], {7, 1, 100}  # выдача и множество верных товаров
    assert precision_at_k(recs, relevant, 4) == pytest.approx(2 / 4)  # верных в выдаче 2 из 4
    assert recall_at_k(recs, relevant, 4) == pytest.approx(2 / 3)  # найдено 2 из 3 верных
    dcg = 1 / math.log2(3) + 1 / math.log2(5)  # DCG: попадания на 2-м и 4-м местах
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)  # идеальный DCG: три верных на первых местах
    assert ndcg_at_k(recs, relevant, 4) == pytest.approx(dcg / idcg)  # NDCG = DCG / идеальный DCG


def test_ndcg_rewards_order():  # NDCG должен поощрять правильный порядок
    assert ndcg_at_k([1, 2, 3], {1}, 3) > ndcg_at_k([3, 2, 1], {1}, 3)  # верный товар на 1-м месте лучше, чем на 3-м


def test_evaluate_and_coverage():  # проверка сводной оценки и Coverage
    recs = {1: [1, 2], 2: [1, 3]}  # выдачи двух пользователей
    truth = {1: {1}, 2: {9}}  # верные товары: у первого попали, у второго нет
    res = evaluate(recs, truth, k=2, n_catalog_items=10)  # считаем метрики
    assert res["hit_rate"] == pytest.approx(0.5)  # попал один из двух пользователей
    assert res["coverage"] == pytest.approx(3 / 10)  # показаны товары {1, 2, 3}
    assert res["n_users"] == 2  # оценивались два пользователя


# ----------------------------------------------------------------------------- данные и сплит
def test_temporal_split_has_no_leakage(trained):  # проверка отсутствия утечек в сплите
    split = temporal_split(trained["events"])  # режем события по времени
    assert split.train["timestamp"].max() < split.t1 <= split.label["timestamp"].min()  # train строго раньше label
    assert split.label["timestamp"].max() < split.t2 <= split.test["timestamp"].min()  # label строго раньше test
    assert len(split.train) + len(split.label) + len(split.test) == len(trained["events"])  # ни одно событие не потеряно


def test_leakage_detector_catches_overlap(trained):  # детектор утечек должен срабатывать
    split = temporal_split(trained["events"])  # нормальное разбиение
    leaky = TemporalSplit(train=pd.concat([split.train, split.test.head(5)]), label=split.label,  # «портим» train: подмешиваем 5 событий из test
                          test=split.test, t1=split.t1, t2=split.t2)  # остальное без изменений
    with pytest.raises(AssertionError):  # ожидаем, что проверка выбросит ошибку
        assert_no_leakage(leaky)  # запускаем проверку утечек


def test_features_use_only_given_history(trained):  # признаки используют только переданную историю
    split = temporal_split(trained["events"])  # режем события
    state = HistoryState(split.train, trained["items"])  # признаки по train
    assert state.max_timestamp < split.t1  # в них нет событий из будущего


def test_load_events_converts_milliseconds_and_drops_unknown(tmp_path, trained):  # загрузка: миллисекунды и «мусор»
    items = trained["items"]  # каталог
    df = pd.DataFrame({  # тестовый лог из трёх событий
        "user_id": [1, 1, 2], "item_id": [1, 99999, 2],  # второй товар не существует
        "event_type": ["view", "view", "teleport"],  # третий тип события неизвестен
        "timestamp": [1_700_000_000_000, 1_700_000_001_000, 1_700_000_002_000],  # время в миллисекундах
    })  # закрываем словарь тестового лога
    path = tmp_path / "events.csv"  # временный файл
    df.to_csv(path, index=False)  # сохраняем лог в CSV
    out = load_events(path, items)  # загружаем и чистим
    assert len(out) == 1                       # неизвестный товар и тип события отброшены
    assert out["timestamp"].iloc[0] == 1_700_000_000  # миллисекунды -> секунды


def test_load_events_reports_missing_columns(tmp_path, trained):  # загрузка сообщает об отсутствующих колонках
    path = tmp_path / "bad.csv"  # временный файл
    pd.DataFrame({"user_id": [1]}).to_csv(path, index=False)  # файл только с одной колонкой
    with pytest.raises(ValueError, match="нет колонок"):  # ожидаем понятную ошибку
        load_events(path, trained["items"])  # пробуем загрузить


# ----------------------------------------------------------------------------- модели
def _tiny_matrix():  # вспомогательная функция: крошечная матрица для тестов
    # 6 пользователей × 4 товара. Товары 0 и 1 берут одни и те же люди, 2 и 3 — другие.
    rows = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]  # номера пользователей
    cols = [0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3]  # номера товаров
    return sparse.csr_matrix((np.ones(12), (rows, cols)), shape=(6, 4))  # матрица из единиц на указанных позициях


def test_item_to_item_finds_cooccurring_items():  # Item-to-Item находит товары, которые берут вместе
    i2i = ItemToItem(n_neighbors=3).fit(_tiny_matrix())  # обучаем на крошечной матрице
    dense = i2i.sim.toarray()  # матрица сходства в обычном виде
    assert dense[0, 1] > dense[0, 2]  # товар 0 похож на 1 сильнее, чем на 2
    assert np.allclose(np.diag(dense), 0.0)  # сходство товара с самим собой равно нулю
    assert i2i.similar_items(0, 1)[0][0] == 1  # самый похожий на товар 0 — товар 1


def test_als_scores_cooccurring_item_higher():  # ALS ставит выше товары из «своей» группы
    R = sparse.csr_matrix(np.array([[1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, 0]], dtype=float))  # маленькая матрица двух групп товаров
    als = ALSModel(factors=4, iterations=15, seed=1).fit(R)  # обучаем ALS
    scores = als.score_users()  # оценки всех пар
    assert scores.shape == (4, 4) and np.isfinite(scores).all()  # форма верная, нет NaN и бесконечностей
    assert scores[0, 1] > scores[0, 2]  # пользователь 0 «любит» группу {0,1}
    assert scores[3, 3] > scores[3, 1]  # пользователь 3 ближе к группе {2,3}


def test_popularity_baseline_orders_and_excludes():  # Baseline сортирует и исключает
    base = PopularityBaseline().fit(np.array([10, 20, 30]), np.array([1.0, 5.0, 3.0]))  # три товара с разной популярностью
    assert base.recommend(2) == [20, 30]  # два самых популярных
    assert base.recommend(2, exclude={1}) == [30, 10]  # индекс 1 = товар 20
