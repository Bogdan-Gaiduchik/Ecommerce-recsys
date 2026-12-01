"""Двухэтапная схема: (1) генерация кандидатов  ->  (2) ранжирование градиентным бустингом.

Этап 1 (быстрый, «грубый»): из сотен товаров берём несколько десятков кандидатов
         тремя способами — Item-to-Item, ALS и популярное.
Этап 2 (точный, «дорогой»): для каждой пары (пользователь, кандидат) считаем признаки
         и обучаем градиентный бустинг предсказывать, добавит ли пользователь товар
         в корзину/купит в БЛИЖАЙШЕМ будущем. Кандидаты сортируются по этой вероятности.
"""
from __future__ import annotations  # современные аннотации типов

import numpy as np  # массивы и математика
import pandas as pd  # таблицы
from sklearn.ensemble import HistGradientBoostingClassifier  # градиентный бустинг из scikit-learn

from .config import N_CANDIDATES_PER_SOURCE, N_POPULAR_CANDIDATES, SEED, STRONG_EVENTS  # настройки
from .features import HistoryState  # класс с признаками истории
from .models import ALSModel, ItemToItem  # модели-генераторы кандидатов

FEATURES = [  # список признаков, по которым ранкер принимает решение
    "i2i_score", "als_score", "i2i_rank", "als_rank",  # оценки и места в выдачах Item-to-Item и ALS
    "in_i2i", "in_als", "in_pop",  # флаги: из какого источника пришёл кандидат
    "item_pop_log", "item_strong_rate", "item_price_log",  # популярность, доля «сильных» событий и цена товара
    "user_cat_share", "user_n_events_log", "price_ratio", "seen_weight",  # интерес к категории, активность, цена относительно привычной, сила прошлых контактов
]


def _top_n_mask(scores: np.ndarray, n: int) -> np.ndarray:  # помечает top-n товаров каждого пользователя
    """Булева матрица: True там, где товар входит в top-n пользователя (-inf пропускаем)."""
    n = min(n, scores.shape[1])  # n не может быть больше числа товаров
    idx = np.argpartition(-scores, n - 1, axis=1)[:, :n]  # индексы n лучших товаров в каждой строке
    mask = np.zeros(scores.shape, dtype=bool)  # матрица из False нужной формы
    np.put_along_axis(mask, idx, True, axis=1)  # ставим True на позициях лучших товаров
    return mask & np.isfinite(scores)  # убираем позиции с -inf (исключённые товары)


def _ranks(scores: np.ndarray) -> np.ndarray:  # считает место каждого товара в выдаче
    """Место товара в выдаче пользователя (0 = лучший)."""
    order = np.argsort(-scores, axis=1, kind="stable")  # порядок товаров от лучшего к худшему
    ranks = np.empty_like(order)  # пустая матрица для мест
    np.put_along_axis(ranks, order, np.arange(scores.shape[1])[None, :].repeat(len(scores), 0), axis=1)  # записываем места 0,1,2... по найденному порядку
    return ranks  # возвращаем матрицу мест


def build_candidates(  # строит кандидатов и их признаки
    state: HistoryState, i2i: ItemToItem, als: ALSModel,  # история и две обученные модели
    n_per_source: int = N_CANDIDATES_PER_SOURCE, n_popular: int = N_POPULAR_CANDIDATES,  # сколько кандидатов брать из каждого источника
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:  # возвращает таблицу и две матрицы оценок
    """Возвращает таблицу (пользователь, кандидат, признаки) + матрицы оценок i2i и ALS."""
    purchased = state.P.toarray() > 0  # булева матрица «пользователь уже купил товар»
    r_dense = state.R.toarray()  # история в виде обычной (плотной) матрицы
    s_i2i = i2i.score_users(state.R)  # оценки Item-to-Item для всех пар
    s_als = als.score_users()  # оценки ALS для всех пар
    pop_scores = np.tile(state.pop.astype(np.float32), (state.n_users, 1))  # популярность, повторённая для каждого пользователя

    def masked(scores: np.ndarray) -> np.ndarray:  # вложенная функция: закрывает купленные товары
        return np.where(purchased, -np.inf, scores)  # у купленных товаров оценка = минус бесконечность

    m_i2i = _top_n_mask(masked(s_i2i), n_per_source)  # кандидаты от Item-to-Item
    m_als = _top_n_mask(masked(s_als), n_per_source)  # кандидаты от ALS
    m_pop = _top_n_mask(masked(pop_scores), n_popular)  # популярные кандидаты
    cand = m_i2i | m_als | m_pop  # объединение всех кандидатов (логическое ИЛИ)
    u_idx, i_idx = np.nonzero(cand)  # номера (пользователь, товар) всех кандидатов

    r_i2i, r_als = _ranks(s_i2i), _ranks(s_als)  # места товаров в выдачах двух моделей
    price_log = state.item_logprice[i_idx]  # логарифм цены каждого кандидата
    df = pd.DataFrame(  # собираем таблицу признаков
        {  # открываем словарь колонок таблицы признаков
            "user_id": state.user_ids[u_idx],  # id пользователя
            "item_id": state.item_ids[i_idx],  # id товара-кандидата
            "i2i_score": s_i2i[u_idx, i_idx],  # оценка Item-to-Item
            "als_score": s_als[u_idx, i_idx],  # оценка ALS
            "i2i_rank": r_i2i[u_idx, i_idx],  # место в выдаче Item-to-Item
            "als_rank": r_als[u_idx, i_idx],  # место в выдаче ALS
            "in_i2i": m_i2i[u_idx, i_idx].astype(int),  # 1, если кандидата дал Item-to-Item
            "in_als": m_als[u_idx, i_idx].astype(int),  # 1, если кандидата дал ALS
            "in_pop": m_pop[u_idx, i_idx].astype(int),  # 1, если кандидат из популярных
            "item_pop_log": np.log1p(state.pop[i_idx]),  # логарифм популярности товара
            "item_strong_rate": state.item_strong_rate[i_idx],  # доля «сильных» событий у товара
            "item_price_log": price_log,  # логарифм цены товара
            "user_cat_share": state.user_cat_share[u_idx, state.cat_idx[i_idx]],  # доля интереса пользователя к категории товара
            "user_n_events_log": np.log1p(state.user_n_events[u_idx]),  # логарифм числа событий пользователя
            "price_ratio": price_log - state.user_mean_logprice[u_idx],  # насколько цена выше/ниже привычной для пользователя
            "seen_weight": r_dense[u_idx, i_idx],  # сила прошлых взаимодействий пользователя с этим товаром
        }
    )
    return df, s_i2i, s_als  # отдаём таблицу и матрицы оценок


def add_labels(cands: pd.DataFrame, future_events: pd.DataFrame) -> pd.DataFrame:  # добавляет правильные ответы
    """label = 1, если пользователь в БУДУЩЕМ окне добавил товар в корзину или купил."""
    strong = future_events[future_events["event_type"].isin(STRONG_EVENTS)][["user_id", "item_id"]]  # пары (пользователь, товар) с «сильными» событиями
    strong = strong.drop_duplicates().assign(label=1)  # убираем дубли и ставим метку 1
    out = cands.merge(strong, on=["user_id", "item_id"], how="left")  # присоединяем метку к кандидатам
    out["label"] = out["label"].fillna(0).astype(int)  # где пары не нашлось — метка 0
    return out  # возвращаем таблицу с колонкой label


def train_ranker(df: pd.DataFrame, seed: int = SEED) -> HistGradientBoostingClassifier:  # обучение ранкера
    model = HistGradientBoostingClassifier(  # создаём градиентный бустинг
        max_iter=150, learning_rate=0.08, max_depth=6, min_samples_leaf=40,  # число деревьев, скорость обучения, глубина, минимум объектов в листе
        l2_regularization=1.0, early_stopping=False, random_state=seed,  # регуляризация, без ранней остановки, фиксированная случайность
    )
    model.fit(df[FEATURES], df["label"])  # обучаем: признаки -> метка
    return model  # возвращаем обученную модель


def rank_candidates(model: HistGradientBoostingClassifier, cands: pd.DataFrame) -> pd.DataFrame:  # сортирует кандидатов моделью
    out = cands[["user_id", "item_id"]].copy()  # берём только id пользователя и товара
    out["score"] = model.predict_proba(cands[FEATURES])[:, 1]  # вероятность положительного класса = оценка
    out = out.sort_values(["user_id", "score"], ascending=[True, False], kind="stable")  # сортируем: по пользователю, внутри — по убыванию оценки
    out["rank"] = out.groupby("user_id").cumcount() + 1  # номер места внутри выдачи пользователя (с 1)
    return out.reset_index(drop=True)  # нумеруем строки заново и возвращаем
