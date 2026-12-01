"""Признаки, посчитанные ТОЛЬКО по истории до выбранного момента времени.

Класс HistoryState получает события «до момента T» и строит:
  * матрицу «пользователь × товар» (R) с весами событий (view < addtocart < transaction);
  * матрицу покупок (P) — чтобы не рекомендовать то, что уже куплено;
  * статистики товаров (популярность, доля «сильных» событий) и пользователей.

Так как на вход подаются только события < T, утечки будущего в признаки быть не может.
Один и тот же код используется и при обучении, и при подготовке офлайн-рекомендаций
(это снижает Training-Serving Skew).
"""
from __future__ import annotations  # современные аннотации типов

import numpy as np  # массивы и математика
import pandas as pd  # таблицы
from scipy import sparse  # разреженные матрицы (хранят только ненулевые значения)

from .config import EVENT_WEIGHTS, STRONG_EVENTS  # веса событий и список «сильных» событий


class HistoryState:  # «снимок» истории до момента T со всеми признаками
    def __init__(self, events: pd.DataFrame, items: pd.DataFrame):  # на вход: события и каталог
        self.items = items.sort_values("item_id").reset_index(drop=True)  # каталог, отсортированный по id товара
        self.item_ids = self.items["item_id"].to_numpy()  # массив id товаров (порядок = номера столбцов матрицы)
        self.n_items = len(self.item_ids)  # число товаров
        self.user_ids = np.sort(events["user_id"].unique())  # отсортированные id пользователей с историей
        self.n_users = len(self.user_ids)  # число таких пользователей
        self.max_timestamp = int(events["timestamp"].max()) if len(events) else 0  # самое позднее событие истории (для проверок на утечки)

        u = pd.Index(self.user_ids).get_indexer(events["user_id"])  # номер строки матрицы для каждого события (по пользователю)
        i = pd.Index(self.item_ids).get_indexer(events["item_id"])  # номер столбца матрицы для каждого события (по товару)
        ok = (u >= 0) & (i >= 0)  # отбираем события, где и пользователь, и товар найдены (иначе индекс = -1)
        u, i = u[ok], i[ok]  # оставляем только корректные номера
        ev = events.loc[ok]  # и соответствующие строки событий
        w = ev["event_type"].map(EVENT_WEIGHTS).to_numpy(dtype=float)  # вес каждого события (1/3/5)
        strong = ev["event_type"].isin(STRONG_EVENTS).to_numpy()  # отметка «корзина или покупка»
        bought = (ev["event_type"] == "transaction").to_numpy()  # отметка «покупка»
        shape = (self.n_users, self.n_items)  # форма матриц: пользователи × товары

        # R: сумма весов событий по паре (пользователь, товар); log1p сглаживает «залипания»
        self.R = sparse.coo_matrix((w, (u, i)), shape=shape).tocsr()  # строим матрицу; одинаковые пары автоматически суммируются
        self.R.data = np.log1p(self.R.data)  # сглаживаем: log(1 + вес), чтобы огромные суммы не доминировали
        # P: 1, если пользователь уже покупал товар
        self.P = sparse.coo_matrix((np.ones(bought.sum()), (u[bought], i[bought])), shape=shape).tocsr()  # матрица покупок
        self.P.data[:] = 1.0  # несколько покупок одного товара считаем просто «куплено» (=1)

        # --- статистики товаров
        self.pop = np.bincount(i, weights=w, minlength=self.n_items)  # взвешенная популярность
        n_ev_item = np.bincount(i, minlength=self.n_items)  # сколько всего событий у каждого товара
        n_strong_item = np.bincount(i[strong], minlength=self.n_items)  # сколько «сильных» событий у каждого товара
        global_rate = strong.mean() if len(strong) else 0.0  # общая доля «сильных» событий по всем товарам
        prior = 10.0  # сглаживание: у редких товаров доля тянется к средней
        self.item_strong_rate = (n_strong_item + prior * global_rate) / (n_ev_item + prior)  # сглаженная доля «сильных» событий товара
        self.item_logprice = np.log1p(self.items["price"].to_numpy())  # логарифм цены (сжимает разброс цен)
        cats = self.items["category_id"].to_numpy()  # категория каждого товара
        self.cat_idx = pd.Index(np.unique(cats)).get_indexer(cats)  # номер категории 0..n-1 для каждого товара
        n_cats = int(self.cat_idx.max()) + 1  # число категорий

        # --- статистики пользователей
        self.user_n_events = np.bincount(u, minlength=self.n_users)  # сколько событий у каждого пользователя
        row_sum = np.asarray(self.R.sum(axis=1)).ravel()  # суммарный вес истории каждого пользователя
        safe = np.where(row_sum > 0, row_sum, 1.0)  # заменяем 0 на 1, чтобы не делить на ноль
        cat_onehot = sparse.coo_matrix(  # матрица «товар → его категория» (в каждой строке одна единица)
            (np.ones(self.n_items), (np.arange(self.n_items), self.cat_idx)), shape=(self.n_items, n_cats)  # значения, координаты и форма
        ).tocsr()  # переводим в формат для быстрых вычислений
        self.user_cat_share = (self.R @ cat_onehot).toarray() / safe[:, None]  # доля интереса пользователя к каждой категории
        self.user_mean_logprice = (self.R @ self.item_logprice) / safe  # средний логарифм цены в истории пользователя

    def popular_order(self) -> np.ndarray:  # порядок товаров по популярности
        """Индексы товаров по убыванию популярности."""
        return np.argsort(-self.pop, kind="stable")  # сортируем по убыванию популярности (минус даёт обратный порядок)
