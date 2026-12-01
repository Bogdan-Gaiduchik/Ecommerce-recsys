"""Алгоритмы: Baseline (популярное), Item-to-Item (косинус) и ALS (матричная факторизация).

Все модели работают с матрицей R (пользователи × товары) из HistoryState.
"""
from __future__ import annotations  # современные аннотации типов

import numpy as np  # массивы и математика
from scipy import sparse  # разреженные матрицы
from sklearn.preprocessing import normalize  # функция нормировки (приведение длины векторов к 1)

from .config import N_NEIGHBORS, SEED  # число соседей и «зерно» случайности


class PopularityBaseline:  # самая простая модель: всем одно и то же
    """BASELINE: всем рекомендуем самые популярные товары (взвешенное число событий)."""

    def fit(self, item_ids: np.ndarray, popularity: np.ndarray) -> "PopularityBaseline":  # «обучение» = запоминание популярности
        self.item_ids = np.asarray(item_ids)  # массив id товаров
        self.popularity = np.asarray(popularity, dtype=float)  # их популярность
        self.order = np.argsort(-self.popularity, kind="stable")  # порядок индексов от самого популярного к наименее
        return self  # возвращаем себя, чтобы можно было писать цепочкой

    def recommend(self, k: int, exclude: set[int] | None = None) -> list[int]:  # выдаёт k популярных товаров
        """Возвращает k item_id; `exclude` — множество ИНДЕКСОВ товаров, которые пропустить."""
        exclude = exclude or set()  # если исключений нет, берём пустое множество
        out: list[int] = []  # сюда будем складывать результат
        for idx in self.order:  # идём по товарам от самого популярного
            if int(idx) in exclude:  # если товар в списке исключений
                continue  # пропускаем его
            out.append(int(self.item_ids[idx]))  # добавляем id товара в выдачу
            if len(out) == k:  # набрали нужное количество
                break  # останавливаемся
        return out  # возвращаем список


class ItemToItem:  # рекомендации по сходству товаров
    """Item-to-Item: товары похожи, если их смотрят/покупают одни и те же пользователи.

    Сходство = косинус между столбцами матрицы R. Для каждого товара храним только
    N ближайших соседей (разреженная матрица) — это экономит память и убирает шум.
    """

    def __init__(self, n_neighbors: int = N_NEIGHBORS):  # конструктор: сколько соседей хранить
        self.n_neighbors = n_neighbors  # запоминаем число соседей
        self.sim: sparse.csr_matrix | None = None  # матрица сходства (пока не посчитана)

    def fit(self, R: sparse.csr_matrix) -> "ItemToItem":  # считает сходство товаров
        Rn = normalize(R, axis=0)  # длины столбцов -> 1, тогда скалярное произведение = косинус
        S = (Rn.T @ Rn).toarray().astype(np.float32)  # матрица «товар × товар» со всеми косинусами
        np.fill_diagonal(S, 0.0)  # товар не должен быть «похож сам на себя»
        k = min(self.n_neighbors, S.shape[1] - 1)  # реальное число соседей (не больше, чем есть товаров)
        if k > 0:  # оставляем только top-k соседей в каждой строке
            drop = np.argpartition(-S, k - 1, axis=1)[:, k:]  # индексы всех, кроме k самых похожих
            np.put_along_axis(S, drop, 0.0, axis=1)  # обнуляем сходство с «не соседями»
        self.sim = sparse.csr_matrix(S)  # храним в разреженном виде (экономит память)
        return self  # возвращаем себя

    def score_users(self, R: sparse.csr_matrix) -> np.ndarray:  # оценки для всех пользователей
        """Оценки всех товаров для всех пользователей: сумма сходств с тем, что пользователь делал."""
        return np.asarray(R @ self.sim.toarray(), dtype=np.float32)  # умножаем историю пользователей на матрицу сходства

    def similar_items(self, item_idx: int, k: int) -> list[tuple[int, float]]:  # k товаров, похожих на данный
        row = self.sim.getrow(item_idx)  # строка сходства этого товара
        order = np.argsort(-row.data)[:k]  # номера k наибольших значений
        return [(int(row.indices[j]), float(row.data[j])) for j in order]  # пары (индекс товара, сходство)


class ALSModel:  # матричная факторизация
    """ALS для неявного фидбэка (Hu, Koren, Volinsky, 2008) — своя реализация на numpy.

    Идея: R приближаем произведением двух небольших матриц  R ≈ X · Yᵀ, где строка X —
    «вкусы» пользователя, строка Y — «характеристики» товара (по `factors` чисел).
    Наличие события = «предпочтение» 1, а его сила задаёт «уверенность» c = 1 + alpha·r.
    Поочерёдно фиксируем одну матрицу и решаем для другой систему линейных уравнений
    (отсюда Alternating Least Squares).
    """

    def __init__(self, factors: int = 32, reg: float = 0.1, alpha: float = 20.0,  # параметры: размер вектора, регуляризация, множитель уверенности
                 iterations: int = 12, seed: int = SEED):  # число итераций и «зерно» случайности
        self.factors, self.reg, self.alpha = factors, reg, alpha  # сохраняем первые три параметра
        self.iterations, self.seed = iterations, seed  # сохраняем остальные
        self.user_factors: np.ndarray | None = None  # векторы вкусов пользователей (пока нет)
        self.item_factors: np.ndarray | None = None  # векторы характеристик товаров (пока нет)

    def _solve(self, R: sparse.csr_matrix, Y: np.ndarray) -> np.ndarray:  # пересчёт одной стороны при фиксированной другой
        n, f = R.shape[0], Y.shape[1]  # n — число строк, f — число факторов
        X = np.zeros((n, f))  # заготовка результата, заполненная нулями
        YtY = Y.T @ Y  # заранее считаем общую часть YᵀY (она одинакова для всех строк)
        reg_eye = self.reg * np.eye(f)  # добавка регуляризации (защита от переобучения)
        for row in range(n):  # решаем отдельно для каждой строки (пользователя или товара)
            start, end = R.indptr[row], R.indptr[row + 1]  # где в разреженной матрице лежат данные этой строки
            if start == end:  # нет событий — оставляем нулевой вектор
                continue  # переходим к следующей строке
            Yi = Y[R.indices[start:end]]  # векторы тех объектов, с которыми у строки были события
            c = 1.0 + self.alpha * R.data[start:end]  # «уверенность» для каждого события
            A = YtY + (Yi.T * (c - 1.0)) @ Yi + reg_eye  # левая часть системы линейных уравнений
            b = Yi.T @ c  # правая часть системы
            X[row] = np.linalg.solve(A, b)  # решаем систему: получаем вектор этой строки
        return X  # возвращаем все найденные векторы

    def fit(self, R: sparse.csr_matrix) -> "ALSModel":  # обучение модели
        rng = np.random.default_rng(self.seed)  # генератор случайных чисел с заданным «зерном»
        n_users, n_items = R.shape  # число пользователей и товаров
        X = rng.normal(0, 0.1, size=(n_users, self.factors))  # случайные начальные векторы пользователей
        Y = rng.normal(0, 0.1, size=(n_items, self.factors))  # случайные начальные векторы товаров
        Rt = R.T.tocsr()  # транспонированная матрица (нужна для пересчёта товаров)
        for _ in range(self.iterations):  # повторяем несколько раз
            X = self._solve(R, Y)  # пересчитываем пользователей при фиксированных товарах
            Y = self._solve(Rt, X)  # пересчитываем товары при фиксированных пользователях
        self.user_factors, self.item_factors = X, Y  # сохраняем итоговые векторы
        return self  # возвращаем себя

    def score_users(self) -> np.ndarray:  # оценки всех товаров для всех пользователей
        return (self.user_factors @ self.item_factors.T).astype(np.float32)  # скалярные произведения векторов = оценки
