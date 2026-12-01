"""ОНЛАЙН-КОНТУР: выдача рекомендаций по готовым артефактам + учёт свежих событий.

Что происходит при запросе рекомендаций для пользователя:

  1. Есть офлайн-рекомендации и нет свежих событий  -> отдаём офлайн-список (source=offline_personal).
  2. Есть офлайн-рекомендации и свежие события       -> СМЕШИВАЕМ (blending): половина оценки — из
     офлайн-списка, половина — из сходства товаров со свежими действиями (source=online_blend).
  3. Офлайн-рекомендаций нет, но есть свежие события -> «холодный старт с контекстом»: свежие
     события + небольшая доля популярности (source=online_cold_start).
  4. Ничего не известно (новый пользователь, пустая история) -> популярное (source=popular_fallback).
  5. Любая внутренняя ошибка при расчёте -> тоже популярное (fallback), сервис не падает.

Если при старте отсутствуют необязательные файлы (офлайн-рекомендации, матрица сходства),
сервис запускается в «деградированном» режиме и продолжает отвечать популярным.
"""
from __future__ import annotations  # современные аннотации типов

import logging  # служебные сообщения
import threading  # блокировка для безопасной работы из нескольких потоков
import time  # текущее время
from collections import deque  # очередь с ограничением длины
from dataclasses import dataclass  # короткие классы-контейнеры
from pathlib import Path  # пути к файлам

import numpy as np  # массивы
import pandas as pd  # таблицы
from scipy import sparse  # разреженные матрицы

from ..config import BLEND_OFFLINE_WEIGHT, EVENT_WEIGHTS, HALF_LIFE_SECONDS, MAX_ONLINE_EVENTS  # настройки онлайн-контура

log = logging.getLogger("recommender")  # логгер этого модуля


class ArtifactsNotFoundError(RuntimeError):  # ошибка «нет обязательных файлов модели»
    """Не найдены обязательные артефакты модели."""


class UnknownItemError(ValueError):  # ошибка «такого товара нет в каталоге»
    """Товар отсутствует в каталоге."""


@dataclass(frozen=True)  # неизменяемый контейнер данных
class OnlineEvent:  # одно свежее событие пользователя
    item_id: int  # с каким товаром произошло
    event_type: str  # тип события (view/addtocart/transaction)
    timestamp: int  # когда произошло (секунды Unix)


class Recommender:  # главный класс онлайн-логики
    def __init__(self, artifacts_dir: Path):  # конструктор: принимает папку с артефактами
        self.dir = Path(artifacts_dir)  # запоминаем папку
        self.components: dict[str, str] = {}  # состояние каждого компонента («ok» или причина недоступности)
        self._events: dict[int, deque[OnlineEvent]] = {}  # свежие события: {user_id: очередь событий}
        self._lock = threading.Lock()  # замок, чтобы потоки не портили общие данные
        self._offline: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # офлайн-рекомендации: {user_id: (индексы товаров, оценки)}
        self._purchases: dict[int, set[int]] = {}  # покупки: {user_id: множество индексов товаров}
        self._sim: sparse.csr_matrix | None = None  # матрица сходства товаров (пока не загружена)
        self.metrics: dict | None = None  # метрики обучения (пока не загружены)
        self.loaded = False  # флаг «артефакты загружены»

    # ------------------------------------------------------------------ загрузка
    def load(self) -> None:  # загрузка всех артефактов при старте сервиса
        items_p, pop_p = self.dir / "items.parquet", self.dir / "popular.parquet"  # пути к обязательным файлам
        if not (items_p.exists() and pop_p.exists()):  # если хотя бы одного нет
            raise ArtifactsNotFoundError(  # останавливаем запуск понятной ошибкой
                f"В папке {self.dir} нет обязательных артефактов (items.parquet, popular.parquet). "  # что не найдено
                "Сначала выполните обучение: python -m ecommerce_recsys.train"  # что делать
            )
        self.items = pd.read_parquet(items_p).sort_values("item_id").reset_index(drop=True)  # читаем каталог, сортируем по id
        self.item_ids = self.items["item_id"].to_numpy()  # массив id товаров
        self.item_index = {int(i): n for n, i in enumerate(self.item_ids)}  # словарь «id товара -> его номер»
        self.category = self.items["category_id"].to_numpy()  # категории товаров
        self.price = self.items["price"].to_numpy()  # цены товаров
        pop = pd.read_parquet(pop_p)  # читаем таблицу популярности
        self.pop_score = np.zeros(len(self.item_ids))  # заготовка: популярность каждого товара
        self.pop_score[pd.Index(self.item_ids).get_indexer(pop["item_id"])] = pop["score"].to_numpy()  # раскладываем популярность по номерам товаров
        self.pop_order = np.argsort(-self.pop_score, kind="stable")  # порядок товаров от самого популярного
        self.pop_norm = self.pop_score / self.pop_score.max() if self.pop_score.max() > 0 else self.pop_score  # популярность, приведённая к диапазону 0..1
        self.components.update(items="ok", popular="ok")  # отмечаем, что эти компоненты загружены

        self._load_optional("offline_recs", self._load_offline)  # пробуем загрузить офлайн-рекомендации
        self._load_optional("item_similarity", self._load_similarity)  # пробуем загрузить матрицу сходства
        self._load_optional("user_purchases", self._load_purchases)  # пробуем загрузить покупки
        self._load_optional("metrics", self._load_metrics)  # пробуем загрузить метрики
        self.loaded = True  # всё, что можно, загружено
        log.info("Артефакты загружены: %s", self.components)  # сообщаем итог загрузки

    def _load_optional(self, name: str, loader) -> None:  # безопасная загрузка необязательного артефакта
        try:  # пытаемся загрузить
            loader()  # вызываем функцию-загрузчик
            self.components[name] = "ok"  # успех
        except Exception as exc:  # noqa: BLE001 — сознательно ловим всё: сервис должен жить
            self.components[name] = f"unavailable: {type(exc).__name__}: {exc}"  # записываем причину недоступности
            log.warning("Необязательный артефакт '%s' недоступен: %s", name, exc)  # предупреждаем в логе

    def _load_offline(self) -> None:  # загрузка офлайн-рекомендаций
        df = pd.read_parquet(self.dir / "offline_recs.parquet").sort_values(["user_id", "rank"])  # читаем и сортируем по пользователю и месту
        idx = pd.Index(self.item_ids).get_indexer(df["item_id"])  # номера товаров в каталоге
        df = df.assign(idx=idx)[idx >= 0]  # добавляем колонку с номерами и убираем неизвестные товары
        self._offline = {  # собираем словарь для быстрого доступа
            int(u): (g["idx"].to_numpy(), g["score"].to_numpy(dtype=float))  # для пользователя: номера товаров и оценки
            for u, g in df.groupby("user_id", sort=False)  # по каждому пользователю
        }

    def _load_similarity(self) -> None:  # загрузка матрицы сходства
        sim = sparse.load_npz(self.dir / "item_similarity.npz").tocsr()  # читаем матрицу из файла
        if sim.shape[0] != len(self.item_ids):  # проверяем, что размер совпадает с каталогом
            raise ValueError("размер матрицы сходства не совпадает с каталогом")  # иначе матрица «чужая»
        self._sim = sim  # запоминаем матрицу

    def _load_purchases(self) -> None:  # загрузка покупок
        df = pd.read_parquet(self.dir / "user_purchases.parquet")  # читаем таблицу покупок
        idx = pd.Index(self.item_ids).get_indexer(df["item_id"])  # номера товаров в каталоге
        for u, i in zip(df["user_id"].to_numpy(), idx):  # по каждой паре (пользователь, номер товара)
            if i >= 0:  # если товар найден в каталоге
                self._purchases.setdefault(int(u), set()).add(int(i))  # добавляем в множество покупок пользователя

    def _load_metrics(self) -> None:  # загрузка метрик обучения
        import json  # импорт внутри функции (так было в исходном коде)
        self.metrics = json.loads((self.dir / "metrics.json").read_text(encoding="utf-8"))  # читаем JSON с метриками

    # ------------------------------------------------------------------ свежие события
    def add_event(self, user_id: int, item_id: int, event_type: str, timestamp: int | None = None) -> int:  # принять свежее событие
        if item_id not in self.item_index:  # товара нет в каталоге
            raise UnknownItemError(f"Товар {item_id} отсутствует в каталоге")  # ошибка (API превратит её в 404)
        if event_type not in EVENT_WEIGHTS:  # неизвестный тип события
            raise ValueError(f"Неизвестный тип события: {event_type}")  # ошибка
        ts = int(time.time()) if timestamp is None else int(timestamp)  # если время не задано, берём текущее
        with self._lock:  # входим под замок (чтобы потоки не мешали друг другу)
            q = self._events.setdefault(user_id, deque(maxlen=MAX_ONLINE_EVENTS))  # очередь событий пользователя (создаём, если нет)
            q.append(OnlineEvent(item_id, event_type, ts))  # добавляем событие (старые вытесняются при переполнении)
            return len(q)  # возвращаем число событий в очереди

    def get_events(self, user_id: int) -> list[OnlineEvent]:  # получить свежие события пользователя
        with self._lock:  # под замком
            return list(self._events.get(user_id, []))  # копия списка событий (или пустой список)

    def clear_events(self, user_id: int) -> int:  # сбросить свежие события пользователя
        with self._lock:  # под замком
            return len(self._events.pop(user_id, []))  # удаляем очередь и возвращаем, сколько событий было

    # ------------------------------------------------------------------ выдача
    def _format(self, idxs: list[int], scores: np.ndarray | list[float]) -> list[dict]:  # оформляет товары для ответа API
        return [  # список словарей
            {"item_id": int(self.item_ids[i]), "score": round(float(s), 6),  # id товара и округлённая оценка
             "category_id": int(self.category[i]), "price": float(self.price[i])}  # категория и цена
            for i, s in zip(idxs, scores)  # по каждой паре (номер товара, оценка)
        ]

    def _popular(self, k: int, exclude: set[int], source: str, reason: str | None, base: list[int] | None = None):  # выдача популярного (фолбэк)
        picked: list[int] = list(base or [])  # уже выбранные товары (если есть) — сохраняем
        seen = set(picked) | exclude  # что нельзя добавлять: выбранное и исключённое
        for idx in self.pop_order:  # идём по товарам от самого популярного
            if len(picked) >= k:  # набрали достаточно
                break  # останавливаемся
            if int(idx) not in seen:  # товар ещё не выбран и не исключён
                picked.append(int(idx))  # добавляем
        picked = picked[:k]  # обрезаем до k
        return {"source": source, "fallback_reason": reason,  # источник и причина
                "items": self._format(picked, [self.pop_norm[i] for i in picked])}  # товары с нормированной популярностью как оценкой

    def recommend(self, user_id: int, k: int, now: float | None = None) -> dict:  # главный метод: рекомендации для пользователя
        now = time.time() if now is None else now  # текущее время (можно подставить своё, для тестов)
        fresh = self.get_events(user_id)  # свежие события пользователя
        offline = self._offline.get(user_id)  # его офлайн-рекомендации (или None)
        exclude = set(self._purchases.get(user_id, set()))  # исключаем купленное
        exclude |= {self.item_index[e.item_id] for e in fresh}  # то, с чем только что взаимодействовали
        n_fresh = len(fresh)  # число свежих событий
        try:  # защищаемся от любых внутренних ошибок
            if offline is None and not fresh:  # ничего не знаем о пользователе
                result = self._popular(k, exclude, "popular_fallback", "unknown_user_or_empty_history")  # отдаём популярное
            else:  # что-то о пользователе известно
                result = self._personalized(offline, fresh, exclude, k, now)  # строим персональную выдачу
        except Exception:  # noqa: BLE001
            log.exception("Ошибка при расчёте рекомендаций для user_id=%s — отдаём популярное", user_id)  # пишем ошибку в лог
            result = self._popular(k, exclude, "popular_fallback", "internal_error")  # но пользователю всё равно отдаём популярное
        result.update(user_id=user_id, k=k, n_online_events=n_fresh)  # дописываем служебные поля в ответ
        return result  # возвращаем ответ

    def _personalized(self, offline, fresh: list[OnlineEvent], exclude: set[int], k: int, now: float) -> dict:  # персональная выдача
        n = len(self.item_ids)  # число товаров
        online = np.zeros(n)  # «онлайн-оценки» всех товаров (пока нули)
        if fresh and self._sim is not None:  # есть свежие события и матрица сходства
            idx = np.array([self.item_index[e.item_id] for e in fresh])  # номера товаров свежих событий
            age = np.maximum(now - np.array([e.timestamp for e in fresh], dtype=float), 0.0)  # возраст событий в секундах (не меньше 0)
            weights = np.array([EVENT_WEIGHTS[e.event_type] for e in fresh]) * 0.5 ** (age / HALF_LIFE_SECONDS)  # вес события = вес типа × затухание со временем
            online = np.asarray(self._sim[idx].T.dot(weights)).ravel()  # сумма сходств со свежими товарами, взвешенная по событиям
        has_online = online.max() > 0  # есть ли хоть какой-то онлайн-сигнал
        online_norm = online / online.max() if has_online else online  # приводим онлайн-оценки к диапазону 0..1

        off_norm = np.zeros(n)  # офлайн-оценки всех товаров (пока нули)
        if offline is not None:  # если у пользователя есть офлайн-рекомендации
            off_idx, off_scores = offline  # номера товаров и их оценки
            off_norm[off_idx] = off_scores / off_scores.max() if off_scores.max() > 0 else off_scores  # кладём нормированные оценки на места товаров

        if offline is not None and not has_online:  # только офлайн, свежего сигнала нет
            final, source, reason = off_norm, "offline_personal", None  # итог = офлайн-оценки
        elif offline is not None:  # есть и офлайн, и онлайн
            w = BLEND_OFFLINE_WEIGHT  # вес офлайн-части
            final, source, reason = w * off_norm + (1 - w) * online_norm, "online_blend", None  # смешиваем две оценки
        elif has_online:  # офлайн нет, но есть онлайн-сигнал
            final, source, reason = 0.8 * online_norm + 0.2 * self.pop_norm, "online_cold_start", None  # онлайн + немного популярности
        else:  # свежие события есть, но для этих товаров нет данных о сходстве
            return self._popular(k, exclude, "popular_fallback", "no_similarity_data_for_fresh_events")  # отдаём популярное

        final = final.copy()  # копия, чтобы не портить исходный массив
        if exclude:  # если есть что исключать
            final[list(exclude)] = -np.inf  # исключённым товарам ставим минус бесконечность
        top = np.argsort(-final, kind="stable")[:k]  # номера k товаров с наибольшей оценкой
        top = [int(i) for i in top if np.isfinite(final[i]) and final[i] > 0]  # оставляем только допустимые товары с положительной оценкой
        if len(top) < k:  # добиваем популярным, чтобы список был полным
            filled = self._popular(k, exclude, source, reason, base=top)  # дополняем популярными товарами
            return filled  # возвращаем дополненный список
        return {"source": source, "fallback_reason": reason, "items": self._format(top, final[top])}  # возвращаем готовую выдачу

    # ------------------------------------------------------------------ похожие товары
    def similar(self, item_id: int, k: int) -> list[dict]:  # k товаров, похожих на данный
        if item_id not in self.item_index:  # товара нет в каталоге
            raise UnknownItemError(f"Товар {item_id} отсутствует в каталоге")  # ошибка
        if self._sim is None:  # матрица сходства недоступна
            return []  # возвращаем пустой список
        row = self._sim.getrow(self.item_index[item_id])  # строка сходства этого товара
        order = np.argsort(-row.data)[:k]  # k наибольших значений сходства
        idxs = [int(row.indices[j]) for j in order]  # номера похожих товаров
        return self._format(idxs, [float(row.data[j]) for j in order])  # оформляем для ответа

    # ------------------------------------------------------------------ служебное
    def health(self) -> dict:  # состояние сервиса
        degraded = any(v != "ok" for v in self.components.values())  # «деградация», если хоть один компонент не «ok»
        return {  # словарь для /health
            "status": "degraded" if degraded else "ok",  # общий статус
            "components": self.components,  # состояние каждого компонента
            "n_items": int(len(self.item_ids)),  # число товаров
            "n_users_with_offline_recs": len(self._offline),  # у скольких пользователей есть офлайн-рекомендации
        }

    def sample_users(self, n: int = 5) -> list[int]:  # примеры пользователей для демонстрации
        return sorted(self._offline)[:n]  # первые n пользователей с офлайн-рекомендациями
