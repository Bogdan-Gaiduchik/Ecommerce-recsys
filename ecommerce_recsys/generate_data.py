"""Генерация синтетических данных (вариант 2, E-commerce).

Создаёт два файла с ТОЙ ЖЕ структурой, что и в приложении к заданию:
    data/items.parquet  : item_id, category_id, price
    data/events.parquet : user_id, item_id, event_type, timestamp (секунды)

Два режима:
  --mode structured  (по умолчанию) — у пользователей есть устойчивые вкусы,
                     у товаров — популярность и «кластеры» (похожие товары),
                     часть пользователей появляется позже (холодный старт).
                     Именно на таких данных можно честно сравнивать алгоритмы.
  --mode random      — РОВНО генератор из приложения к заданию
                     (пользователь, товар и тип события выбираются случайно,
                     никакой закономерности в данных нет).

Запуск:  python -m ecommerce_recsys.generate_data
"""
from __future__ import annotations  # современные аннотации типов

import argparse  # разбор аргументов командной строки (--mode, --out-dir ...)
from pathlib import Path  # пути к файлам

import numpy as np  # массивы и случайные числа
import pandas as pd  # таблицы

from .config import DATA_DIR, EVENTS_FILE, ITEMS_FILE, SEED  # пути, имена файлов, «зерно»

START = pd.Timestamp("2024-01-01")  # начало периода данных
END = pd.Timestamp("2024-02-01")  # конец периода данных


def _to_seconds(ts: pd.Timestamp) -> int:  # переводит дату в секунды Unix
    return int(ts.timestamp())  # число секунд от 1 января 1970


def generate_random(seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:  # «случайный» режим
    """Генератор из приложения к заданию (без изменений по смыслу)."""
    np.random.seed(seed)  # фиксируем «зерно», чтобы результат повторялся
    n_items = 500  # число товаров
    items_df = pd.DataFrame(  # таблица товаров
        {  # открываем словарь колонок таблицы товаров
            "item_id": np.arange(1, n_items + 1),  # id товаров 1..500
            "category_id": np.random.randint(1, 25, size=n_items),  # случайная категория 1..24
            "price": np.round(np.random.exponential(scale=1000.0, size=n_items) + 100, 2),  # случайная цена (экспоненциальное распределение)
        }
    )
    n_events, n_users = 10000, 1000  # число событий и пользователей
    timestamps = np.sort(np.random.randint(_to_seconds(START), _to_seconds(END), size=n_events))  # случайные моменты времени, отсортированные
    events_df = pd.DataFrame(  # таблица событий
        {  # открываем словарь колонок таблицы событий
            "user_id": np.random.randint(1, n_users + 1, size=n_events),  # случайный пользователь
            "item_id": np.random.choice(items_df["item_id"], size=n_events),  # случайный товар
            "event_type": np.random.choice(  # случайный тип события
                ["view", "addtocart", "transaction"], size=n_events, p=[0.8, 0.15, 0.05]  # с вероятностями 80% / 15% / 5%
            ),
            "timestamp": timestamps,  # время события
        }
    )
    return items_df, events_df  # возвращаем две таблицы


def generate_structured(  # «структурированный» режим с закономерностями
    seed: int = SEED,  # «зерно» случайности
    n_users: int = 2000,  # число пользователей
    n_items: int = 800,  # число товаров
    n_clusters: int = 60,  # число кластеров похожих товаров
    n_categories: int = 20,  # число категорий
    n_events: int = 100_000,  # число событий
    late_user_share: float = 0.40,  # доля пользователей, которые приходят не сразу
) -> tuple[pd.DataFrame, pd.DataFrame]:  # возвращает (товары, события)
    """Синтетика с закономерностями (чтобы модель было чему учиться)."""
    rng = np.random.default_rng(seed)  # генератор случайных чисел

    # ---- Каталог: товары группируются в кластеры «похожих» товаров, кластеры — в категории
    cluster_category = np.arange(n_clusters) % n_categories + 1  # к какой категории относится каждый кластер
    item_cluster = rng.choice(n_clusters, size=n_items, p=rng.dirichlet(np.full(n_clusters, 5.0)))  # к какому кластеру относится каждый товар (кластеры разного размера)
    item_category = cluster_category[item_cluster]  # категория каждого товара = категория его кластера
    base_price = rng.uniform(300, 3000, size=n_categories)  # базовая цена каждой категории
    price = np.round(base_price[item_category - 1] * rng.lognormal(0.0, 0.35, size=n_items), 2)  # цена товара = базовая цена категории × случайный множитель
    popularity = 1.0 / np.arange(1, n_items + 1) ** 0.8  # закон Ципфа: «хиты» и «длинный хвост»
    rng.shuffle(popularity)  # перемешиваем, чтобы хиты были случайными товарами
    items_df = pd.DataFrame(  # таблица товаров
        {"item_id": np.arange(1, n_items + 1), "category_id": item_category, "price": price}  # id, категория, цена
    )

    # ---- Пользователи: у каждого 3 любимых кластера + немного «шума» по остальным
    activity = rng.lognormal(0.0, 1.0, size=n_users)  # одни активнее других
    affinity = np.full((n_users, n_clusters), 0.10 / n_clusters)  # базовый «шум»: малый интерес ко всем кластерам
    for u in range(n_users):  # для каждого пользователя
        fav = rng.choice(n_clusters, size=3, replace=False)  # выбираем 3 разных любимых кластера
        affinity[u, fav] += np.array([0.45, 0.30, 0.15])  # добавляем сильный интерес к ним
    late = rng.random(n_users) < late_user_share  # отмечаем «поздних» пользователей
    join_frac = np.where(late, rng.uniform(0.0, 1.0, size=n_users), 0.0)  # когда «пришёл» пользователь

    # ---- Время событий и выбор пользователя (с учётом момента появления)
    t0, t1 = _to_seconds(START), _to_seconds(END)  # границы периода в секундах
    timestamps = np.sort(rng.integers(t0, t1, size=n_events))  # случайные моменты событий, по возрастанию
    frac_t = (timestamps - t0) / (t1 - t0)  # какая доля периода прошла к каждому событию
    p_user = activity / activity.sum()  # вероятность выбрать пользователя пропорциональна активности
    users = rng.choice(n_users, size=n_events, p=p_user)  # случайный пользователь для каждого события
    for _ in range(30):  # пересэмплируем тех, кто «ещё не пришёл» на сайт
        bad = frac_t < join_frac[users]  # события, где пользователь ещё «не пришёл»
        if not bad.any():  # если таких нет
            break  # выходим из цикла
        users[bad] = rng.choice(n_users, size=int(bad.sum()), p=p_user)  # выбираем для них других пользователей
    bad = frac_t < join_frac[users]  # проверяем остаток после всех попыток
    if bad.any():  # крайне редкий остаток — отдаём «всегда активным» пользователям
        always = np.flatnonzero(~late)  # номера пользователей, активных с самого начала
        users[bad] = rng.choice(always, size=int(bad.sum()))  # назначаем им оставшиеся события

    # ---- Товары для каждого пользователя: популярность × интерес к кластеру
    item_idx = np.empty(n_events, dtype=np.int64)  # заготовка: какой товар в каждом событии
    order = np.argsort(users, kind="stable")  # порядок событий, сгруппированных по пользователю
    sorted_users = users[order]  # id пользователей в этом порядке
    bounds = np.flatnonzero(np.diff(sorted_users)) + 1  # места, где начинается следующий пользователь
    for positions in np.split(order, bounds):  # для событий каждого пользователя по очереди
        u = users[positions[0]]  # какой это пользователь
        p = popularity * affinity[u, item_cluster]  # вероятность товара = популярность × интерес к его кластеру
        item_idx[positions] = rng.choice(n_items, size=len(positions), p=p / p.sum())  # выбираем товары для всех его событий

    # ---- Тип события: у любимых кластеров чаще корзина/покупка
    fav_mask = affinity[users, item_cluster[item_idx]] > 0.10  # событие по «любимому» кластеру пользователя?
    r = rng.random(n_events)  # случайное число для каждого события
    p_tx = np.where(fav_mask, 0.08, 0.02)  # вероятность покупки: выше для любимых кластеров
    p_strong = np.where(fav_mask, 0.30, 0.08)  # вероятность корзины или покупки
    event_type = np.where(r < p_tx, "transaction", np.where(r < p_strong, "addtocart", "view"))  # по случайному числу выбираем тип события

    events_df = pd.DataFrame(  # таблица событий
        {  # открываем словарь колонок итоговой таблицы событий
            "user_id": users + 1,  # id пользователей начинаются с 1
            "item_id": item_idx + 1,  # id товаров начинаются с 1
            "event_type": event_type,  # тип события
            "timestamp": timestamps,  # время события
        }
    )
    return items_df, events_df  # возвращаем две таблицы


def save(items_df: pd.DataFrame, events_df: pd.DataFrame, out_dir: Path) -> None:  # сохраняет таблицы на диск
    out_dir.mkdir(parents=True, exist_ok=True)  # создаём папку, если её нет
    items_df.to_parquet(out_dir / ITEMS_FILE, index=False)  # сохраняем каталог
    events_df.to_parquet(out_dir / EVENTS_FILE, index=False)  # сохраняем события
    print(f"Сохранено: {out_dir / ITEMS_FILE}  {items_df.shape}")  # сообщаем путь и размер каталога
    print(f"Сохранено: {out_dir / EVENTS_FILE}  {events_df.shape}")  # сообщаем путь и размер событий
    print("Типы событий:", events_df["event_type"].value_counts().to_dict())  # сколько событий каждого типа
    print("Пользователей:", events_df["user_id"].nunique(), "| товаров:", len(items_df))  # число пользователей и товаров


def main() -> None:  # точка входа при запуске из командной строки
    parser = argparse.ArgumentParser(description="Генерация синтетических данных E-commerce")  # создаём разборщик аргументов
    parser.add_argument("--mode", choices=["structured", "random"], default="structured")  # аргумент: режим генерации
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR)  # аргумент: куда сохранять
    parser.add_argument("--seed", type=int, default=SEED)  # аргумент: «зерно» случайности
    args = parser.parse_args()  # читаем аргументы из командной строки
    if args.mode == "random":  # если выбран случайный режим
        items_df, events_df = generate_random(args.seed)  # генерируем «как в задании»
    else:  # иначе
        items_df, events_df = generate_structured(args.seed)  # генерируем с закономерностями
    save(items_df, events_df, args.out_dir)  # сохраняем результат


if __name__ == "__main__":  # выполняется, только если файл запущен напрямую (а не импортирован)
    main()  # запускаем главную функцию
