"""Загрузка, проверка данных и ВРЕМЕННОЕ разбиение (Temporal Split).

Почему временное, а не случайное (Random Split)?
------------------------------------------------
В реальности рекомендации строятся по прошлому, а проверяются на будущем.
При случайном разбиении в обучение попадают события, произошедшие ПОЗЖЕ тестовых
(«подглядывание в будущее», Data Leakage), и метрики получаются завышенными.
Поэтому мы режем данные по времени на три непересекающихся окна:

    |------- train -------|---- label ----|---- test ----|
    начало               t1              t2            конец

* train — по нему строятся признаки/модели первого этапа;
* label — «будущее» для train: по нему размечаем, какие кандидаты оказались верными
          (обучаем ранкер);
* test  — финальная проверка; ни одна модель и ни один признак его не видят.
"""
from __future__ import annotations  # современные аннотации типов

import logging  # стандартный модуль для вывода служебных сообщений
from dataclasses import dataclass  # декоратор для коротких классов-«контейнеров данных»
from pathlib import Path  # работа с путями к файлам

import numpy as np  # библиотека для быстрых вычислений с массивами
import pandas as pd  # библиотека для работы с таблицами

from .config import EVENT_WEIGHTS, LABEL_FRACTION, TRAIN_FRACTION  # берём настройки из config.py

log = logging.getLogger(__name__)  # «логгер» этого модуля: через него пишем предупреждения

REQUIRED_EVENT_COLUMNS = ["user_id", "item_id", "event_type", "timestamp"]  # обязательные колонки лога событий
REQUIRED_ITEM_COLUMNS = ["item_id", "category_id", "price"]  # обязательные колонки каталога


def _read_table(path: Path) -> pd.DataFrame:  # читает таблицу из CSV или Parquet
    path = Path(path)  # на случай, если пришла строка, превращаем в Path
    if not path.exists():  # если файла нет
        raise FileNotFoundError(  # останавливаем программу понятной ошибкой
            f"Файл {path} не найден. Сначала создайте данные: python -m ecommerce_recsys.generate_data"  # подсказка, что делать
        )
    if path.suffix.lower() == ".csv":  # если расширение .csv
        return pd.read_csv(path)  # читаем как CSV
    return pd.read_parquet(path)  # иначе читаем как Parquet


def _timestamps_to_seconds(series: pd.Series) -> pd.Series:  # приводит время к секундам Unix
    """Приводит время к целым секундам Unix (понимает datetime, секунды и миллисекунды)."""
    if pd.api.types.is_datetime64_any_dtype(series):  # если время записано как дата-время
        naive = series.dt.tz_localize(None) if getattr(series.dt, "tz", None) is not None else series  # убираем часовой пояс, если он есть
        return ((naive - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)).astype("int64")  # считаем секунды от 1970 года
    values = pd.to_numeric(series, errors="raise").astype("int64")  # иначе считаем, что это числа, и делаем их целыми
    if values.median() > 1e11:  # слишком большие числа — это миллисекунды
        values = values // 1000  # переводим миллисекунды в секунды
    return values  # возвращаем время в секундах


def load_items(path: Path) -> pd.DataFrame:  # загрузка каталога товаров
    df = _read_table(path)  # читаем файл
    missing = [c for c in REQUIRED_ITEM_COLUMNS if c not in df.columns]  # ищем отсутствующие обязательные колонки
    if missing:  # если чего-то не хватает
        raise ValueError(f"В каталоге товаров нет колонок: {missing}")  # сообщаем, чего именно
    df = df[REQUIRED_ITEM_COLUMNS].drop_duplicates("item_id").copy()  # оставляем нужные колонки и убираем дубли товаров
    df["item_id"] = df["item_id"].astype("int64")  # id товара — целое число
    df["category_id"] = df["category_id"].astype("int64")  # id категории — целое число
    df["price"] = df["price"].astype("float64")  # цена — дробное число
    return df.sort_values("item_id").reset_index(drop=True)  # сортируем по id и нумеруем строки заново


def load_events(path: Path, items: pd.DataFrame) -> pd.DataFrame:  # загрузка и очистка лога событий
    """Читает лог событий и чистит его (неизвестные товары/типы событий отбрасываются)."""
    df = _read_table(path)  # читаем файл
    missing = [c for c in REQUIRED_EVENT_COLUMNS if c not in df.columns]  # проверяем наличие обязательных колонок
    if missing:  # если колонок не хватает
        raise ValueError(f"В логе событий нет колонок: {missing}")  # сообщаем об ошибке
    df = df[REQUIRED_EVENT_COLUMNS].copy()  # оставляем только нужные колонки
    df["user_id"] = df["user_id"].astype("int64")  # id пользователя — целое
    df["item_id"] = df["item_id"].astype("int64")  # id товара — целое
    df["event_type"] = df["event_type"].astype(str)  # тип события — строка
    df["timestamp"] = _timestamps_to_seconds(df["timestamp"])  # приводим время к секундам

    n0 = len(df)  # запоминаем число строк до очистки
    df = df[df["event_type"].isin(EVENT_WEIGHTS)]  # оставляем только известные типы событий
    df = df[df["item_id"].isin(items["item_id"])]  # оставляем только товары, которые есть в каталоге
    if len(df) < n0:  # если что-то отбросили
        log.warning("Отброшено %d событий (неизвестный тип события или товар вне каталога)", n0 - len(df))  # предупреждаем сколько
    if df.empty:  # если не осталось ни одного события
        raise ValueError("После очистки не осталось ни одного события")  # дальше работать нельзя
    return df.sort_values("timestamp", kind="stable").reset_index(drop=True)  # сортируем по времени и нумеруем строки заново


@dataclass(frozen=True)  # frozen=True: объект нельзя изменить после создания
class TemporalSplit:  # контейнер для трёх временных окон
    train: pd.DataFrame  # окно обучения
    label: pd.DataFrame  # окно разметки
    test: pd.DataFrame  # окно теста
    t1: int  # граница train/label (секунды Unix)
    t2: int  # граница label/test (секунды Unix)

    @property  # метод можно вызывать как атрибут, без скобок
    def history_for_final(self) -> pd.DataFrame:  # «вся история до t2»
        """Всё, что известно к моменту t2 (train + label): по этому «прошлому» строятся
        итоговые рекомендации, которые затем проверяются на test."""
        return pd.concat([self.train, self.label], ignore_index=True)  # склеиваем train и label в одну таблицу


def temporal_split(  # режет события на три окна по времени
    events: pd.DataFrame,  # все события
    train_fraction: float = TRAIN_FRACTION,  # до какой доли времени идёт train
    label_fraction: float = LABEL_FRACTION,  # до какой доли времени идёт label
) -> TemporalSplit:  # возвращает контейнер с окнами
    if not 0 < train_fraction < label_fraction < 1:  # проверяем разумность долей
        raise ValueError("Нужно 0 < train_fraction < label_fraction < 1")  # иначе ошибка
    tmin, tmax = int(events["timestamp"].min()), int(events["timestamp"].max())  # самое раннее и самое позднее время
    span = tmax - tmin  # длина всего периода в секундах
    t1 = tmin + int(train_fraction * span)  # граница между train и label
    t2 = tmin + int(label_fraction * span)  # граница между label и test
    ts = events["timestamp"]  # колонка времени для краткости
    split = TemporalSplit(  # собираем результат
        train=events[ts < t1].reset_index(drop=True),  # train: события строго раньше t1
        label=events[(ts >= t1) & (ts < t2)].reset_index(drop=True),  # label: от t1 до t2
        test=events[ts >= t2].reset_index(drop=True),  # test: начиная с t2
        t1=t1,  # сохраняем границу t1
        t2=t2,  # сохраняем границу t2
    )
    assert_no_leakage(split)  # сразу проверяем, что утечек нет
    return split  # возвращаем окна


def assert_no_leakage(split: TemporalSplit) -> None:  # проверка отсутствия утечек
    """Проверка отсутствия утечек: окна строго упорядочены во времени и не пересекаются."""
    if len(split.train) and split.train["timestamp"].max() >= split.t1:  # в train не должно быть событий позже t1
        raise AssertionError("Утечка: в train есть события с временем >= t1")  # иначе утечка
    if len(split.label):  # если в label что-то есть
        if split.label["timestamp"].min() < split.t1 or split.label["timestamp"].max() >= split.t2:  # label должен лежать в [t1, t2)
            raise AssertionError("Утечка: события label вышли за окно [t1, t2)")  # иначе утечка
    if len(split.test) and split.test["timestamp"].min() < split.t2:  # в test не должно быть событий раньше t2
        raise AssertionError("Утечка: в test есть события раньше t2")  # иначе утечка
    if len(split.train) and len(split.test):  # если есть и train, и test
        assert split.train["timestamp"].max() < split.test["timestamp"].min()  # весь train строго раньше всего test


def strong_truth(events: pd.DataFrame, item_ids: np.ndarray) -> dict[int, set[int]]:  # собирает «верные ответы»
    """{user_id: {товары, которые пользователь добавил в корзину/купил}} — «правильные ответы»."""
    from .config import STRONG_EVENTS  # импорт здесь же, внутри функции (так было в исходном коде)

    strong = events[events["event_type"].isin(STRONG_EVENTS) & events["item_id"].isin(item_ids)]  # берём события «корзина/покупка» по товарам каталога
    return {int(u): set(map(int, g)) for u, g in strong.groupby("user_id")["item_id"]}  # для каждого пользователя собираем множество товаров
