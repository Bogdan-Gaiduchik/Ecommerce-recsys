"""Общие фикстуры: маленький датасет, быстрое обучение и тестовый клиент сервиса."""
from __future__ import annotations  # современные аннотации типов

import shutil  # копирование папок
import sys  # изменение путей поиска модулей
from pathlib import Path  # пути к файлам

import pytest  # фреймворк тестирования
from fastapi.testclient import TestClient  # «виртуальный браузер» для проверки API без запуска сервера

# Чтобы `pytest` работал из корня проекта без установки пакета
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # добавляем корень проекта в пути поиска модулей

from ecommerce_recsys.generate_data import generate_structured, save  # noqa: E402  # генератор данных и функция сохранения
from ecommerce_recsys.service.app import create_app  # noqa: E402  # фабрика приложения
from ecommerce_recsys.train import run_pipeline  # noqa: E402  # офлайн-пайплайн


@pytest.fixture(scope="session")  # фикстура создаётся один раз за весь запуск тестов
def trained(tmp_path_factory):  # подготовка: данные -> обучение -> артефакты
    """Один раз за сессию: маленькие данные -> обучение -> папка с артефактами."""
    root = tmp_path_factory.mktemp("lab9")  # временная папка для тестов
    data_dir, art_dir = root / "data", root / "artifacts"  # подпапки для данных и артефактов
    items, events = generate_structured(  # генерируем маленький датасет
        seed=7, n_users=500, n_items=200, n_clusters=20, n_categories=8, n_events=20_000  # малые размеры для скорости
    )
    save(items, events, data_dir)  # сохраняем данные на диск
    metrics = run_pipeline(data_dir / "events.parquet", data_dir / "items.parquet", art_dir,  # запускаем обучение
                           als_factors=16, als_iterations=6)  # с уменьшенными параметрами ALS
    return {"data_dir": data_dir, "artifacts": art_dir, "metrics": metrics, "items": items, "events": events}  # отдаём всё нужное тестам


@pytest.fixture()  # новая фикстура на каждый тест
def client(trained):  # тестовый клиент сервиса
    """Новый экземпляр сервиса на каждый тест (свежие онлайн-события не «протекают» между тестами)."""
    with TestClient(create_app(trained["artifacts"])) as c:  # создаём приложение и запускаем его «как при старте»
        yield c  # отдаём клиента тесту


@pytest.fixture()  # новая фикстура на каждый тест
def degraded_client(trained, tmp_path):  # клиент для «сломанного» сервиса
    """Сервис, у которого пропали офлайн-рекомендации и матрица сходства."""
    broken = tmp_path / "broken_artifacts"  # папка для «сломанных» артефактов
    shutil.copytree(trained["artifacts"], broken)  # копируем нормальные артефакты
    (broken / "offline_recs.parquet").unlink()  # удаляем офлайн-рекомендации
    (broken / "item_similarity.npz").unlink()  # удаляем матрицу сходства
    with TestClient(create_app(broken)) as c:  # запускаем сервис на «сломанной» папке
        yield c  # отдаём клиента тесту
