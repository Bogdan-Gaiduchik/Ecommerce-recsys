"""FastAPI-сервис рекомендаций.

Запуск:  uvicorn ecommerce_recsys.service.app:app --port 8000
Документация и «песочница» для запросов (Swagger):  http://127.0.0.1:8000/docs
"""
from __future__ import annotations  # современные аннотации типов

import logging  # служебные сообщения
from contextlib import asynccontextmanager  # для описания «старт/остановка» приложения
from pathlib import Path  # пути к файлам

from fastapi import FastAPI, HTTPException, Path as PathParam, Query  # FastAPI и описания параметров запросов

from .. import __version__  # версия проекта
from ..config import ARTIFACTS_DIR, TOP_K, UNKNOWN_USER_ID_EXAMPLE  # настройки
from .recommender import Recommender, UnknownItemError  # онлайн-логика и ошибка «нет товара»
from .schemas import EventAccepted, EventIn, RecommendationResponse, SimilarResponse  # схемы запросов и ответов

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(message)s", datefmt="%H:%M:%S")  # настраиваем формат служебных сообщений


def create_app(artifacts_dir: Path | None = None) -> FastAPI:  # фабрика приложения
    """Фабрика приложения: позволяет в тестах подставить свою папку с артефактами."""
    recommender = Recommender(Path(artifacts_dir) if artifacts_dir else ARTIFACTS_DIR)  # создаём объект с онлайн-логикой

    @asynccontextmanager  # описываем действия при старте и остановке
    async def lifespan(app: FastAPI):  # функция жизненного цикла приложения
        recommender.load()  # артефакты загружаются ОДИН раз при старте, а не на каждый запрос
        app.state.recommender = recommender  # сохраняем объект в состоянии приложения
        yield  # здесь приложение работает

    app = FastAPI(  # создаём приложение
        title="E-commerce Recommender (ЛР №9, вариант 2)",  # название в документации
        description="Онлайн-контур рекомендательной системы: офлайн-кандидаты + свежие события.",  # описание
        version=__version__,  # версия
        lifespan=lifespan,  # подключаем функцию старта
    )

    @app.get("/", tags=["service"])  # адрес GET /
    def root() -> dict:  # обработчик корня
        return {"service": "ecommerce-recsys", "version": __version__, "docs": "/docs", "health": "/health"}  # краткая справка о сервисе

    @app.get("/health", tags=["service"])  # адрес GET /health
    def health() -> dict:  # проверка состояния
        return recommender.health()  # отдаём состояние компонентов

    @app.get("/model/metrics", tags=["service"])  # адрес GET /model/metrics
    def model_metrics() -> dict:  # метрики обучения
        """Метрики, посчитанные офлайн при обучении (Baseline vs основное решение)."""
        if recommender.metrics is None:  # если метрик нет
            raise HTTPException(status_code=404, detail="metrics.json не найден среди артефактов")  # отвечаем 404
        return recommender.metrics  # отдаём метрики

    @app.get("/recommendations/{user_id}", response_model=RecommendationResponse, tags=["recommendations"])  # адрес GET /recommendations/{user_id}
    def recommendations(  # обработчик рекомендаций
        user_id: int = PathParam(ge=1, description="Идентификатор пользователя"),  # id пользователя из адреса, не меньше 1
        k: int = Query(TOP_K, ge=1, le=100, description="Сколько товаров вернуть"),  # k из строки запроса: от 1 до 100
    ) -> dict:  # возвращает словарь, FastAPI проверит его по схеме
        return recommender.recommend(user_id, k)  # считаем рекомендации

    @app.post("/events", response_model=EventAccepted, status_code=201, tags=["online-events"])  # адрес POST /events, успех = код 201
    def add_event(event: EventIn) -> dict:  # обработчик приёма события (тело запроса проверяется по схеме EventIn)
        """Принять свежее событие пользователя (просмотр/корзина/покупка)."""
        try:  # пробуем сохранить событие
            n = recommender.add_event(event.user_id, event.item_id, event.event_type, event.timestamp)  # сохраняем и получаем число событий
        except UnknownItemError as exc:  # если товара нет в каталоге
            raise HTTPException(status_code=404, detail=str(exc)) from exc  # отвечаем 404 с пояснением
        return {"status": "accepted", "user_id": event.user_id, "n_online_events": n}  # подтверждаем приём

    @app.get("/users/{user_id}/events", tags=["online-events"])  # адрес GET /users/{user_id}/events
    def user_events(user_id: int = PathParam(ge=1)) -> dict:  # список свежих событий
        events = recommender.get_events(user_id)  # получаем события
        return {"user_id": user_id, "n_online_events": len(events), "events": [e.__dict__ for e in events]}  # возвращаем их в виде словарей

    @app.delete("/users/{user_id}/events", tags=["online-events"])  # адрес DELETE /users/{user_id}/events
    def clear_events(user_id: int = PathParam(ge=1)) -> dict:  # сброс событий
        """Сбросить свежие события пользователя (удобно для демонстрации и тестов)."""
        return {"user_id": user_id, "removed": recommender.clear_events(user_id)}  # удаляем и сообщаем, сколько удалено

    @app.get("/items/{item_id}/similar", response_model=SimilarResponse, tags=["recommendations"])  # адрес GET /items/{item_id}/similar
    def similar_items(  # обработчик «похожие товары»
        item_id: int = PathParam(ge=1),  # id товара из адреса
        k: int = Query(TOP_K, ge=1, le=100),  # сколько похожих вернуть
    ) -> dict:  # возвращает словарь
        try:  # пробуем найти похожие
            return {"item_id": item_id, "items": recommender.similar(item_id, k)}  # возвращаем список похожих товаров
        except UnknownItemError as exc:  # если товара нет
            raise HTTPException(status_code=404, detail=str(exc)) from exc  # отвечаем 404

    @app.get("/demo/sample-users", tags=["demo"])  # адрес GET /demo/sample-users
    def sample_users() -> dict:  # примеры пользователей
        """Примеры пользователей для демонстрации: с историей и заведомо неизвестный."""
        return {"warm_users": recommender.sample_users(5), "unknown_user_id": UNKNOWN_USER_ID_EXAMPLE}  # пять известных и один неизвестный

    return app  # возвращаем готовое приложение


app = create_app()  # создаём приложение; именно его запускает uvicorn
