"""Схемы (pydantic) запросов и ответов. FastAPI автоматически валидирует по ним входные данные."""
from __future__ import annotations  # современные аннотации типов

from typing import Literal, Optional  # Literal = «одно из перечисленных значений», Optional = «может быть пустым»

from pydantic import BaseModel, Field  # BaseModel — база для схем, Field — описание/ограничения поля


class RecommendedItem(BaseModel):  # один рекомендованный товар в ответе
    item_id: int  # идентификатор товара
    score: float = Field(description="Оценка релевантности (0..1, чем больше — тем лучше)")  # оценка рекомендации
    category_id: int  # категория товара
    price: float  # цена товара


class RecommendationResponse(BaseModel):  # полный ответ на запрос рекомендаций
    user_id: int  # для кого рекомендации
    k: int  # сколько товаров запрошено
    source: Literal["offline_personal", "online_blend", "online_cold_start", "popular_fallback"] = Field(  # откуда взята выдача
        description="Откуда взята выдача (см. README)"  # пояснение для документации Swagger
    )
    fallback_reason: Optional[str] = Field(default=None, description="Почему сработал фолбэк (если сработал)")  # причина запасного варианта
    n_online_events: int = Field(description="Сколько свежих событий пользователя учтено")  # число учтённых свежих событий
    items: list[RecommendedItem]  # сам список рекомендаций


class EventIn(BaseModel):  # входное событие пользователя (тело POST /events)
    user_id: int = Field(ge=1, description="Идентификатор пользователя (>= 1)")  # ge=1: не меньше 1, иначе ошибка 422
    item_id: int = Field(ge=1, description="Идентификатор товара (>= 1)")  # то же ограничение для товара
    event_type: Literal["view", "addtocart", "transaction"]  # допустимы только три типа события
    timestamp: Optional[int] = Field(  # время события необязательно
        default=None, ge=0, description="Время события (Unix, секунды). Если не указано — текущее"  # по умолчанию «сейчас»
    )


class EventAccepted(BaseModel):  # ответ сервиса после приёма события
    status: str = "accepted"  # статус «принято»
    user_id: int  # чьё событие приняли
    n_online_events: int  # сколько свежих событий теперь у пользователя


class SimilarResponse(BaseModel):  # ответ на запрос «похожие товары»
    item_id: int  # для какого товара искали похожие
    items: list[RecommendedItem]  # список похожих товаров
