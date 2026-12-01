"""Интеграционные тесты: офлайн-пайплайн целиком и онлайн-сервис (3 обязательных сценария)."""
from __future__ import annotations  # современные аннотации типов

import json  # чтение JSON

import pandas as pd  # таблицы
import pytest  # фреймворк тестирования

from ecommerce_recsys.service.app import create_app  # фабрика приложения
from ecommerce_recsys.service.recommender import ArtifactsNotFoundError  # ошибка «нет артефактов»


# ----------------------------------------------------------------------------- офлайн-пайплайн
def test_pipeline_creates_all_artifacts(trained):  # пайплайн создаёт все файлы
    names = {p.name for p in trained["artifacts"].iterdir()}  # имена файлов в папке артефактов
    expected = {"items.parquet", "popular.parquet", "offline_recs.parquet", "user_purchases.parquet",  # ожидаемый набор файлов
                "item_similarity.npz", "ranker.joblib", "als_model.joblib", "metrics.json", "meta.json"}  # продолжение набора
    assert expected <= names  # все ожидаемые файлы присутствуют


def test_main_solution_beats_baseline(trained):  # основное решение лучше Baseline
    res = trained["metrics"]["results"]  # результаты метрик
    base, main = res["baseline_popular"]["warm_users"], res["two_stage_i2i_als_boosting"]["warm_users"]  # метрики Baseline и основного решения
    assert main["ndcg"] > base["ndcg"] * 2  # NDCG хотя бы вдвое выше
    assert main["recall"] > base["recall"]  # Recall выше
    assert main["coverage"] > base["coverage"]  # Coverage выше


def test_meta_records_leakage_checks(trained):  # метаданные фиксируют проверки утечек
    meta = json.loads((trained["artifacts"] / "meta.json").read_text(encoding="utf-8"))  # читаем meta.json
    s = meta["split"]  # раздел про разбиение
    assert s["leakage_checks"] == "passed"  # проверки пройдены
    assert s["train_max_ts"] < s["t1"] <= s["label_min_ts"] < s["label_max_ts"] < s["t2"] <= s["test_min_ts"]  # границы окон упорядочены


def test_offline_recs_exclude_purchased_items(trained):  # купленные товары не рекомендуются
    recs = pd.read_parquet(trained["artifacts"] / "offline_recs.parquet")  # офлайн-рекомендации
    bought = pd.read_parquet(trained["artifacts"] / "user_purchases.parquet")  # покупки
    merged = recs.merge(bought, on=["user_id", "item_id"])  # пары, которые есть и там, и там
    assert merged.empty  # таких пар быть не должно


# ----------------------------------------------------------------------------- сервис: сценарий 1
def _warm_user(client) -> int:  # вспомогательная функция: берёт пользователя с историей
    return client.get("/demo/sample-users").json()["warm_users"][0]  # первый из примеров


def test_scenario1_known_user_gets_personal_recommendations(client):  # сценарий 1: известный пользователь
    user = _warm_user(client)  # пользователь с историей
    r = client.get(f"/recommendations/{user}", params={"k": 10})  # запрашиваем 10 рекомендаций
    assert r.status_code == 200  # ответ успешный
    body = r.json()  # тело ответа
    ids = [i["item_id"] for i in body["items"]]  # id рекомендованных товаров
    assert body["source"] == "offline_personal"  # источник — офлайн-персональный
    assert len(ids) == 10 and len(set(ids)) == 10  # ровно 10 разных товаров
    scores = [i["score"] for i in body["items"]]  # оценки в выдаче
    assert scores == sorted(scores, reverse=True)  # оценки идут по убыванию


# ----------------------------------------------------------------------------- сервис: сценарий 2
def test_scenario2_unknown_user_falls_back_to_popular(client):  # сценарий 2: неизвестный пользователь
    body = client.get("/recommendations/999999999", params={"k": 5}).json()  # запрос для несуществующего пользователя
    assert body["source"] == "popular_fallback"  # получаем популярное
    assert body["fallback_reason"] == "unknown_user_or_empty_history"  # с правильной причиной
    assert len(body["items"]) == 5 and body["n_online_events"] == 0  # 5 товаров и ноль свежих событий


@pytest.mark.parametrize("path", ["/recommendations/0", "/recommendations/-3", "/recommendations/abc",  # один тест на каждый «плохой» адрес
                                  "/recommendations/1?k=0", "/recommendations/1?k=101"])  # продолжение списка адресов
def test_scenario2_invalid_input_is_rejected(client, path):  # некорректный ввод отклоняется
    assert client.get(path).status_code == 422  # ожидаем код 422


def test_event_validation(client):  # проверка валидации событий
    assert client.post("/events", json={"user_id": 1, "item_id": 10**9, "event_type": "view"}).status_code == 404  # неизвестный товар -> 404
    assert client.post("/events", json={"user_id": 1, "item_id": 1, "event_type": "hack"}).status_code == 422  # неверный тип -> 422
    assert client.post("/events", json={"user_id": 0, "item_id": 1, "event_type": "view"}).status_code == 422  # нулевой пользователь -> 422
    assert client.post("/events", json={"item_id": 1, "event_type": "view"}).status_code == 422  # нет user_id -> 422


# ----------------------------------------------------------------------------- сервис: сценарий 3
def test_scenario3_fresh_events_change_recommendations(client):  # сценарий 3: свежие события меняют выдачу
    user = _warm_user(client)  # пользователь с историей
    before = client.get(f"/recommendations/{user}", params={"k": 10}).json()  # выдача до событий
    cats_before = {i["category_id"] for i in before["items"]}  # категории в этой выдаче
    popular = client.get("/recommendations/999999999", params={"k": 50}).json()["items"]  # 50 популярных товаров
    target = next(i for i in popular if i["category_id"] not in cats_before)["item_id"]  # товар из новой для пользователя категории

    for ev in ("view", "addtocart"):  # два события: просмотр и корзина
        assert client.post("/events", json={"user_id": user, "item_id": target, "event_type": ev}).status_code == 201  # событие принято
    after = client.get(f"/recommendations/{user}", params={"k": 10}).json()  # выдача после событий
    similar = {i["item_id"] for i in client.get(f"/items/{target}/similar", params={"k": 20}).json()["items"]}  # 20 товаров, похожих на цель
    ids_after = [i["item_id"] for i in after["items"]]  # id товаров после событий

    assert after["source"] == "online_blend" and after["n_online_events"] == 2  # источник сменился, учтены 2 события
    assert ids_after != [i["item_id"] for i in before["items"]]  # выдача изменилась
    assert similar & set(ids_after)  # в ней есть товары, похожие на цель
    assert target not in ids_after  # а сама цель не рекомендуется


def test_scenario3_cold_user_gets_context_after_first_events(client):  # сценарий 3: холодный пользователь
    new_user = 888_888_888  # несуществующий пользователь
    before = client.get(f"/recommendations/{new_user}").json()  # выдача до событий
    target = before["items"][0]["item_id"]  # берём первый товар из популярного
    client.post("/events", json={"user_id": new_user, "item_id": target, "event_type": "addtocart"})  # событие «добавил в корзину»
    after = client.get(f"/recommendations/{new_user}").json()  # выдача после события
    assert before["source"] == "popular_fallback" and after["source"] == "online_cold_start"  # источник сменился
    assert [i["item_id"] for i in after["items"]] != [i["item_id"] for i in before["items"]]  # выдача изменилась


def test_events_can_be_listed_and_cleared(client):  # события можно посмотреть и сбросить
    user = _warm_user(client)  # пользователь с историей
    client.post("/events", json={"user_id": user, "item_id": 1, "event_type": "view"})  # добавляем событие
    assert client.get(f"/users/{user}/events").json()["n_online_events"] == 1  # событие видно
    assert client.delete(f"/users/{user}/events").json()["removed"] == 1  # удалено одно событие
    assert client.get(f"/recommendations/{user}").json()["source"] == "offline_personal"  # выдача вернулась к офлайн-персональной


def test_old_events_have_less_influence_than_fresh_ones(client):  # старые события влияют слабее свежих
    """Затухание по времени: товары, похожие на СВЕЖЕЕ событие, должны вытеснять похожие на очень старое."""
    user = _warm_user(client)  # пользователь с историей
    popular = client.get("/recommendations/999999999", params={"k": 50}).json()["items"]  # 50 популярных товаров
    item_old = popular[0]  # товар для «старого» события
    item_new = next(i for i in popular if i["category_id"] != item_old["category_id"])  # товар другой категории для «свежего» события

    client.post("/events", json={"user_id": user, "item_id": item_old["item_id"],  # отправляем «старое» событие
                                 "event_type": "addtocart", "timestamp": 1})  # «из 1970 года»
    client.post("/events", json={"user_id": user, "item_id": item_new["item_id"], "event_type": "addtocart"})  # отправляем свежее событие
    ids = {i["item_id"] for i in client.get(f"/recommendations/{user}", params={"k": 10}).json()["items"]}  # текущая выдача

    def similar(item):  # вложенная функция: множество похожих на товар
        return {i["item_id"] for i in client.get(f"/items/{item['item_id']}/similar", params={"k": 20}).json()["items"]}  # id 20 похожих товаров

    assert len(similar(item_new) & ids) > len(similar(item_old) & ids)  # похожих на свежее больше, чем на старое


# ----------------------------------------------------------------------------- устойчивость
def test_degraded_mode_keeps_serving_popular(degraded_client):  # «деградация»: сервис продолжает работать
    health = degraded_client.get("/health").json()  # состояние сервиса
    assert health["status"] == "degraded"  # статус «деградировал»
    assert health["components"]["offline_recs"].startswith("unavailable")  # офлайн-рекомендации недоступны
    body = degraded_client.get("/recommendations/1", params={"k": 5}).json()  # запрос рекомендаций
    assert body["source"] == "popular_fallback" and len(body["items"]) == 5  # отдаётся популярное
    # свежее событие без матрицы сходства не ломает сервис
    degraded_client.post("/events", json={"user_id": 1, "item_id": 1, "event_type": "view"})  # отправляем событие
    again = degraded_client.get("/recommendations/1", params={"k": 5})  # снова просим рекомендации
    assert again.status_code == 200 and again.json()["source"] == "popular_fallback"  # сервис жив и отдаёт популярное


def test_service_refuses_to_start_without_required_artifacts(tmp_path):  # без обязательных файлов сервис не стартует
    from fastapi.testclient import TestClient  # импорт внутри теста (так было в исходном коде)

    with pytest.raises(ArtifactsNotFoundError, match="python -m ecommerce_recsys.train"):  # ожидаем понятную ошибку
        with TestClient(create_app(tmp_path)):  # пытаемся запустить сервис на пустой папке
            pass  # внутри ничего не делаем


def test_health_and_metrics_endpoints(client):  # проверка /health и /model/metrics
    assert client.get("/health").json()["status"] == "ok"  # сервис здоров
    metrics = client.get("/model/metrics").json()  # метрики обучения
    assert "baseline_popular" in metrics["results"]  # среди них есть Baseline
