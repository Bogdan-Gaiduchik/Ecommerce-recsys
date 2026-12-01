"""Демонстрация работы сервиса: 3 обязательных сценария + проверка некорректных входных данных.

ПЕРЕД запуском сервис должен быть запущен (см. README):
    uvicorn ecommerce_recsys.service.app:app --port 8000
Запуск демонстрации (во втором терминале):
    python scripts/demo_scenarios.py
Можно указать другой адрес:  python scripts/demo_scenarios.py --base-url http://127.0.0.1:9000

Скрипт завершается кодом 0, если все проверки прошли, и кодом 1, если хотя бы одна провалилась.
"""
from __future__ import annotations  # современные аннотации типов

import argparse  # аргументы командной строки
import sys  # нужен для кода завершения программы
import time  # пауза при ожидании сервиса

import requests  # библиотека для HTTP-запросов

RESULTS: list[tuple[str, bool]] = []  # журнал всех проверок: (описание, прошла ли)


def check(description: str, condition: bool) -> None:  # записывает и печатает результат одной проверки
    RESULTS.append((description, bool(condition)))  # добавляем результат в журнал
    print(f"   [{'OK ' if condition else 'FAIL'}] {description}")  # печатаем OK или FAIL и описание


def show(title: str, resp: dict) -> None:  # красиво печатает ответ сервиса
    print(f"   {title}: source={resp['source']}, fallback_reason={resp['fallback_reason']}, "  # заголовок: источник и причина фолбэка
          f"свежих событий={resp['n_online_events']}")  # и число свежих событий
    for pos, it in enumerate(resp["items"], 1):  # по каждому товару выдачи с нумерацией с 1
        print(f"      {pos:>2}. item_id={it['item_id']:<5} category={it['category_id']:<3} "  # место, id товара, категория
              f"price={it['price']:<9} score={it['score']}")  # цена и оценка


def main() -> int:  # главная функция; возвращает код завершения
    parser = argparse.ArgumentParser()  # разборщик аргументов
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")  # аргумент: адрес сервиса
    base = parser.parse_args().base_url.rstrip("/")  # читаем адрес и убираем лишний «/» в конце
    s = requests.Session()  # сессия: переиспользует соединение, работает быстрее

    def get(path, **params):  # вложенная функция: GET-запрос к сервису
        return s.get(base + path, params=params, timeout=10)  # отправляем запрос с таймаутом 10 секунд

    # --- ожидание готовности сервиса
    for attempt in range(30):  # до 30 попыток
        try:  # пробуем достучаться до сервиса
            if get("/health").status_code == 200:  # сервис ответил «здоров»
                break  # выходим из цикла ожидания
        except requests.ConnectionError:  # сервис ещё не запущен
            pass  # ничего не делаем, пробуем снова
        time.sleep(1)  # ждём секунду
    else:  # сработает, если цикл закончился без break (сервис так и не ответил)
        print(f"Сервис по адресу {base} не отвечает. Запустите его (см. README, шаг 7).")  # сообщаем об ошибке
        return 1  # выходим с кодом ошибки
    print("Состояние сервиса:", get("/health").json())  # печатаем состояние сервиса

    users = get("/demo/sample-users").json()  # просим у сервиса примеры пользователей
    rich_user, unknown_user = users["warm_users"][0], users["unknown_user_id"]  # пользователь с историей и неизвестный
    new_user = unknown_user - 1  # ещё один «новый» пользователь для сценария 3
    for u in (rich_user, new_user):  # для обоих
        s.delete(f"{base}/users/{u}/events")  # чистый старт

    # ------------------------------------------------------------------ Сценарий 1
    print(f"\n=== СЦЕНАРИЙ 1. Стандартный запрос: пользователь {rich_user} с богатой историей ===")  # заголовок сценария
    r1 = get(f"/recommendations/{rich_user}", k=10).json()  # просим 10 рекомендаций
    show("Ответ", r1)  # печатаем ответ
    ids1 = [i["item_id"] for i in r1["items"]]  # список id рекомендованных товаров
    check("статус 200 и ровно 10 товаров", len(ids1) == 10)  # проверка: получили 10 товаров
    check("источник = offline_personal (персональные рекомендации)", r1["source"] == "offline_personal")  # проверка источника
    check("в выдаче нет дубликатов", len(set(ids1)) == len(ids1))  # проверка: все товары разные
    pop = get(f"/recommendations/{unknown_user}", k=10).json()  # для сравнения берём популярное
    check("персональная выдача отличается от популярного", ids1 != [i["item_id"] for i in pop["items"]])  # проверка: выдача персональная

    # ------------------------------------------------------------------ Сценарий 2
    print(f"\n=== СЦЕНАРИЙ 2. Краевые случаи: холодный старт и некорректные данные ===")  # заголовок сценария
    r2 = get(f"/recommendations/{unknown_user}", k=10).json()  # запрос для неизвестного пользователя
    show(f"Неизвестный пользователь {unknown_user}", r2)  # печатаем ответ
    check("неизвестный пользователь: статус 200, источник popular_fallback", r2["source"] == "popular_fallback")  # проверка фолбэка
    check("причина фолбэка = unknown_user_or_empty_history", r2["fallback_reason"] == "unknown_user_or_empty_history")  # проверка причины
    check("выдача полная (10 товаров)", len(r2["items"]) == 10)  # проверка длины выдачи
    check("пустая история: свежих событий нет", r2["n_online_events"] == 0)  # проверка: событий нет

    print("   Некорректные входные данные:")  # подзаголовок
    code = lambda resp: resp.status_code  # noqa: E731  # короткая функция: достаёт код ответа
    check("user_id=0 -> 422", code(get("/recommendations/0")) == 422)  # нулевой id запрещён
    check("user_id=-5 -> 422", code(get("/recommendations/-5")) == 422)  # отрицательный id запрещён
    check("user_id='abc' -> 422", code(get("/recommendations/abc")) == 422)  # нечисловой id запрещён
    check("k=0 -> 422", code(get(f"/recommendations/{rich_user}", k=0)) == 422)  # k=0 запрещён
    check("k=1000 -> 422", code(get(f"/recommendations/{rich_user}", k=1000)) == 422)  # слишком большой k запрещён
    bad_item = s.post(base + "/events", json={"user_id": 1, "item_id": 10**9, "event_type": "view"})  # событие с несуществующим товаром
    check("событие с неизвестным товаром -> 404", code(bad_item) == 404)  # ожидаем 404
    bad_type = s.post(base + "/events", json={"user_id": 1, "item_id": 1, "event_type": "hack"})  # событие с неверным типом
    check("событие с неверным типом -> 422", code(bad_type) == 422)  # ожидаем 422

    # ------------------------------------------------------------------ Сценарий 3
    print(f"\n=== СЦЕНАРИЙ 3. Динамический контекст: свежие события меняют выдачу ===")  # заголовок сценария
    before = get(f"/recommendations/{rich_user}", k=10).json()  # выдача ДО событий
    show(f"ДО событий (пользователь {rich_user})", before)  # печатаем её
    cats_before = {i["category_id"] for i in before["items"]}  # категории, которые уже есть в выдаче
    big = get(f"/recommendations/{unknown_user}", k=50).json()["items"]  # 50 популярных товаров для выбора цели
    target = next(i for i in big if i["category_id"] not in cats_before)  # товар из «чужой» категории
    print(f"   Пользователь {rich_user} смотрит и кладёт в корзину товар {target['item_id']} "  # поясняем, что делаем
          f"(категория {target['category_id']}, раньше она ему не рекомендовалась)")  # продолжение пояснения
    for ev in ("view", "addtocart"):  # два события подряд: просмотр и корзина
        r = s.post(base + "/events", json={"user_id": rich_user, "item_id": target["item_id"], "event_type": ev})  # отправляем событие
        check(f"событие {ev} принято (201)", r.status_code == 201)  # проверяем, что оно принято
    after = get(f"/recommendations/{rich_user}", k=10).json()  # выдача ПОСЛЕ событий
    show(f"ПОСЛЕ событий (пользователь {rich_user})", after)  # печатаем её
    similar = {i["item_id"] for i in get(f"/items/{target['item_id']}/similar", k=20).json()["items"]}  # 20 товаров, похожих на выбранный
    ids_before, ids_after = [i["item_id"] for i in before["items"]], [i["item_id"] for i in after["items"]]  # списки id до и после
    check("источник сменился на online_blend", after["source"] == "online_blend")  # проверка нового источника
    check("выдача изменилась", ids_before != ids_after)  # проверка: списки различаются
    check("в выдаче появились товары, похожие на выбранный", len(similar & set(ids_after)) > 0)  # проверка: появились похожие товары
    check("сам просмотренный товар не рекомендуется повторно", target["item_id"] not in ids_after)  # проверка: цель не рекомендуется
    print(f"   Общих товаров до/после: {len(set(ids_before) & set(ids_after))} из 10; "  # сколько товаров осталось прежними
          f"новые, похожие на {target['item_id']}: {sorted(similar & set(ids_after))}")  # и какие появились новые

    print(f"\n   Холодный пользователь {new_user}: до и после первых действий")  # подзаголовок
    c_before = get(f"/recommendations/{new_user}", k=10).json()  # выдача нового пользователя ДО событий
    show("ДО", c_before)  # печатаем её
    for ev in ("view", "addtocart"):  # два события подряд
        s.post(base + "/events", json={"user_id": new_user, "item_id": target["item_id"], "event_type": ev})  # отправляем событие
    c_after = get(f"/recommendations/{new_user}", k=10).json()  # выдача ПОСЛЕ событий
    show("ПОСЛЕ", c_after)  # печатаем её
    check("холодный пользователь: popular_fallback -> online_cold_start",  # проверка смены источника
          c_before["source"] == "popular_fallback" and c_after["source"] == "online_cold_start")  # было популярное, стало «холодный старт с контекстом»
    check("выдача холодного пользователя изменилась после событий",  # проверка изменения списка
          [i["item_id"] for i in c_before["items"]] != [i["item_id"] for i in c_after["items"]])  # списки различаются

    for u in (rich_user, new_user):  # уборка, чтобы демонстрацию можно было повторять
        s.delete(f"{base}/users/{u}/events")  # удаляем свежие события

    # ------------------------------------------------------------------ итог
    failed = [d for d, ok in RESULTS if not ok]  # описания проваленных проверок
    print(f"\nИТОГО: пройдено {len(RESULTS) - len(failed)} из {len(RESULTS)} проверок.")  # печатаем итог
    if failed:  # если есть проваленные
        print("Провалены:", *failed, sep="\n  - ")  # перечисляем их
        return 1  # код ошибки
    print("ВСЕ СЦЕНАРИИ ПРОЙДЕНЫ УСПЕШНО.")  # всё хорошо
    return 0  # код успеха


if __name__ == "__main__":  # выполняется, только если файл запущен напрямую
    sys.exit(main())  # запускаем и передаём код завершения операционной системе
