# Образ онлайн-сервиса (и, при необходимости, офлайн-обучения).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ARTIFACTS_DIR=/app/artifacts \
    DATA_DIR=/app/data

WORKDIR /app

# Сначала зависимости — так Docker кэширует этот слой, пока requirements.txt не менялся
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY ecommerce_recsys ./ecommerce_recsys
COPY scripts ./scripts

# Порт объявляем явно (в референсе EXPOSE использовал переменную, не заданную при сборке)
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"

CMD ["uvicorn", "ecommerce_recsys.service.app:app", "--host", "0.0.0.0", "--port", "8000"]
