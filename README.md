Вот полный README в одном файле, с `##` для каждого раздела:

```markdown
# MLOps Course Project — Inside Airbnb

Курсовой проект по ML/DLOps: чтение данных из S3, обучение sklearn Pipeline,
Docker-контейнеры (train + API) и Docker Compose.

## Задача

Регрессия: предсказание цены (`price`) объявления на Inside Airbnb (London)
по характеристикам жилья, району и координатам.

## Данные

- Источник: S3-совместимое хранилище Yandex Cloud Object Storage.
- Bucket: `mlops26-course-bucket`
- Key: `prepared/listings.csv`
- Endpoint: `https://storage.yandexcloud.net`
- Region: `ru-central1`
- Объём: 20 151 строка × 13 колонок.
- Целевая переменная: `price`.

Данные читаются напрямую из S3 через `boto3` (см. `HW-1/01_read_data.ipynb`).
Локальная копия `data/train.csv` используется только как fallback при недоступности S3.

## Секреты и переменные окружения

Ключи доступа **не коммитятся**. Есть два способа задать их.

### 1. Для ноутбуков — `secretkeys.py`

Создайте локально файл `secretkeys.py` в корне
по образцу `secretkeys.example.py`:

```python
KEY_ID = "ваш_key_id"
ACCESS_KEY = "ваш_access_key"
```

### 2. Для Docker — `.env`

Создайте локально файл `.env` в корне (он в `.gitignore`)
по образцу `.env.example`:

```
AWS_ACCESS_KEY_ID=ваш_key_id
AWS_SECRET_ACCESS_KEY=ваш_access_key
```

## Окружение

- Python 3.9.13
- Виртуальное окружение: `.venv`
- Среда открытия ноутбука: **VS Code** (расширение Jupyter)
- Docker Desktop (WSL 2 backend)

## Установка зависимостей

Все зависимости зафиксированы в `requirements.txt`.

```bash
# 1. Создать виртуальное окружение
python -m venv .venv

# 2. Активировать
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Windows (cmd):
.venv\Scripts\activate.bat
# Linux/macOS:
source .venv/bin/activate

# 3. Установить зависимости
pip install -r requirements.txt
```

## Структура проекта

```
.
├── .github/
│   └── workflows/
│       └── tests.yml                  # CI: pytest на push/PR в main
├── HW-1/                              # ДЗ1: ноутбуки (пункты 1–3)
│   ├── 01_read_data.ipynb             # чтение CSV из S3 + fallback
│   ├── 02_ml_training.ipynb           # EDA, baseline, LinearRegression, GradientBoosting
│   └── 03_ml_pipeline.ipynb           # Pipeline + ColumnTransformer + model.pkl
├── HW-2/                              # ДЗ2: MLflow, тесты, Streamlit
│   ├── 03_mlflow.ipynb                # MLflow: 3 запуска, сравнение через search_runs()
│   ├── app.py                         # Streamlit: анализ предсказаний (base vs new)
│   ├── requirements.txt               # зависимости ДЗ2 (mlflow, streamlit, pytest, httpx, ...)
│   ├── examples/
│   │   ├── base_preds.csv             # пример CSV с предсказаниями (10 строк)
│   │   └── new_preds.csv              # пример CSV с предсказаниями (10 строк)
│   └── tests/
│       ├── conftest.py                # фикстура small_df, MODEL_DIR, sys.path
│       ├── test_data.py               # read_s3_csv (mock boto3)
│       ├── test_pipeline.py           # Pipeline: predict count + save/load pickle
│       └── test_api.py                # POST /predict, GET /health через TestClient
├── docker/                            # ДЗ1: Docker Batch (пункт 4)
│   ├── Dockerfile
│   ├── requirements.txt
│   └── train.py                       # обучение в контейнере, сохранение model.pkl
├── api/                               # ДЗ1: Docker API (пункт 5)
│   ├── __init__.py                    # пустой: для `from api.app import app` в тестах
│   ├── Dockerfile
│   ├── requirements.txt
│   └── app.py                         # FastAPI: POST /predict, GET /health
├── compose.yaml                       # сервисы train + api, volume model_data
├── requirements.txt                   # зависимости ДЗ1 (корневой)
├── secretkeys.example.py              # шаблон секретов (без реальных ключей)
├── .env.example                       # шаблон .env (без реальных ключей)
├── .gitignore                         # .venv, data, secretkeys.py, mlruns/, ...
├── data/                              # локальная копия CSV (в .gitignore)
└── README.md
```

## Docker: Batch + API

### Запуск

1. Создать `.env` с реальными ключами (см. раздел «Секреты»).
2. Из корня проекта:

```bash
docker compose up --build
```

Что происходит:
1. **`train`** — собирается образ, читает данные из S3, делает IQR-фильтрацию,
   обучает `Pipeline` (`ColumnTransformer` + `GradientBoostingRegressor`),
   сохраняет `model.pkl` в volume `model_data`, завершается с кодом 0.
2. **`api`** — стартует **только после** успешного завершения `train`
   (`depends_on: train: condition: service_completed_successfully`),
   загружает `model.pkl` из volume (без обучения), слушает порт `8000`.

### Проверка API

```bash
# health
curl http://localhost:8000/health

# predict
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"latitude":51.5111,"longitude":-0.19825,"accommodates":2,"bathrooms":1.0,"bedrooms":1.0,"beds":1.0,"minimum_nights":4.0,"neighbourhood_cleansed":"Kensington and Chelsea","property_type":"Entire rental unit","room_type":"Entire home/apt"}'
# {"predicted_price": 223.45}
```

Swagger UI: http://localhost:8000/docs

Все тесты лежат в HW-2/tests/ и запускаются командой:
pytest HW-2/tests -q

### Streamlit

Streamlit-приложение HW-2/app.py для анализа предсказаний.
streamlit run HW-2/app.py

Открыть http://localhost:8501, загрузить оба CSV из HW-2/examples/:
base_preds.csv
new_preds.csv

После встаки двух csv файлов на экране будет показаны:
число объектов в каждой выборке
гистограмму распределения предсказаний
таблицу статистик
bar-чарт средних предсказаний по room_type