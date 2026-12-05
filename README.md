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

Данные читаются напрямую из S3 через `boto3` (см. `01_read_data.ipynb`).
Ручное скачивание не требуется. Локальная копия `data/train.csv` используется
только как fallback при недоступности S3.

## Секреты и переменные окружения

Ключи доступа **не коммитятся**. Создайте локально файл `secretkeys.py`
(он в `.gitignore`) по образцу `secretkeys.example.py`:

```python
KEY_ID = "ваш_key_id"
ACCESS_KEY = "ваш_access_key"
```

Имена переменных: `KEY_ID`, `ACCESS_KEY`.

## Окружение

- Python 3.9.13
- Виртуальное окружение: `.venv`
- Среда открытия ноутбука: **VS Code** (расширение Jupyter)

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

Опционально — зарегистрировать ядро Jupyter:

```bash
python -m ipykernel install --user --name=mlops26 --display-name "Python (mlops26)"
```

## Структура проекта

```
.
├── 01_read_data.ipynb        # чтение CSV из S3 + fallback на локальный файл
├── requirements.txt          # зафиксированные зависимости
├── secretkeys.example.py     # шаблон секретов (без реальных ключей)
├── .gitignore
├── data/                     # локальная копия CSV (в .gitignore)
└── README.md
```

## Запуск

1. Создать `secretkeys.py` с реальными ключами (см. раздел «Секреты»).
2. (Опционально) положить локальную копию CSV в `data/train.csv` — она
   понадобится для проверки fallback.
3. Открыть `01_read_data.ipynb` в VS Code, выбрать kernel
   `Python (mlops26)` и выполнить ячейки сверху вниз.