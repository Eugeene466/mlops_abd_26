# Базовый образ: Python 3.9
FROM python:3.9-slim

# Рабочая директория внутри контейнера
WORKDIR /app

# Копируем зависимости отдельно — для кэширования слоёв
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копируем скрипт обучения
COPY train.py .

# Создаём папку для модели (будет перекрыта volume при запуске)
RUN mkdir -p /app/models

# Точка входа — запуск скрипта обучения
CMD ["python", "train.py"]