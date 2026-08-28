FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
COPY pyproject.toml .
COPY README.md .

RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY run_app.py .
COPY tests ./tests

RUN pip install -e .

EXPOSE 7860

ENV GRADIO_SERVER_NAME=0.0.0.0
ENV PORT=7860

CMD ["python", "run_app.py"]