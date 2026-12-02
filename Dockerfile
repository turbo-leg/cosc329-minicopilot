FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY web/ ./web/
COPY artifacts/best_word_model.pkl ./artifacts/best_word_model.pkl
COPY artifacts/best_letter_model.pkl ./artifacts/best_letter_model.pkl
COPY artifacts/summary.json ./artifacts/summary.json

ENV PYTHONUNBUFFERED=1
EXPOSE 8000

CMD ["sh", "-c", "uvicorn minicopilot.server:app --app-dir src --host 0.0.0.0 --port ${PORT:-8000}"]
