FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HOME=/app/.cache/huggingface

# CPU build of torch: the default one pulls several gigabytes of GPU libraries.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[ui]"
COPY ui ./ui

RUN useradd --create-home app && mkdir -p data .cache && chown app:app data .cache
USER app

CMD ["uvicorn", "hybrid_rag.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
