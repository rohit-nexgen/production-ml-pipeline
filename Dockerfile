# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    PYTHONPATH=/app/api:/app

WORKDIR /app

RUN groupadd --system app && useradd --system --gid app --home-dir /app app

COPY . .
RUN found=0; \
    for f in requirements.txt requirements-*.txt api/requirements.txt api/requirements-*.txt; do \
      if [ -f "$f" ]; then pip install -r "$f"; found=1; fi; \
    done; \
    if [ "$found" = 0 ]; then pip install fastapi "uvicorn[standard]" pydantic pydantic-settings numpy torch jax; fi

RUN chown -R app:app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT','8000') + '/health', timeout=3)" || exit 1

CMD ["python", "-m", "uvicorn", "serving.app:app", "--app-dir", "api", "--host", "0.0.0.0", "--port", "8000"]
