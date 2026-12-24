# Inference-only image: no torch, CPU, about 2.9 ms per ECG for the model itself.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY ecgmi ./ecgmi
RUN pip install ".[formats,api]" && useradd --create-home --uid 10001 ecgmi
USER ecgmi

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/health')"
CMD ["uvicorn", "ecgmi.api:app", "--host", "0.0.0.0", "--port", "8000"]
