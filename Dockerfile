# syntax=docker/dockerfile:1.7
FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip wheel --no-cache-dir --wheel-dir /wheels ".[llm,kafka,graph,search,postgres,docs,mcp]"

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 KP_STATE_DIR=/data KP_PACKS_DIR=/app/packs
RUN useradd --create-home --uid 10001 kp && mkdir -p /data && chown kp /data
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir /wheels/* && rm -rf /wheels
WORKDIR /app
COPY packs ./packs
COPY datasets ./datasets
USER kp
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://localhost:8000/healthz').status!=200)"
CMD ["kp", "--no-json-logs", "serve", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
