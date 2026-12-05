# Override to pin a digest or use a registry mirror: --build-arg PYTHON_IMAGE=...
ARG PYTHON_IMAGE=python:3.12-slim

FROM ${PYTHON_IMAGE} AS build
WORKDIR /build
COPY pyproject.toml README.md constraints.txt ./
COPY src ./src
# constraints.txt pins every dependency to the versions the test suite ran against.
RUN pip install --no-cache-dir --prefix=/install -c constraints.txt ".[postgres]"

FROM ${PYTHON_IMAGE}
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODELGATE_DATABASE_URL=sqlite:////data/modelgate.db \
    MODELGATE_LOG_JSON=true
COPY --from=build /install /usr/local
RUN useradd --create-home --uid 10001 modelgate && mkdir /data && chown modelgate /data
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s \
  CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/healthz' % os.getenv('PORT','8000'))"
# One process per container. Scale with replicas so each keeps its own batcher and model cache.
# PORT is set by most hosting platforms. Forwarded headers are trusted because the container is
# meant to sit behind a TLS-terminating proxy and must not be exposed directly.
CMD ["sh", "-c", "exec uvicorn modelgate.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*' --timeout-graceful-shutdown 20 --no-server-header"]
