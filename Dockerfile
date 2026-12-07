FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY wavememory ./wavememory

RUN pip install --no-cache-dir .

ENV HOST=0.0.0.0 \
    PORT=1235 \
    UPSTREAM=http://host.docker.internal:1234/v1 \
    CONTEXT=auto \
    MEMORY_SIZE=medium \
    AUTO_GROW=1 \
    MEMORY_PATH=/data/mem.wmem

VOLUME ["/data"]
EXPOSE 1235

ENTRYPOINT ["wavememory-proxy"]
