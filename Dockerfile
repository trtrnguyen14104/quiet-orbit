FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/data \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken

WORKDIR /app
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt \
    && python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')" \
    && chmod -R a+rX "$TIKTOKEN_CACHE_DIR"

RUN groupadd --gid 10001 syncjob \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin syncjob \
    && install -d -m 0750 -o 10001 -g 10001 /data

COPY main.py ./
COPY src/ ./src/

USER 10001:10001
# psycopg-binary bundles OpenSSL with its own default CA paths.
ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
RUN test -r "$SSL_CERT_FILE" && test -s "$SSL_CERT_FILE"
CMD ["python", "main.py"]
