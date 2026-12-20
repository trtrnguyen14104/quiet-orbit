FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/data

WORKDIR /app
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

RUN groupadd --gid 10001 syncjob \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin syncjob \
    && install -d -m 0750 -o 10001 -g 10001 /data

COPY main.py ./
COPY src/ ./src/

USER 10001:10001
CMD ["python", "main.py"]
