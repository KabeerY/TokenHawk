FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TOKENHAWK_INPUT_PATH=/input/tasks.json \
    TOKENHAWK_OUTPUT_PATH=/output/results.json

WORKDIR /opt/tokenhawk

COPY app ./app

ENTRYPOINT ["python", "-m", "app.main"]
