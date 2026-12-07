FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /service
COPY requirements.txt .
ARG SKA_OFFLINE_BUILD=0
RUN --mount=type=bind,source=docker/wheels,target=/wheelhouse \
    if [ "$SKA_OFFLINE_BUILD" = 1 ]; then \
        pip install --no-cache-dir --no-index --find-links /wheelhouse -r requirements.txt; \
    else \
        pip install --no-cache-dir --resume-retries 10 --timeout 90 -r requirements.txt; \
    fi \
    && groupadd --gid 10001 ska && useradd --uid 10001 --gid ska --no-create-home ska \
    && install -d -o ska -g ska -m 0700 /service/var
COPY app ./app
COPY demo_docs ./demo_docs
USER ska
CMD ["python", "-m", "uvicorn", "app.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
