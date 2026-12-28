# One image for every service (api, bot, pipeline); compose picks the command.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml ./
COPY src ./src
COPY config ./config
RUN pip install --no-deps .

# data/ (raw, clean, models, predictions) is a mounted volume, never baked into the image
RUN useradd --create-home --uid 1000 mandi && mkdir -p /app/data && chown -R mandi /app
USER mandi

EXPOSE 8000
CMD ["uvicorn", "mandi.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
