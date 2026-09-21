# syntax=docker/dockerfile:1.7
# ---------------------------------------------------------------------------
# FraudLens: API + analyst console in one image.
#
# Multi-stage. The Node stage builds the React bundle and is discarded; the
# runtime image carries only Python, the wheels, and the built static assets --
# no npm, no node_modules, no build toolchain.
#
# Serves on 7860, which is what Hugging Face Spaces expects by default.
# ---------------------------------------------------------------------------

# --- stage 1: build the console -------------------------------------------
FROM node:22-alpine AS web

WORKDIR /web

# package.json and the lockfile first: this layer is cached until dependencies
# actually change, so editing a component does not trigger a reinstall.
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund

COPY web/ ./
RUN npm run build


# --- stage 2: runtime ------------------------------------------------------
# Pinned to 3.14, matching the version the project is developed and tested on.
# Deploying on an interpreter the test suite has never run against would be a
# gratuitous variable -- especially here, where 3.14 forced pandas 3.x and that
# combination was itself the first thing verified. `requires-python = ">=3.12"`
# stays as the supported floor, and CI runs the suite on 3.12 as well so the
# claim is backed rather than asserted.
FROM python:3.14-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# libgomp is required by LightGBM and XGBoost at import time. Without it the
# image builds cleanly and then fails on the first `import lightgbm`.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# Run as a non-root user. Hugging Face Spaces runs containers as uid 1000, so
# matching it avoids permission surprises on any writable path.
RUN useradd --create-home --uid 1000 fraudlens
WORKDIR /app

# Dependencies before source, so a code change does not reinstall the stack.
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir .

# Runtime data: the model, the committed demo bundle, and the rule set.
COPY config/ ./config/
COPY artifacts/ ./artifacts/
COPY data/sample/ ./data/sample/

# The built console, from stage 1.
COPY --from=web /web/dist ./web/dist

RUN chown -R fraudlens:fraudlens /app
USER fraudlens

ENV FRAUDLENS_ENV=production \
    FRAUDLENS_PROFILE=native \
    FRAUDLENS_DEMO_MODE=true \
    FRAUDLENS_REPLAY_SPEED=400 \
    FRAUDLENS_LOG_JSON=true \
    FRAUDLENS_API_PORT=7860

EXPOSE 7860

# Generous start period: loading the model and warming the feature store from
# the bundle takes a few seconds, and a health check that fires before that
# would restart the container in a loop.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl --fail --silent http://localhost:7860/health || exit 1

CMD ["uvicorn", "fraudlens.api.app:app", "--host", "0.0.0.0", "--port", "7860"]
