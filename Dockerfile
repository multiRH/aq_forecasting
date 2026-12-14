# Forecaster image of aq_forecasting for the mrh_services platform
# (ghcr.io/multirh/aq-forecasting-forecaster, built by .github/workflows/forecaster-image.yml).
#
# It is the platform's generic forecaster server (mrh_services, Dockerfile target "forecaster":
# MLflow, pandas, pydantic, uv; runs as user "app") plus what aq_forecasting models need to
# load and predict: the "serve" dependency group of pyproject.toml (PyTorch CPU, scikit-learn,
# numpy) at the versions of uv.lock, i.e. the versions the models were trained with. The image
# holds no model and no aq_forecasting code: each registered model carries its own code
# (code_paths) and is loaded from the MLflow server by the platform at "@champion".
#
#   docker build --build-arg BASE_IMAGE=ghcr.io/multirh/mrh-services-forecaster:<tag> \
#       -t ghcr.io/multirh/aq-forecasting-forecaster:<git sha> .
ARG BASE_IMAGE=ghcr.io/multirh/mrh-services-forecaster:latest

# Pinned requirements, with hashes, exported from uv.lock (the base image has uv).
FROM ${BASE_IMAGE} AS requirements
USER root
WORKDIR /build
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --only-group serve --no-emit-project --format requirements-txt \
        --output-file requirements-serve.txt

FROM ${BASE_IMAGE}
USER root
COPY --from=requirements /build/requirements-serve.txt /tmp/requirements-serve.txt
# The CPU build of PyTorch comes from the PyTorch index (as in pyproject.toml); hashes
# ensure only the locked files are installed from either index.
RUN uv pip install --python /app/.venv/bin/python --no-cache --require-hashes \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        --index-strategy unsafe-best-match \
        -r /tmp/requirements-serve.txt \
    && rm /tmp/requirements-serve.txt
USER app
LABEL org.opencontainers.image.source="https://github.com/multiRH/aq_forecasting" \
      org.opencontainers.image.description="aq_forecasting forecaster for the mrh_services platform" \
      org.opencontainers.image.licenses="MIT"
