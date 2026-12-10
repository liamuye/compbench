FROM python:3.12-slim

LABEL org.opencontainers.image.title="CompBench"
LABEL org.opencontainers.image.version="1.0.0"
LABEL org.opencontainers.image.description="Open-source auditing and benchmarking framework for cellular-composition confounding and random-null calibration in bulk transcriptomic signatures."
LABEL org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    PIP_NO_CACHE_DIR=1

WORKDIR /opt/compbench

COPY pyproject.toml LICENSE README.md ./
COPY src ./src

RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/* && \
    pip install --upgrade pip && \
    pip install ".[scrna]" && \
    compbench --version

ENTRYPOINT ["compbench"]
CMD ["demo", "--outdir", "/tmp/compbench_demo_out"]
