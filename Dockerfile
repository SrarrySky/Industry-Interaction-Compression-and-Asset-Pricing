FROM python:3.12-slim
WORKDIR /research
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
COPY pyproject.toml LICENSE README.md ./
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts
COPY docs ./docs
RUN pip install --no-cache-dir .
ENTRYPOINT ["pricing-interactions"]
CMD ["--help"]
