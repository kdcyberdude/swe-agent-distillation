FROM ghcr.io/astral-sh/uv:0.11.16 AS uv
FROM vllm/vllm-openai:v0.19.1
COPY --from=uv /uv /usr/local/bin/uv
COPY wheelhouse /wheelhouse
RUN uv pip install --python "$(command -v python3)" --find-links /wheelhouse /wheelhouse/*.whl && \
    uv pip install --python "$(command -v python3)" --no-deps --reinstall /wheelhouse/*.whl
