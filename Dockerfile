FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/minto
RUN pip install --no-cache-dir uv==0.13.10
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY .streamlit/config.toml ./.streamlit/config.toml
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --extra notebook --extra modeling --extra serving --extra dashboard
ENV PATH="/opt/minto/.venv/bin:$PATH" \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    MPLBACKEND=Agg
CMD ["uvicorn", "minto_fmcg.app.main:app", "--host", "0.0.0.0", "--port", "8010", "--workers", "1"]
