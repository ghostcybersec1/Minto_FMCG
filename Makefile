.PHONY: setup fetch audit test notebook prepare train policy bootstrap daily api mlflow dashboard export research

setup:
	uv sync --frozen --extra dev --extra notebook --extra modeling --extra serving --extra dashboard

fetch:
	.venv/bin/minto-fetch

audit:
	.venv/bin/minto-audit

test:
	.venv/bin/ruff check src tests tools
	.venv/bin/ruff format --check src tests tools
	.venv/bin/pytest -q

notebook:
	.venv/bin/jupyter lab notebooks/

prepare:
	.venv/bin/minto-prepare

train:
	MPLBACKEND=Agg MLFLOW_DISABLE_AGENT_HINT=1 .venv/bin/minto-train

policy:
	MPLBACKEND=Agg .venv/bin/python -m minto_fmcg.pipelines.policy

bootstrap:
	MPLBACKEND=Agg .venv/bin/python -m minto_fmcg.pipelines.bootstrap

AS_OF ?= 2025-09-07
daily:
	.venv/bin/minto-daily --as-of $(AS_OF)

api:
	.venv/bin/uvicorn minto_fmcg.app.main:app --host 127.0.0.1 --port 8010 --workers 1

mlflow:
	MLFLOW_DISABLE_AGENT_HINT=1 .venv/bin/mlflow ui --backend-store-uri sqlite:///$(CURDIR)/mlruns/mlflow.db --host 127.0.0.1 --port 5055

dashboard:
	.venv/bin/streamlit run src/minto_fmcg/app/dashboard.py --server.address 127.0.0.1 --server.port 8510 --server.headless true --browser.gatherUsageStats false

export:
	.venv/bin/python tools/export_notebooks.py forecasting decisions daily imports
	.venv/bin/python tools/extract_pipeline_orchestration.py
	.venv/bin/ruff format src tools
	.venv/bin/ruff check --fix src tools
	.venv/bin/ruff format src tools

research:
	$(MAKE) prepare
	$(MAKE) train
	$(MAKE) policy
	$(MAKE) bootstrap
