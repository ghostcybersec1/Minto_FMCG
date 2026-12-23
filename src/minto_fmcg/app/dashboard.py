"""Minto Streamlit workspace. Start with `make dashboard` after `make api`."""

import os
from datetime import date

import pandas as pd
import streamlit as st

from minto_fmcg.app import dashboard_views as views
from minto_fmcg.app.client import OperationsClient, ServiceError
from minto_fmcg.app.data_hub import data_hub

st.set_page_config(page_title="Minto | Operations", page_icon="📊", layout="wide")
API_URL = os.environ.get("MINTO_API_URL", "http://127.0.0.1:8010")
API_KEY = os.environ.get("MINTO_API_KEY", "")
MLFLOW_URL = os.environ.get("MINTO_MLFLOW_URL", "http://127.0.0.1:5055")
PAGES = [
    "Daily overview",
    "Demand & movement",
    "Inventory & reviews",
    "Finance",
    "Production planning",
    "Model & data health",
    "Daily jobs",
    "Data & uploads",
]


@st.cache_data(ttl=30, max_entries=128, show_spinner=False)
def cached_read(base_url, api_key, run_key, path, table, parameters):
    client = OperationsClient(base_url, api_key)
    params = dict(parameters)
    if table:
        return client.table(path, run_key, **params)
    return client.check_snapshot(client.get(path, **params), run_key)


def daily_jobs(client, ready):
    st.title("Daily jobs")
    st.write("Publish forecasts, department tables and monitoring as one verified daily snapshot.")
    model = client.get("/v1/models/current")
    first = date.fromisoformat(model["trained_through"])
    last = date.fromisoformat(ready["as_of"])
    st.info(f"Historical replay workspace. The latest published source date is {last:%d %b %Y}.")
    with st.form("daily_job"):
        as_of = st.date_input(
            "Business date", value=last, min_value=first, max_value=max(first, last)
        )
        retry = st.checkbox("Retry this request if its previous attempt failed or was interrupted")
        st.caption(
            "Repeated identical requests reuse their existing job. Forecasting does not retrain or promote a model."
        )
        submitted = st.form_submit_button("Run daily pipeline", type="primary")
    if submitted:
        job = client.post("/v1/runs/daily", {"as_of": str(as_of), "retry_failed": retry})
        st.session_state["daily_job_id"] = job["id"]
        st.success("Daily request accepted. Check its status below.")
    identifier = st.text_input(
        "Job ID",
        key="daily_job_id",
        help="Paste a previous job ID to inspect it after reconnecting.",
    )
    st.button("Refresh job status")
    if identifier:
        job = client.get("/v1/runs/" + identifier)
        status = job["status"]
        if status == "succeeded":
            st.success("Completed. The published snapshot has been verified.")
        elif status in {"failed", "interrupted"}:
            st.error(job.get("error") or "Job did not complete; inspect the run before retrying.")
        else:
            st.info(f"Job is {status}. Refresh status to check progress.")
        st.write(
            {
                "Status": status,
                "Business date": job["as_of"],
                "Attempts": job["attempts"],
                "Updated at": job["updated_at"],
            }
        )
        if job.get("result"):
            st.write({"Publication": job["result"]["status"], "Run": job["result"]["run_key"]})
    st.caption(
        "This local worker runs jobs submitted here. A recurring company schedule has not been configured."
    )


def main():
    st.markdown(
        """<style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1600px;}
    [data-testid="stMetric"] {background: #fff; border: 1px solid #e3e9ee; border-radius: 12px; padding: 16px;}
    [data-testid="stMetricValue"] {font-size: 1.8rem;}
    [data-testid="stSidebar"] {border-right: 1px solid #e3e9ee;}
    h1 {letter-spacing: -0.035em;}
    @media (max-width: 640px) {.block-container {padding-top: 4.5rem;}}
    </style>""",
        unsafe_allow_html=True,
    )
    with st.sidebar:
        st.markdown("## MINTO")
        st.caption("FMCG OPERATIONS WORKSPACE")
        page = st.radio("Workspace", PAGES, label_visibility="collapsed", key="workspace_page")
        st.divider()
        if st.button("Refresh workspace", width="stretch"):
            cached_read.clear()
        st.caption("Verified daily publications · research workspace")
    client = OperationsClient(API_URL, API_KEY)
    try:
        if page == "Data & uploads":
            data_hub(client)
            return
        ready = client.get("/v1/ready")
        run_key = ready["run_key"]
        with st.sidebar:
            st.write("Data as of", ready["as_of"])
            st.caption(f"Publication {run_key[:10]}")
        st.caption(f"HISTORICAL REPLAY · SYNTHETIC RETAIL · USD  |  DATA AS OF {ready['as_of']}")

        def load(path, table=False, **params):
            return cached_read(
                API_URL, API_KEY, run_key, path, table, tuple(sorted(params.items()))
            )

        if page in PAGES[:3]:
            operations = pd.DataFrame(load("/v1/departments/operations", table=True))
            if operations.empty:
                st.info("This publication contains no product-location records.")
                return
            if page == PAGES[0]:
                views.overview(operations, run_key)
            elif page == PAGES[1]:
                views.demand(operations, run_key, load)
            else:
                views.inventory(operations, run_key, load, client)
        elif page == "Finance":
            views.finance(run_key, load)
        elif page == "Production planning":
            views.production(run_key, load)
        elif page == "Model & data health":
            views.model_health(run_key, load, client, MLFLOW_URL)
        else:
            daily_jobs(client, ready)
    except ServiceError as exc:
        st.error(str(exc))
        st.caption(
            "No unverified fallback data are shown. Refresh after the service or publication is ready."
        )


if __name__ == "__main__":
    main()
