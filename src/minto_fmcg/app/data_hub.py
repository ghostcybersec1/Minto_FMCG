"""Upload, mapping, progress and automatically refreshed source analysis."""

import hashlib

import pandas as pd
import plotly.express as px
import streamlit as st

from minto_fmcg.app.client import ServiceError
from minto_fmcg.app.dashboard_views import chart

KIND_NAMES = {
    "daily_sales": "Daily sales by product/store",
    "sales_transactions": "Sales transaction lines",
    "inventory_snapshots": "Inventory snapshots",
    "general_table": "Other business table",
    "daily_operations": "Qualified supermarket operations",
}
ALIASES = {
    "Date": ["date", "business_date", "day", "sale_date"],
    "Store_ID": ["store_id", "store", "location_id", "shop"],
    "Product_ID": ["product_id", "sku", "item_id", "product"],
    "Sales_Units": ["Actual_Sales_Units", "sales_units", "quantity", "qty"],
    "Record_ID": ["record_id", "line_id", "event_id"],
    "On_Hand_Units": ["Closing_Inventory_Units", "stock_on_hand", "on_hand"],
    "Revenue": ["Sales_Revenue_USD", "revenue", "sales_amount"],
    "Unit_Cost": ["Cost_Price_USD", "unit_cost"],
    "Product_Name": ["product_name", "item_name"],
    "Category": ["category"],
    "Event_Type": ["event_type", "transaction_type"],
}


def render_analysis(client, workspace):
    payload = client.get(f"/v1/data/workspaces/{workspace}/analysis")
    if payload["status"] != "ready":
        st.info(
            "Upload data to create an aligned history and automatic analysis for this workspace."
        )
        return
    summary = payload["summary"]
    st.caption(
        f"{payload['workspace']['name']} · {summary['provenance_mode']} · {summary['currency']} · quantity unit: {summary['unit']}"
    )
    left, middle, right = st.columns(3)
    left.metric("Historical rows", f"{summary['rows']:,}")
    middle.metric(
        "Product/store series",
        f"{summary.get('product_store_series', 0):,}"
        if "product_store_series" in summary
        else "Not applicable",
    )
    right.metric("Latest observed date", summary.get("latest_date", "Not supplied"))
    if "observed_sold_units" in summary:
        a, b, c = st.columns(3)
        a.metric(f"Sold · {summary['unit']}", f"{summary['observed_sold_units']:,.2f}")
        b.metric(f"Returned · {summary['unit']}", f"{summary['observed_returned_units']:,.2f}")
        c.metric(
            f"Observed revenue · {summary['currency']}",
            f"{summary['observed_sales_revenue']:,.2f}"
            if "observed_sales_revenue" in summary
            else "Not supplied",
        )
    if "latest_recorded_on_hand_units" in summary:
        st.metric(
            f"Latest recorded stock · {summary['unit']}",
            f"{summary['latest_recorded_on_hand_units']:,.2f}",
        )
        if summary["inventory_snapshot_dates_differ"]:
            st.warning(
                "Latest stock observations have different dates. This total is not a synchronized stock count."
            )
    if summary.get("missing_calendar_days"):
        st.warning(
            f"{summary['missing_calendar_days']:,} unobserved calendar days across product/store histories. They remain missing, not zero sales."
        )
    if workspace != "supermarket":
        st.info(
            "Analysis updates automatically here. Forecasting for this source requires a model qualified on its own data; the research model is not transferred automatically."
        )
    if "daily_sales" in payload["tables"]:
        response = client.get(f"/v1/data/workspaces/{workspace}/tables/daily_sales", limit=10000)
        if response["version"] != payload["version"]:
            raise ServiceError("The source was updated while reading. Refresh this workspace.")
        daily = pd.DataFrame(response["records"])
        units = "Actual_Sales_Units" if "Actual_Sales_Units" in daily else "Sales_Units"
        if not daily.empty:
            daily["Date"] = pd.to_datetime(daily.Date)
            chart(
                px.line(
                    daily,
                    x="Date",
                    y=units,
                    title="Observed sales by day",
                    labels={units: summary["unit"]},
                ),
                "import_daily_sales",
            )
            st.caption(
                "Only observed days are plotted. Missing stock availability can also constrain recorded sales."
            )
    selected = st.selectbox(
        "Analysis table",
        payload["tables"],
        format_func=lambda value: value.replace("_", " ").capitalize(),
        key="source_analysis_table_" + workspace,
    )
    response = client.get(f"/v1/data/workspaces/{workspace}/tables/{selected}", limit=10000)
    if response["version"] != payload["version"]:
        raise ServiceError("The source was updated while reading. Refresh this workspace.")
    table = pd.DataFrame(response["records"])
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption(
        f"Showing {len(table):,} of {response['total']:,} rows · version {payload['version'][:12]}"
    )
    st.download_button(
        "Download displayed analysis",
        table.to_csv(index=False).encode(),
        file_name=f"{workspace}_{selected}.csv",
        mime="text/csv",
    )
    with st.expander("History lineage, corrections and data-quality findings"):
        st.json(payload["lineage"])
        st.json(summary)


def display_import(job):
    status = job["status"]
    if status in {"queued", "running"}:
        st.info(f"Import {status}. Validation, history alignment and analysis run automatically.")
    elif status == "completed":
        result = job["result"]
        changes = result["changes"]
        st.success(
            f"History updated: {changes['new_rows']:,} new · {changes['corrected_rows']:,} corrected · {changes['unchanged_rows']:,} already present."
        )
        st.caption(
            f"Exact repeated rows within this upload: {changes['exact_duplicate_rows_in_upload']:,}"
        )
        automatic = result["automation"]
        if automatic["status"] in {"published", "verified_existing"}:
            st.success(
                f"Daily forecasts and department reports updated through {automatic.get('as_of', 'the complete source date')}."
            )
        else:
            st.info(automatic.get("message", automatic["status"]))
        if result.get("tracking_warning"):
            st.warning(result["tracking_warning"])
    else:
        error = job.get("error") or {"message": "Import interrupted; it can be retried."}
        st.error(error["message"])
        if error.get("details"):
            st.dataframe(pd.DataFrame(error["details"]), hide_index=True, width="stretch")
    st.caption(f"Import ID: {job['id']} · attempts: {job['attempts']}")


def data_hub(client):
    st.title("Data & uploads")
    st.write(
        "Add files, align them with their source history and refresh the analysis automatically."
    )
    profiles = client.get("/v1/data/workspaces")["workspaces"]
    contracts = client.get("/v1/data/contracts")
    with st.expander("Create a separate company or source workspace"):
        with st.form("new_data_workspace"):
            identifier = st.text_input(
                "Workspace ID",
                placeholder="company_sales",
                help="Lowercase letters, digits, underscores or hyphens; start with a letter.",
            )
            name = st.text_input("Display name", placeholder="Company · retail sales")
            kind = st.selectbox(
                "Table type", list(KIND_NAMES)[:-1], format_func=lambda value: KIND_NAMES[value]
            )
            a, b = st.columns(2)
            currency = a.text_input(
                "Currency",
                value="KES",
                help="Use MULTI only for a general business table; amounts will not be combined across currencies.",
            )
            unit = b.text_input("Quantity unit", value="units")
            source = st.text_input("Source system", placeholder="POS export or ERP table name")
            mode = st.selectbox("Data origin", ["company", "synthetic", "public_benchmark"])
            timezone = st.text_input("Business timezone", value="Africa/Nairobi")
            keys = st.text_input(
                "Business-key columns for other tables",
                help="Comma-separated stable IDs. Required only for Other business table.",
            )
            create = st.form_submit_button("Create workspace")
        if create:
            profile = {
                "id": identifier.strip(),
                "name": name.strip(),
                "kind": kind,
                "currency": currency.strip().upper(),
                "unit": unit.strip(),
                "provenance_mode": mode,
                "source_system": source.strip(),
                "timezone": timezone.strip(),
                "keys": [value.strip() for value in keys.split(",") if value.strip()],
            }
            client.post("/v1/data/workspaces", profile)
            st.session_state["data_workspace"] = identifier.strip()
            st.rerun()
    lookup = {profile["id"]: profile for profile in profiles}
    workspace = st.selectbox(
        "Data workspace",
        list(lookup),
        format_func=lambda value: lookup[value]["name"],
        key="data_workspace",
    )
    profile = lookup[workspace]
    defaults = profile.get("import_defaults", {})
    st.caption(
        f"{KIND_NAMES[profile['kind']]} · {profile['currency']} · {profile['unit']} · {profile['provenance_mode']}"
    )
    if workspace == "supermarket":
        st.info(
            "This workspace extends the synthetic supermarket benchmark. Use a separate company workspace for real business exports."
        )
    upload_tab, analysis_tab, history_tab = st.tabs(
        ["Add data", "Updated analysis", "Import history"]
    )
    with upload_tab:
        file = st.file_uploader(
            "CSV, Excel or Parquet",
            type=["csv", "xlsx", "parquet"],
            max_upload_size=64,
            key="source_file_" + workspace,
        )
        sheet = st.text_input(
            "Excel worksheet name or zero-based number",
            value=str(defaults.get("sheet", 0)),
            key="sheet_" + workspace,
        )
        inspected_key = "inspected_" + workspace
        if file is not None:
            content = file.getvalue()
            fingerprint = (
                hashlib.sha256(content).hexdigest() + "." + file.name.rsplit(".", 1)[-1].lower()
            )
            if st.button("Inspect file", type="primary"):
                with st.spinner("Reading the file and checking its structure…"):
                    st.session_state[inspected_key] = client.upload(file.name, content, sheet)
            inspected = st.session_state.get(inspected_key)
            if (
                inspected
                and inspected["upload_id"] == fingerprint
                and str(inspected["sheet"]) == sheet
            ):
                st.caption(
                    f"{inspected['rows']:,} incoming rows. Original bytes are retained for provenance."
                )
                st.dataframe(pd.DataFrame(inspected["preview"]), hide_index=True, width="stretch")
                required = contracts["required"][profile["kind"]] or profile["keys"]
                optional = (
                    []
                    if profile["kind"] == "general_table"
                    else (
                        ["currency", "provenance_mode"]
                        if profile["kind"] == "daily_operations"
                        else contracts["optional"]
                    )
                )
                fields = list(dict.fromkeys(required + optional))
                with st.form("import_data_" + workspace):
                    mapping = {}
                    with st.expander("Column mapping", expanded=True):
                        columns = st.columns(3)
                        for index, field in enumerate(fields):
                            choices = ["Not supplied"] + inspected["columns"]
                            suggested = next(
                                (
                                    name
                                    for name in [
                                        defaults.get("mapping", {}).get(field),
                                        field,
                                        *ALIASES.get(field, []),
                                    ]
                                    if name in inspected["columns"]
                                ),
                                None,
                            )
                            selected = columns[index % 3].selectbox(
                                field + (" *" if field in required else ""),
                                choices,
                                index=choices.index(suggested) if suggested else 0,
                                key=f"map_{workspace}_{fingerprint}_{field}",
                            )
                            if selected != "Not supplied":
                                mapping[field] = selected
                    date_format = st.selectbox(
                        "Date format",
                        ["%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y"],
                        index=["%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y"].index(
                            defaults.get("date_format", "%Y-%m-%d")
                        ),
                        format_func=lambda value: {
                            "%Y-%m-%d": "YYYY-MM-DD",
                            "%d/%m/%Y": "DD/MM/YYYY",
                            "%m/%d/%Y": "MM/DD/YYYY",
                        }[value],
                    )
                    mode = st.radio(
                        "Update type",
                        ["append", "correct"],
                        format_func=lambda value: (
                            "Add new rows / recognize repeats"
                            if value == "append"
                            else "Correct existing records"
                        ),
                    )
                    reason = st.text_input(
                        "Correction reason",
                        help="Required when changing an existing record. Previous versions stay available.",
                    )
                    retry = st.checkbox(
                        "Retry if this identical import previously failed or was interrupted"
                    )
                    submitted = st.form_submit_button("Import and run analysis", type="primary")
                if submitted:
                    body = {
                        "workspace": workspace,
                        "upload_id": inspected["upload_id"],
                        "mapping": mapping,
                        "sheet": inspected["sheet"],
                        "date_format": date_format,
                        "mode": mode,
                        "reason": reason,
                        "retry_failed": retry,
                        "expected_version": profile["version"]
                        or ("bootstrap" if workspace == "supermarket" else None),
                    }
                    job = client.post("/v1/data/imports", body)
                    st.session_state["last_import_" + workspace] = job["id"]
                    st.session_state["import_terminal_" + workspace] = False
        required = contracts["required"][profile["kind"]] or profile["keys"]
        st.download_button(
            "Download header template",
            ",".join(required) + "\n",
            file_name=f"{workspace}_template.csv",
            mime="text/csv",
        )
        st.caption(
            "Sales transactions need a unique line/event ID; an invoice ID alone may repeat. Returns use Event_Type=return with positive quantity and revenue magnitudes. Missing dates and unknown values are not filled with zero."
        )
        identifier = st.session_state.get("last_import_" + workspace)
        if identifier:
            polling = not st.session_state.get("import_terminal_" + workspace, False)

            @st.fragment(run_every="3s" if polling else None)
            def progress():
                try:
                    job = client.get("/v1/data/imports/" + identifier)
                    display_import(job)
                    if job["status"] not in {"queued", "running"} and not st.session_state.get(
                        "import_terminal_" + workspace
                    ):
                        st.session_state["import_terminal_" + workspace] = True
                        st.rerun()
                except ServiceError as exc:
                    st.error(str(exc))

            progress()
    with analysis_tab:
        render_analysis(client, workspace)
    with history_tab:
        jobs = client.get(f"/v1/data/workspaces/{workspace}/imports")["imports"]
        if jobs:
            st.dataframe(
                pd.DataFrame(jobs)[["id", "status", "created_at", "updated_at", "attempts"]],
                hide_index=True,
                width="stretch",
            )
            selected = st.selectbox("Inspect an import", [job["id"] for job in jobs])
            display_import(next(job for job in jobs if job["id"] == selected))
        else:
            st.caption("No imports recorded for this source yet.")
