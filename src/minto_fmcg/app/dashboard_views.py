"""Interactive department views over validated API outputs; no model fitting here."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

TEAL = "#087F8C"
NAVY = "#172B4D"
AMBER = "#D18A15"
COLORS = [TEAL, "#4C78A8", AMBER, "#8E6C8A", "#5C8B65"]
px.defaults.color_discrete_sequence = COLORS
LABELS = {
    "inventory_value_usd": "Inventory value · USD",
    "proposed_purchase_outlay_usd": "Proposed purchases · USD",
    "sales_velocity_28": "Observed units/day · 28 days",
    "actual_revenue_28d_usd": "Observed revenue · 28 days · USD",
    "actual_sold_cost_28d_usd": "Sold-goods cost · 28 days · USD",
    "actual_waste_cost_28d_usd": "Waste cost · 28 days · USD",
    "gross_profit_before_waste_28d_usd": "Contribution before waste · 28 days · USD",
    "full_price_gross_margin_7d_usd": "Forecast full-price margin · 7 days · USD",
    "lower_80": "80% interval · lower units",
    "upper_80": "80% interval · upper units",
    "prediction": "Forecast units",
    "urgent_review": "Urgent review",
    "replenishment_review": "Replenishment review",
    "monitor": "Monitor",
    "planned_units": "Planned units",
    "unmet_units": "Unmet units",
}


def chart(figure, key):
    for trace in figure.data:
        trace.name = LABELS.get(trace.name, trace.name)
    figure.update_layout(
        template="plotly_white",
        colorway=COLORS,
        font={"family": "Arial", "color": NAVY},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 12, "r": 12, "t": 38, "b": 70},
        legend_title_text="",
        legend={"orientation": "h", "y": -0.25, "x": 0},
    )
    st.plotly_chart(figure, width="stretch", theme=None, key=key)


def table(frame, name, run_key):
    labels = {
        column: LABELS.get(
            column, column.replace("_", " ").title().replace("Usd", "USD").replace(" Id", " ID")
        )
        for column in frame.columns
    }
    st.dataframe(frame, hide_index=True, width="stretch", column_config=labels)
    st.download_button(
        "Download this table",
        frame.to_csv(index=False).encode(),
        file_name=f"{name}_{run_key}.csv",
        mime="text/csv",
        key=f"download_{name}",
    )


def filters(frame, key):
    left, right = st.columns(2)
    store = left.selectbox(
        "Store", ["All stores"] + sorted(frame.Store_ID.unique()), key=key + "_store"
    )
    category = right.selectbox(
        "Category", ["All categories"] + sorted(frame.Category.unique()), key=key + "_category"
    )
    selected = frame
    if store != "All stores":
        selected = selected.loc[selected.Store_ID.eq(store)]
    if category != "All categories":
        selected = selected.loc[selected.Category.eq(category)]
    st.caption(f"{len(selected):,} product–store combinations · {store} · {category}")
    return selected


def overview(operations, run_key):
    st.title("Daily overview")
    st.write("See where stock is moving and which planning decisions need attention.")
    selected = filters(operations, "overview")
    a, b, c, d = st.columns(4)
    a.metric("On-hand units", f"{selected.on_hand_units.sum():,.0f}")
    b.metric("Inventory value · USD", f"${selected.inventory_value_usd.sum():,.0f}")
    c.metric("Proposed purchases · USD", f"${selected.proposed_purchase_outlay_usd.sum():,.0f}")
    d.metric("Urgent reviews", f"{selected.priority.eq('urgent_review').sum():,}")
    st.caption(
        "On-hand stock is observed in the simulated source. Purchase proposals require planner review."
    )
    left, right = st.columns([1.1, 1])
    with left:
        grouped = selected.groupby("Category", as_index=False).agg(
            inventory_value_usd=("inventory_value_usd", "sum"),
            proposed_purchase_outlay_usd=("proposed_purchase_outlay_usd", "sum"),
        )
        fig = px.bar(
            grouped.sort_values("inventory_value_usd"),
            y="Category",
            x=["inventory_value_usd", "proposed_purchase_outlay_usd"],
            barmode="group",
            title="Capital in stock and proposed replenishment",
            labels={"value": "USD", "Category": "", "variable": "Measure"},
        )
        for trace in fig.data:
            trace.name = {
                "inventory_value_usd": "Inventory value",
                "proposed_purchase_outlay_usd": "Proposed purchases",
            }[trace.name]
        chart(fig, "overview_capital")
    with right:
        chart(
            px.scatter(
                selected,
                x="sales_velocity_28",
                y="forecast_cover_days",
                size="inventory_value_usd",
                color="priority",
                hover_name="Product_Name",
                hover_data=["Store_ID"],
                title="Sales movement and stock cover",
                labels={
                    "sales_velocity_28": "Observed units/day · past 28 days",
                    "forecast_cover_days": "Forecast stock cover · days",
                },
            ),
            "overview_movement",
        )
        st.caption(
            "Cover is capped at the 28-day forecast horizon. Low observed sales may reflect stockouts."
        )
    st.subheader("Highest purchase exposure")
    table(
        selected.nlargest(12, "proposed_purchase_outlay_usd")[
            [
                "Store_ID",
                "Product_Name",
                "Category",
                "on_hand_units",
                "sales_velocity_28",
                "proposed_order_units",
                "proposed_purchase_outlay_usd",
                "priority",
            ]
        ],
        "priority_exposure",
        run_key,
    )


def demand(operations, run_key, load):
    st.title("Demand & movement")
    st.write("Inspect one product at one store, with observed sales and the next 28 forecast days.")
    left, right = st.columns(2)
    store = left.selectbox("Store", sorted(operations.Store_ID.unique()), key="demand_store")
    products = operations.loc[operations.Store_ID.eq(store)].set_index("Product_ID")
    product = right.selectbox(
        "Product",
        list(products.index),
        format_func=lambda value: f"{products.loc[value, 'Product_Name']} · {value}",
        key="demand_product",
    )
    horizon = st.select_slider("Forecast horizon", options=[7, 14, 28], value=28)
    history = pd.DataFrame(
        load("/v1/sales/history", store_id=store, product_id=product, days=56)["records"]
    )
    forecast = pd.DataFrame(load("/v1/forecasts", table=True, store_id=store, product_id=product))
    forecast = forecast.loc[forecast.horizon.le(horizon)].copy()
    if history.empty or forecast.empty:
        st.info("There are no observations or forecasts for this selection.")
        return
    history["Date"] = pd.to_datetime(history.Date)
    forecast["target_date"] = pd.to_datetime(forecast.target_date)
    row = products.loc[product]
    a, b, c, d = st.columns(4)
    a.metric(f"Forecast units · {horizon} days", f"{forecast.prediction.sum():,.1f}")
    b.metric("On-hand units", f"{row.on_hand_units:,.0f}")
    c.metric("Observed units/day · 28 days", f"{row.sales_velocity_28:,.1f}")
    d.metric("Stockout days · shown history", f"{history.Out_Of_Stock_Flag.sum():,.0f}")
    figure = go.Figure()
    figure.add_scatter(
        x=forecast.target_date,
        y=forecast.upper_80,
        mode="lines",
        line={"width": 0},
        showlegend=False,
    )
    figure.add_scatter(
        x=forecast.target_date,
        y=forecast.lower_80,
        mode="lines",
        line={"width": 0},
        fill="tonexty",
        fillcolor="rgba(8,127,140,0.16)",
        name="80% interval · daily",
    )
    figure.add_scatter(
        x=history.Date,
        y=history.Actual_Sales_Units,
        name="Observed sales",
        line={"color": NAVY, "width": 2},
    )
    figure.add_scatter(
        x=forecast.target_date,
        y=forecast.prediction,
        name="Forecast sales",
        line={"color": TEAL, "width": 3, "dash": "dash"},
    )
    figure.update_layout(
        title=f"{row.Product_Name} · {store}",
        yaxis_title="Units sold per day",
        xaxis_title="",
        hovermode="x unified",
        yaxis_rangemode="tozero",
    )
    chart(figure, "demand_forecast")
    st.caption(
        "The target is observed sales. Daily intervals are not a confidence interval for the summed horizon. Stockouts can hide unmet demand."
    )
    with st.expander("Observed stock, waste and source rows"):
        chart(
            px.line(
                history,
                x="Date",
                y="Closing_Inventory_Units",
                labels={"Closing_Inventory_Units": "Closing stock · units"},
            ),
            "demand_stock",
        )
        table(history, "sales_history", run_key)
    table(forecast, "product_forecast", run_key)


def inventory(operations, run_key, load, client):
    st.title("Inventory & reviews")
    st.write("Prioritize stock exposure, inspect proposals and record a planner decision.")
    selected = filters(operations, "inventory")
    priorities = st.multiselect("Planning priority", sorted(selected.priority.unique()))
    if priorities:
        selected = selected.loc[selected.priority.isin(priorities)]
    table(
        selected.sort_values(
            ["forecast_cover_days", "proposed_purchase_outlay_usd"], ascending=[True, False]
        )[
            [
                "Store_ID",
                "Product_ID",
                "Product_Name",
                "on_hand_units",
                "forecast_cover_days",
                "cover_exceeds_horizon",
                "sales_velocity_28",
                "waste_cost_28",
                "proposed_order_units",
                "proposed_purchase_outlay_usd",
                "priority",
            ]
        ],
        "inventory",
        run_key,
    )
    queue = pd.DataFrame(load("/v1/departments/reviews", table=True))
    queue = queue.merge(selected[["Store_ID", "Product_ID"]], on=["Store_ID", "Product_ID"])
    events = client.get("/v1/reviews/events")
    client.check_snapshot({"metadata": {"run_key": events["run_key"]}}, run_key)
    events_frame = pd.DataFrame(events["events"])
    if not events_frame.empty:
        latest = events_frame.sort_values("created_at").drop_duplicates("review_id", keep="last")
        queue = queue.merge(latest[["review_id", "action"]], on="review_id", how="left")
        queue["latest_action"] = queue.action.fillna("unreviewed")
    else:
        queue["latest_action"] = "unreviewed"
    st.subheader("Planner review")
    unreviewed = st.checkbox("Show only unreviewed proposals", value=True)
    if unreviewed:
        queue = queue.loc[queue.latest_action.eq("unreviewed")]
    st.caption(
        f"{len(queue):,} matching proposals. Review actions are recorded; orders are not sent to suppliers."
    )
    if not queue.empty:
        lookup = queue.set_index("review_id")
        with st.form("planner_review"):
            review_id = st.selectbox(
                "Proposal",
                list(lookup.index),
                format_func=lambda value: (
                    f"{lookup.loc[value, 'Store_ID']} · {lookup.loc[value, 'Product_Name']} · {lookup.loc[value, 'proposed_order_units']:,.0f} units"
                ),
                key="review_item",
            )
            action = st.selectbox(
                "Decision",
                ["needs_information", "acknowledged", "rejected", "approved_for_external_review"],
                format_func=lambda value: value.replace("_", " ").capitalize(),
            )
            reviewer = st.text_input("Reviewer name", max_chars=100)
            reason = st.text_area("Reason / next action", max_chars=1000)
            submitted = st.form_submit_button("Record review", type="primary")
        if submitted:
            if not reviewer.strip() or len(reason.strip()) < 3:
                st.error("Enter a reviewer name and a reason of at least three characters.")
            else:
                client.post(
                    "/v1/reviews/events",
                    {
                        "run_key": run_key,
                        "review_id": review_id,
                        "action": action,
                        "reviewer": reviewer.strip(),
                        "reason": reason.strip(),
                    },
                )
                st.success("Review recorded. Refresh the workspace to update the queue.")
    else:
        st.info("No proposals match the current filters.")
    with st.expander("Review history for this publication"):
        if events_frame.empty:
            st.caption("No review actions have been recorded for this run.")
        else:
            st.dataframe(events_frame, hide_index=True, width="stretch")


def finance(run_key, load):
    st.title("Finance")
    st.write("Reconcile recent trading contribution and inspect inventory and purchasing exposure.")
    frame = pd.DataFrame(load("/v1/departments/finance", table=True))
    categories = st.multiselect(
        "Categories", sorted(frame.Category.unique()), key="finance_categories"
    )
    if categories:
        frame = frame.loc[frame.Category.isin(categories)]
    st.caption("All stores · USD · observed past 28 days unless marked as a proposal or forecast")
    a, b, c, d = st.columns(4)
    a.metric("Sales revenue", f"${frame.actual_revenue_28d_usd.sum():,.0f}")
    b.metric("Sold goods cost", f"${frame.actual_sold_cost_28d_usd.sum():,.0f}")
    c.metric("Waste cost", f"${frame.actual_waste_cost_28d_usd.sum():,.0f}")
    contribution = frame.gross_profit_before_waste_28d_usd - frame.actual_waste_cost_28d_usd
    d.metric("Contribution after waste", f"${contribution.sum():,.0f}")
    st.caption(
        "Contribution excludes overheads, taxes and financing. These are source-denominated USD amounts; no KES conversion is assumed."
    )
    left, right = st.columns(2)
    with left:
        chart(
            px.bar(
                frame.assign(contribution_after_waste_usd=contribution).sort_values(
                    "contribution_after_waste_usd"
                ),
                x="contribution_after_waste_usd",
                y="Category",
                title="Trading contribution · past 28 days",
                labels={"contribution_after_waste_usd": "USD", "Category": ""},
            ),
            "finance_contribution",
        )
    with right:
        chart(
            px.bar(
                frame,
                x="Category",
                y=["inventory_value_usd", "proposed_purchase_outlay_usd"],
                barmode="group",
                title="Current stock and proposed purchase exposure",
                labels={"value": "USD", "Category": ""},
            ),
            "finance_exposure",
        )
    table(frame, "finance", run_key)
    st.info(
        "The full-price 7-day margin is a forecast scenario. Cash collection, payables, tax and general-ledger postings are not connected."
    )


def production(run_key, load):
    st.title("Production planning")
    st.write("Inspect the saved capacity allocation and the demand it leaves unmet.")
    frame = pd.DataFrame(load("/v1/departments/production", table=True))
    assumptions = load("/v1/scenario")
    category = st.selectbox(
        "Category", ["All categories"] + sorted(frame.Category.unique()), key="production_category"
    )
    selected = frame if category == "All categories" else frame.loc[frame.Category.eq(category)]
    a, b, c, d = st.columns(4)
    a.metric("Required units", f"{selected.required_units.sum():,.0f}")
    b.metric("Planned units", f"{selected.planned_units.sum():,.0f}")
    c.metric("Unmet units", f"{selected.unmet_units.sum():,.0f}")
    d.metric("Material outlay · USD", f"${selected.material_outlay_usd.sum():,.0f}")
    st.warning(
        "Illustrative capacity scenario. Actual BOM, material availability, line rates and factory shifts are not connected."
    )
    grouped = selected.groupby("Category", as_index=False)[["planned_units", "unmet_units"]].sum()
    chart(
        px.bar(
            grouped,
            x="Category",
            y=["planned_units", "unmet_units"],
            title="Planned supply and unmet requirement",
            labels={"value": "Units", "Category": ""},
        ),
        "production_gap",
    )
    scenario = assumptions["scenario"]
    st.caption(
        f"Case pack: {scenario['case_pack_units']} units · {scenario['production']['minutes_available_per_line']} minutes per category line · network material budget: ${scenario['production']['material_spend_budget_usd']:,.0f}"
    )
    table(selected.sort_values("unmet_units", ascending=False), "production", run_key)
    with st.expander("Scenario assumptions and solver result"):
        st.json(assumptions)


def model_health(run_key, load, client, mlflow_url):
    st.title("Model & data health")
    st.write("Review measured accuracy, forecast outcomes and conditions requiring investigation.")
    monitoring = load("/v1/departments/monitoring")["data"]
    metrics = client.get("/v1/models/metrics")
    model = client.get("/v1/models/current")
    metadata = load("/v1/departments/monitoring")["metadata"]
    if metrics["run_id"] != metadata["model_run_id"] or model["run_id"] != metadata["model_run_id"]:
        st.warning(
            "The model registry has changed since this publication. Publish a new daily snapshot before comparing model metrics."
        )
        return
    selected = next(row for row in metrics["final_metrics"] if row["selected_pre_holdout"])
    a, b, c, d = st.columns(4)
    a.metric("Holdout WAPE", f"{selected['wape']:.2%}")
    b.metric("80% interval coverage", f"{metrics['interval_metrics']['coverage_80']:.2%}")
    c.metric("Model age at cutoff", f"{monitoring['model_age_days']} days")
    source_age = (pd.Timestamp.now(tz="UTC").date() - pd.Timestamp(metadata["as_of"]).date()).days
    d.metric("Source age today", f"{source_age} days")
    if monitoring["model_retraining_review_due"]:
        st.warning(
            "Model age requires a retraining review. No new model is promoted automatically."
        )
    st.caption(
        "WAPE is absolute forecast error divided by actual sales; lower is better. Holdout results are historical research evidence."
    )
    left, right = st.columns(2)
    with left:
        frame = pd.DataFrame(metrics["final_metrics"]).sort_values("wape")
        fig = px.bar(
            frame,
            x="family",
            y="wape",
            color="selected_pre_holdout",
            title="Fixed holdout comparison",
            labels={
                "family": "",
                "wape": "WAPE",
                "selected_pre_holdout": "Selected before holdout",
            },
        )
        fig.update_yaxes(tickformat=".0%")
        chart(fig, "model_comparison")
    with right:
        drift = pd.DataFrame(monitoring["feature_drift"]).T.reset_index(names="feature")
        fig = px.bar(
            drift, x="psi", y="feature", orientation="h", title="Feature drift against training"
        )
        fig.add_vline(x=0.2, line_dash="dash", line_color=AMBER)
        chart(fig, "model_drift")
        st.caption("PSI 0.2 is a review heuristic, not a validated business failure threshold.")
    st.subheader("Earlier forecasts with newly observed outcomes")
    previous = monitoring["previous_forecast_performance"]
    if previous.get("status") == "scored":
        a, b, c = st.columns(3)
        a.metric("Observed forecast rows", f"{previous['observed_rows']:,}")
        b.metric("WAPE on eligible outcomes", f"{previous['wape']:.2%}")
        c.metric("80% interval coverage", f"{previous['coverage_80']:.2%}")
    else:
        st.info("No eligible earlier forecast outcomes are available yet.")
    st.link_button("Open MLflow experiments", mlflow_url)
    with st.expander("Model identity and monitoring evidence"):
        st.json(model)
        st.json(monitoring)
