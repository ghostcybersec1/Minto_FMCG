"""Notebook-derived reporting/departments; edit the notebook first, then re-export."""

import pandas as pd


def write_department_report(
    path, forecasts, decisions, finance, production, management, monitoring
):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    network = forecasts.groupby("target_date").prediction.sum()
    category = finance.sort_values("proposed_purchase_outlay_usd", ascending=False)
    priorities = decisions.groupby(["Store_ID", "priority"]).size().unstack(fill_value=0)
    capacity = (
        production.groupby("Category")[["planned_units", "unmet_units"]].sum()
        if len(production)
        else pd.DataFrame()
    )
    figure = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[
            "Network sales plan (observed-unit target)",
            "Finance: proposed procurement outlay (USD)",
            "Operations: review queue by store",
            "Producer: scenario allocation",
        ],
    )
    figure.add_trace(
        go.Scatter(x=network.index, y=network.values, name="Point forecast"), row=1, col=1
    )
    figure.add_trace(
        go.Bar(
            x=category.Category, y=category.proposed_purchase_outlay_usd, name="Proposed outlay"
        ),
        row=1,
        col=2,
    )
    for priority in priorities:
        figure.add_trace(
            go.Bar(x=priorities.index, y=priorities[priority], name=priority), row=2, col=1
        )
    if len(capacity):
        for name in ["planned_units", "unmet_units"]:
            figure.add_trace(go.Bar(x=capacity.index, y=capacity[name], name=name), row=2, col=2)
    figure.update_layout(
        height=1000,
        barmode="stack",
        title=f"Minto FMCG · {management['as_of']} · HISTORICAL SYNTHETIC REPLAY",
    )
    import html

    header = f"<h1>Daily operating review · {html.escape(management['as_of'])}</h1><p>Historical simulation; not a live company feed. Currency: USD. Forecast target: observed sold units.</p>"
    header += f"<p>Model age: {monitoring['model_age_days']} days. Source age against the wall clock: {monitoring['wall_clock_data_age_days']} days. Supply and factory quantities require confirmation of the stated scenario assumptions.</p>"
    header += "<h2>Management</h2>" + pd.Series(management).to_frame("value").to_html(escape=True)
    body = figure.to_html(full_html=False, include_plotlyjs=True)
    body += "<h2>Finance · actual last 28 days and planning scenario</h2>" + finance.round(
        2
    ).to_html(index=False, escape=True)
    body += "<h2>Operations · priority items</h2>" + decisions.sort_values(
        "forecast_cover_days"
    ).head(25)[
        [
            "Store_ID",
            "Product_Name",
            "on_hand_units",
            "forecast_cover_days",
            "proposed_order_units",
            "priority",
        ]
    ].to_html(index=False, escape=True)
    body += "<p>Accounting scope: sales/cost reconciliation and gross contribution. General ledger, taxes, receivables, payables and payments are not connected.</p>"
    path.write_text(
        '<!doctype html><html><head><meta charset="utf-8"><title>Minto FMCG daily review</title><style>body{font-family:system-ui;max-width:1400px;margin:32px auto;padding:0 24px;color:#173047}table{border-collapse:collapse;font-size:13px}td,th{padding:7px;border-bottom:1px solid #ddd}h1,h2{color:#195f91}</style></head><body>'
        + header
        + body
        + "</body></html>"
    )
