"""Notebook-derived decision/inventory; edit the notebook first, then re-export."""

import numpy as np
import pandas as pd


def build_decisions(operations, forecasts, as_of, scenario, buffer_ratios):
    as_of = pd.Timestamp(as_of)
    keys = ["Store_ID", "Product_ID"]
    history = operations.loc[operations.Date.le(as_of)].sort_values(keys + ["Date"])
    latest = history.groupby(keys).tail(1).copy()
    if latest.empty or not latest.Date.eq(as_of).all():
        raise ValueError("Incomplete latest inventory snapshots")
    if forecasts.duplicated(keys + ["target_date"]).any():
        raise ValueError("Duplicate forecast keys")
    if not pd.to_datetime(forecasts.origin).eq(as_of).all():
        raise ValueError("Forecast origin mismatch")
    if not (
        pd.to_datetime(forecasts.target_date)
        == as_of + pd.to_timedelta(forecasts.horizon, unit="D")
    ).all():
        raise ValueError("Forecast horizon/date mismatch")
    if set(map(tuple, forecasts[keys].drop_duplicates().to_numpy())) != set(
        map(tuple, latest[keys].to_numpy())
    ):
        raise ValueError("Forecast/inventory series mismatch")
    if (
        not forecasts.groupby(keys)
        .horizon.apply(lambda h: sorted(h.tolist()) == list(range(1, 29)))
        .all()
    ):
        raise ValueError("Require exactly 28 forecast days per series")
    if not np.isfinite(forecasts.prediction).all() or forecasts.prediction.lt(0).any():
        raise ValueError("Invalid forecast quantities")
    pack = int(scenario["case_pack_units"])
    minimum = int(scenario["minimum_order_units"])
    if pack <= 0 or minimum < 0:
        raise ValueError("Invalid pack/minimum order")
    recent = history.loc[history.Date.gt(as_of - pd.Timedelta(days=28))]
    diagnostics = recent.groupby(keys).agg(
        stockout_rate_28=("Out_Of_Stock_Flag", "mean"),
        sales_velocity_28=("Actual_Sales_Units", "mean"),
        waste_cost_28=("Waste_Financial_Loss_USD", "sum"),
    )
    latest = latest.merge(diagnostics, on=keys, validate="one_to_one")
    forecast_groups = {key: group.sort_values("horizon") for key, group in forecasts.groupby(keys)}
    rows = []
    for item in latest.itertuples(index=False):
        f = forecast_groups[(item.Store_ID, item.Product_ID)]
        lead = int(item.Delivery_Lead_Time_Days)
        protection = lead + int(scenario["review_period_days"])
        if str(protection) not in buffer_ratios:
            raise ValueError("No calibration for protection window")
        expected = float(f.loc[f.horizon.le(protection), "prediction"].sum())
        buffer = float(buffer_ratios[str(protection)] * (expected + 1))
        inbound = float(scenario["assumed_open_inbound_units"])
        committed = float(scenario["assumed_committed_units"])
        position = float(item.Closing_Inventory_Units) + inbound - committed
        gap = max(0, expected + buffer - position)
        proposed = 0 if gap <= 0 else int(np.ceil(max(gap, minimum) / pack) * pack)
        shelf_cap = None
        if item.Is_Perishable and pd.notna(item.Standard_Shelf_Life_Days):
            shelf_days = int(item.Standard_Shelf_Life_Days)
            if lead + shelf_days <= 28:
                shelf_cap = float(
                    f.loc[(f.horizon > lead) & (f.horizon <= lead + shelf_days), "prediction"].sum()
                )
                proposed = min(proposed, int(np.floor(shelf_cap / pack) * pack))
                if proposed < minimum:
                    proposed = 0
        cumulative = f.prediction.cumsum().to_numpy()
        exhausted = np.flatnonzero(cumulative > max(0, item.Closing_Inventory_Units))
        cover = float(exhausted[0] + 1) if len(exhausted) else np.nan
        priority = (
            "urgent_review"
            if np.isfinite(cover) and cover <= lead
            else ("replenishment_review" if proposed else "monitor")
        )
        rows.append(
            {
                "Store_ID": item.Store_ID,
                "Product_ID": item.Product_ID,
                "Category": item.Category,
                "Product_Name": item.Product_Name,
                "as_of": as_of,
                "lead_time_assumption_days": lead,
                "protection_days": protection,
                "on_hand_units": int(item.Closing_Inventory_Units),
                "assumed_inbound_units": inbound,
                "assumed_committed_units": committed,
                "inventory_position_units": position,
                "expected_protection_sales_units": expected,
                "buffer_units": buffer,
                "proposed_order_units": proposed,
                "case_pack_units": pack,
                "fresh_shelf_cap_units": shelf_cap,
                "forecast_cover_days": cover,
                "cover_exceeds_horizon": not len(exhausted),
                "inventory_value_usd": float(item.Closing_Inventory_Units * item.Cost_Price_USD),
                "proposed_purchase_outlay_usd": float(proposed * item.Cost_Price_USD),
                "full_price_gross_margin_7d_usd": float(
                    f.loc[f.horizon.le(7), "prediction"].sum()
                    * (item.Base_Price_USD - item.Cost_Price_USD)
                ),
                "unit_cost_usd": float(item.Cost_Price_USD),
                "base_price_usd": float(item.Base_Price_USD),
                "stockout_rate_28": item.stockout_rate_28,
                "sales_velocity_28": item.sales_velocity_28,
                "waste_cost_28": item.waste_cost_28,
                "priority": priority,
                "execution_status": "scenario_only_confirm_inbound_pack_and_commitments",
            }
        )
    result = pd.DataFrame(rows)
    assert result.proposed_order_units.ge(0).all()
    assert result.proposed_order_units.mod(pack).eq(0).all()
    return result


def replay_inventory(operations, forecast, as_of, scenario, buffer_ratios, policy_name):
    keys = ["Store_ID", "Product_ID"]
    as_of = pd.Timestamp(as_of)
    start = as_of + pd.Timedelta(days=1)
    days = int(scenario["replay_days"])
    if days > 23:
        raise ValueError("Replay requires spare forecast days for lead-time coverage")
    initial = operations.loc[operations.Date.eq(as_of)].sort_values(keys)
    future = operations.loc[
        (operations.Date >= start) & (operations.Date < start + pd.Timedelta(days=days))
    ]
    demand_groups = {key: g.sort_values("Date") for key, g in future.groupby(keys)}
    forecast_groups = {
        key: g.sort_values("horizon").prediction.to_numpy() for key, g in forecast.groupby(keys)
    }
    rng = np.random.default_rng(scenario["random_seed"])
    lead_draws = rng.integers(
        scenario["supplier_lead_days_min"],
        scenario["supplier_lead_days_max"] + 1,
        size=(len(initial), days),
    )
    records = []
    pack = int(scenario["case_pack_units"])
    for series_index, item in enumerate(initial.itertuples(index=False)):
        key = (item.Store_ID, item.Product_ID)
        f = forecast_groups[key]
        demand = demand_groups[key].Baseline_Demand_Units.to_numpy()
        assert len(demand) == days
        life = int(item.Standard_Shelf_Life_Days) if item.Expiry_Applicable else 100000
        lots = [[life - 1, int(item.Closing_Inventory_Units)]]
        pipeline = []
        for day in range(days):
            received = 0
            for arrival, quantity in pipeline:
                if arrival == day:
                    lots.append([day + life - 1, quantity])
                    received += quantity
            pipeline = [order for order in pipeline if order[0] > day]
            opening = sum(q for _, q in lots)
            remaining = int(demand[day])
            sold = 0
            for lot in sorted(lots, key=lambda entry: entry[0]):
                take = min(lot[1], remaining)
                lot[1] -= take
                remaining -= take
                sold += take
            wasted = sum(q for expiry, q in lots if expiry <= day)
            lots = [lot for lot in lots if lot[0] > day and lot[1] > 0]
            closing = sum(q for _, q in lots)
            assert opening - sold - wasted == closing
            planning_lead = int(item.Delivery_Lead_Time_Days)
            protection = planning_lead + scenario["review_period_days"]
            expected = float(f[day + 1 : day + 1 + protection].sum())
            if policy_name.endswith("calibrated"):
                buffer = buffer_ratios[str(protection)] * (expected + 1)
            else:
                buffer = 2 * float(f[day + 1 : day + 1 + protection].mean())
            position = closing + sum(q for _, q in pipeline)
            gap = max(0, expected + buffer - position)
            ordered = (
                0
                if gap == 0
                else int(np.ceil(max(gap, scenario["minimum_order_units"]) / pack) * pack)
            )
            if item.Is_Perishable:
                cap = float(f[day + 1 : min(len(f), day + 1 + life)].sum())
                ordered = min(ordered, int(np.floor(cap / pack) * pack))
            if ordered:
                pipeline.append((day + int(lead_draws[series_index, day]), ordered))
            cost = float(item.Cost_Price_USD)
            margin = max(0, float(item.Base_Price_USD) - cost)
            records.append(
                {
                    "policy": policy_name,
                    "Store_ID": item.Store_ID,
                    "Product_ID": item.Product_ID,
                    "Category": item.Category,
                    "date": start + pd.Timedelta(days=day),
                    "demand_units": int(demand[day]),
                    "sold_units": sold,
                    "lost_units": remaining,
                    "wasted_units": wasted,
                    "closing_units": closing,
                    "ordered_units": ordered,
                    "received_units": received,
                    "order_cost": scenario["fixed_order_cost_usd"] if ordered else 0,
                    "holding_cost": closing * cost * scenario["annual_holding_cost_rate"] / 365,
                    "waste_cost": wasted * cost,
                    "lost_margin_opportunity": remaining * margin,
                    "purchase_outlay": ordered * cost,
                    "closing_inventory_value": closing * cost,
                }
            )
    return pd.DataFrame(records)
