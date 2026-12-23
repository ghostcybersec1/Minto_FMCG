"""Notebook-derived decision/production; edit the notebook first, then re-export."""

import numpy as np


def allocate_production(decisions, scenario):
    from scipy.optimize import Bounds, LinearConstraint, milp

    products = (
        decisions.groupby(["Product_ID", "Category"])
        .agg(
            required_units=("proposed_order_units", "sum"),
            unit_cost_usd=("unit_cost_usd", "first"),
            base_price_usd=("base_price_usd", "first"),
        )
        .reset_index()
    )
    products = products.loc[products.required_units.gt(0)].reset_index(drop=True)
    if products.empty:
        return products, {"status": "no_requirement", "success": True}
    p = scenario["production"]
    pack = scenario["case_pack_units"]
    n = len(products)
    max_cases = np.ceil(products.required_units.to_numpy() / pack)
    contribution = (
        np.maximum(0, (products.base_price_usd - products.unit_cost_usd).to_numpy()) * pack
    )
    objective = np.r_[-contribution, np.repeat(p["setup_cost_usd"], n)]
    rows = []
    upper = []
    for category in sorted(products.Category.unique()):
        mask = products.Category.eq(category).to_numpy().astype(float)
        rows.append(np.r_[mask * p["minutes_per_case"], mask * p["setup_minutes_per_product"]])
        upper.append(p["minutes_available_per_line"])
    rows.append(np.r_[products.unit_cost_usd.to_numpy() * pack, np.zeros(n)])
    upper.append(p["material_spend_budget_usd"])
    for i in range(n):
        row = np.zeros(2 * n)
        row[i] = 1
        row[n + i] = -max_cases[i]
        rows.append(row)
        upper.append(0)
        row = np.zeros(2 * n)
        row[n + i] = 1
        row[i] = -1
        rows.append(row)
        upper.append(0)
    matrix = np.vstack(rows)
    result = milp(
        objective,
        integrality=np.ones(2 * n),
        bounds=Bounds(np.zeros(2 * n), np.r_[max_cases, np.ones(n)]),
        constraints=LinearConstraint(matrix, np.full(len(rows), -np.inf), np.asarray(upper)),
        options={"time_limit": 30, "mip_rel_gap": 0.001},
    )
    if result.x is None:
        raise RuntimeError(f"No feasible production allocation: {result.message}")
    solution = np.rint(result.x).astype(int)
    assert np.all(matrix @ solution <= np.asarray(upper) + 1e-6), (
        "Independent constraint verification failed"
    )
    products["planned_cases"] = solution[:n]
    products["setup"] = solution[n:]
    products["planned_units"] = products.planned_cases * pack
    products["unmet_units"] = products.required_units - products.planned_units
    products["material_outlay_usd"] = products.planned_units * products.unit_cost_usd
    products["capacity_minutes"] = (
        products.planned_cases * p["minutes_per_case"]
        + products.setup * p["setup_minutes_per_product"]
    )
    metadata = {
        "status": result.message,
        "success": bool(result.success),
        "mip_gap": float(result.mip_gap),
        "objective_value": float(-result.fun),
        "verified_feasible": True,
        "scenario_only": True,
    }
    return products, metadata
