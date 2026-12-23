"""Extract executed notebook orchestration after its reusable definitions are exported."""

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class RootArgument(ast.NodeTransformer):
    def visit_Assign(self, node):
        if any(isinstance(t, ast.Name) and t.id == "ROOT" for t in node.targets):
            node.value = ast.parse("Path(root).resolve()", mode="eval").body
        return self.generic_visit(node)


SPECS = {
    "data/prepare": ("01_data_audit.ipynb", "run_preparation", "", False),
    "pipelines/train": (
        "03_forecasting_experiments.ipynb",
        "run_training",
        """from minto_fmcg.features.build_features import KEYS, FEATURES, make_snapshot, make_training, attach_labels
from minto_fmcg.models.baselines import BaselineRegressor
from minto_fmcg.models.train import build_model
from minto_fmcg.models.evaluate import point_metrics, horizon_bucket
from minto_fmcg.models.tune import suggest_parameters
""",
        True,
    ),
    "pipelines/policy": (
        "04_inventory_finance_and_capacity.ipynb",
        "run_policy",
        """from minto_fmcg.decision.inventory import build_decisions, replay_inventory
from minto_fmcg.decision.production import allocate_production
""",
        True,
    ),
    "pipelines/bootstrap": (
        "05_daily_operating_workflow.ipynb",
        "run_operating_workflow",
        "from minto_fmcg.pipelines.daily import run_daily\n",
        True,
    ),
}
for module, (filename, function, imports, omit_definitions) in SPECS.items():
    notebook = json.loads((ROOT / "notebooks" / filename).read_text())
    cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    if any(
        cell.get("execution_count") is None
        or any(o.get("output_type") == "error" for o in cell["outputs"])
        for cell in cells
    ):
        raise ValueError(f"Notebook must execute successfully first: {filename}")
    sources = [
        "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        for cell in cells
        if not (omit_definitions and "export" in cell.get("metadata", {}).get("tags", []))
    ]
    tree = RootArgument().visit(ast.parse("\n\n".join(sources)))
    tree.body = [
        node
        for node in tree.body
        if not (isinstance(node, ast.FunctionDef) and node.name == "suggest_parameters")
    ]
    ast.fix_missing_locations(tree)
    body = ast.unparse(tree)
    if module != "pipelines/train":
        body = body.replace("SEED = 42\n", "")
    function_text = (
        f"def {function}(root):\n" + "\n".join("    " + line for line in body.splitlines()) + "\n"
    )
    main = f"""\n\ndef main():
    import argparse
    import os
    from pathlib import Path
    os.environ.setdefault('MPLBACKEND', 'Agg')
    parser = argparse.ArgumentParser(description='Reproduce {filename} as a batch pipeline')
    parser.add_argument('--root', type=Path, default=Path.cwd())
    args = parser.parse_args()
    try:
        {function}(args.root)
    except Exception:
        import mlflow
        if mlflow.active_run():
            mlflow.end_run(status='FAILED')
        raise

if __name__ == '__main__':
    main()
"""
    target = ROOT / "src/minto_fmcg" / f"{module}.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        f'"""Batch orchestration extracted after successful {filename} execution.\n\nEdit the notebook and re-extract; core feature/model/decision definitions are shared.\n"""\n\n'
        + imports
        + "\n"
        + function_text
        + main
    )
    print(target.relative_to(ROOT))
