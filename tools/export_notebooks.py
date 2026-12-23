"""Extract only successfully executed notebook definitions into production modules.

Notebooks remain the implementation source. Run the notebook before exporting;
this tool does not train models or manufacture notebook outputs.
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPORTS = {
    "imports": (
        "06_incremental_data_updates.ipynb",
        "import csv\nimport json\nimport zipfile\nfrom pathlib import Path\nimport numpy as np\nimport pandas as pd\nimport pyarrow.parquet as pq\nimport openpyxl\n",
    ),
    "forecasting": (
        "03_forecasting_experiments.ipynb",
        """import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
""",
    ),
    "decisions": (
        "04_inventory_finance_and_capacity.ipynb",
        "import numpy as np\nimport pandas as pd\n",
    ),
    "daily": (
        "05_daily_operating_workflow.ipynb",
        """import hashlib
import json
import tempfile
import time
from pathlib import Path
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from minto_fmcg.forecasting import FEATURES, make_snapshot, horizon_bucket
from minto_fmcg.decisions import build_decisions, allocate_production
""",
    ),
}


def export(name: str) -> Path:
    filename, imports = EXPORTS[name]
    notebook_path = ROOT / "notebooks" / filename
    notebook = json.loads(notebook_path.read_text())
    cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    if not cells or any(cell.get("execution_count") is None for cell in cells):
        raise ValueError(f"Execute every code cell before extracting {filename}")
    if any(output.get("output_type") == "error" for cell in cells for output in cell["outputs"]):
        raise ValueError(f"Resolve notebook execution errors before extracting {filename}")
    definitions = []
    for cell in cells:
        if "export" in cell["metadata"].get("tags", []):
            source = cell["source"]
            definitions.append("".join(source) if isinstance(source, list) else source)
    if name == "forecasting":
        # The search-space helper is demonstrated in the executed experiment
        # cell alongside Optuna orchestration, rather than an export-only cell.
        helpers = []
        for cell in cells:
            source = cell["source"]
            source = "".join(source) if isinstance(source, list) else source
            helpers.extend(
                ast.get_source_segment(source, node)
                for node in ast.parse(source).body
                if isinstance(node, ast.FunctionDef) and node.name == "suggest_parameters"
            )
        if len(helpers) != 1:
            raise ValueError("Expected exactly one executed suggest_parameters definition")
        definitions.extend(helpers)
    if not definitions:
        raise ValueError(f"No export-tagged definitions in {filename}")
    body = "\n\n".join(definitions)
    ast.parse(imports + body)
    digest = hashlib.sha256(ast.dump(ast.parse(body)).encode()).hexdigest()
    target = ROOT / "src/minto_fmcg" / f"{name}.py"
    header = (
        f'"""Extracted after successful execution of notebooks/{filename}.\n\n'
        f"Edit and rerun the notebook first, then run tools/export_notebooks.py.\n"
        f'Notebook definitions AST SHA256: {digest}\n"""\n\n'
    )
    target.write_text(header + imports + "\n\n" + body + "\n")
    return target


LAYER_SPECS = {
    "imports": [
        (
            "data/ingestion",
            [
                "IMPORT_KINDS",
                "IMPORT_OPTIONAL",
                "IMPORT_MAX_ROWS",
                "IMPORT_MAX_BYTES",
                "ImportProblem",
                "import_keys",
                "read_import_file",
                "normalize_import",
                "align_history",
                "analyze_history",
            ],
            EXPORTS["imports"][1],
        ),
    ],
    "forecasting": [
        (
            "features/build_features",
            [
                "KEYS",
                "CATEGORICAL",
                "NUMERIC",
                "FEATURES",
                "make_snapshot",
                "attach_labels",
                "make_training",
            ],
            "import numpy as np\nimport pandas as pd\nfrom minto_fmcg.models.baselines import croston_sba\n",
        ),
        (
            "models/baselines",
            ["croston_sba", "BaselineRegressor"],
            "import numpy as np\nfrom sklearn.base import BaseEstimator, RegressorMixin\n",
        ),
        (
            "models/train",
            ["build_model"],
            "from sklearn.compose import ColumnTransformer\nfrom sklearn.preprocessing import OneHotEncoder\nfrom sklearn.impute import SimpleImputer\nfrom sklearn.pipeline import Pipeline\nfrom lightgbm import LGBMRegressor\nfrom xgboost import XGBRegressor\nfrom minto_fmcg.models.baselines import BaselineRegressor\nfrom minto_fmcg.features.build_features import CATEGORICAL, NUMERIC\n",
        ),
        ("models/evaluate", ["point_metrics", "horizon_bucket"], "import numpy as np\n"),
        ("models/tune", ["suggest_parameters"], ""),
    ],
    "decisions": [
        (
            "decision/inventory",
            ["build_decisions", "replay_inventory"],
            "import numpy as np\nimport pandas as pd\n",
        ),
        ("decision/production", ["allocate_production"], "import numpy as np\n"),
    ],
    "daily": [
        (
            "utils/artifacts",
            ["file_digest", "verify_daily_snapshot"],
            "import hashlib\nimport json\nfrom pathlib import Path\n",
        ),
        (
            "serving/model",
            ["verify_model"],
            "import mlflow.sklearn\nfrom minto_fmcg.features.build_features import FEATURES\nfrom minto_fmcg.utils.artifacts import file_digest\n",
        ),
        ("monitoring/drift", ["feature_drift"], "import numpy as np\n"),
        (
            "monitoring/performance",
            ["score_previous_forecast"],
            "import json\nimport pandas as pd\nfrom minto_fmcg.utils.artifacts import verify_daily_snapshot\n",
        ),
        ("reporting/departments", ["write_department_report"], "import pandas as pd\n"),
        (
            "pipelines/daily",
            ["run_daily"],
            EXPORTS["daily"][1]
            + "from minto_fmcg.utils.artifacts import file_digest, verify_daily_snapshot\nfrom minto_fmcg.serving.model import verify_model\nfrom minto_fmcg.monitoring.drift import feature_drift\nfrom minto_fmcg.monitoring.performance import score_previous_forecast\nfrom minto_fmcg.reporting.departments import write_department_report\n",
        ),
    ],
}


def write_layers(name: str) -> None:
    flat = ROOT / "src/minto_fmcg" / f"{name}.py"
    source = flat.read_text()
    nodes = {}
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            nodes[node.name] = ast.get_source_segment(source, node)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    nodes[target.id] = ast.get_source_segment(source, node)
    compatibility = [
        '"""Compatibility imports; implementation lives in the named pipeline layers."""',
        "",
    ]
    for module, names, imports in LAYER_SPECS[name]:
        target = ROOT / "src/minto_fmcg" / f"{module}.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        (target.parent / "__init__.py").touch()
        definitions = "\n\n".join(nodes[symbol] for symbol in names)
        header = f'"""Notebook-derived {module}; edit the notebook first, then re-export."""\n\n'
        target.write_text(header + imports + "\n" + definitions + "\n")
        dotted = module.replace("/", ".")
        compatibility.extend(
            f"from minto_fmcg.{dotted} import {symbol} as {symbol}" for symbol in names
        )
    flat.write_text("\n".join(compatibility) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modules", nargs="+", choices=EXPORTS)
    args = parser.parse_args()
    for name in args.modules:
        export(name)
        write_layers(name)
        print(f"Exported validated {name} notebook into pipeline layers")
