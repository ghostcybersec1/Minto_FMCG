"""Run the notebook-validated daily workflow as a repeatable batch command."""

import argparse
import json
from pathlib import Path

from minto_fmcg.data.workspaces import current_history
from minto_fmcg.pipelines.daily import run_daily
from minto_fmcg.pipelines.locking import daily_writer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--input", type=Path)
    parser.add_argument("--as-of", required=True, help="Business date YYYY-MM-DD")
    args = parser.parse_args()
    root = args.root.resolve()
    with daily_writer(root):
        input_path = args.input or current_history(root)[0]
        result = run_daily(root, input_path, args.as_of)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
