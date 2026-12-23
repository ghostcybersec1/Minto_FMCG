# Project working instructions

Follow the user's notebook-first ML engineering workflow. Implement and execute analysis, features, experiments and decision logic visibly in notebooks before extracting validated logic into `src`. Do not replace substantive notebook work with wrappers around scripts. Do not describe planned services as implemented.

- Preserve immutable raw snapshots, source provenance, units, licenses and manifest checks. Keep credentials and raw data out of Git.
- Public datasets are separate benchmarks, not a joinable supply chain. Use the source register and measured audit before selecting features.
- After notebook validation, extract shared production functions and verify notebook/script parity. Track experiments, parameters, folds, metrics, datasets and artifacts in MLflow. Keep evaluation outcomes out of development decisions and use `configs/evaluation_plan.json` before training.
- Explain quality findings and assumptions. Never silently deduplicate invoices, clip unknown fields, replace missing sales with zero, or fabricate absent company data.
- Follow the user's requested pace and current stage. Add operational infrastructure when its stage and measured need justify it.

<!-- CODEGRAPH_START -->
## CodeGraph

In repositories indexed by CodeGraph (a `.codegraph/` directory exists at the repo root), reach for it BEFORE grep/find or reading files when you need to understand or locate code:

- **MCP tool** (when available): `codegraph_explore` answers most code questions in one call — the relevant symbols' verbatim source plus the call paths between them, including dynamic-dispatch hops grep can't follow. Name a file or symbol in the query to read its current line-numbered source. If it's listed but deferred, load it by name via tool search.
- **Shell** (always works): `codegraph explore "<symbol names or question>"` prints the same output.

If there is no `.codegraph/` directory, skip CodeGraph entirely — indexing is the user's decision.
<!-- CODEGRAPH_END -->
