# muse-compute-pub

Public compute-scripts repo for the stock-prediction worker (GitHub Actions).
Scripts only — all data, models and forward signals live in the private repo
`qqq-mz/muse-compute` (Releases: sp-data-v3 / sp-p4-model / sp-p4-forward),
which jobs access via the `DATA_REPO_TOKEN` secret (fine-grained PAT scoped
to that single repo). No data or credentials are stored in this repo.
