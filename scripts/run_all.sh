#!/usr/bin/env bash
# Run the full pipeline from the project root. Run scripts/get_data.sh first.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python -m src.clean   # raw data -> data/processed/perfumes_clean.csv
python -m src.split   # clean data -> train.csv, val.csv, test.csv
