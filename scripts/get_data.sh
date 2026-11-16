#!/usr/bin/env bash
# Download the Parfumo dataset (TidyTuesday 2024-12-10) into data/raw/.
#
# The URL is pinned to a specific commit instead of "main" so the file can
# never change underneath us.
#   TidyTuesday week : 2024-12-10
#   Pinned commit    : d0536f3c1433c4eff75f9b050108232011c451a7
#   Commit date      : 2024-11-26
#   Pinned on        : 2026-11-15
set -euo pipefail

COMMIT="d0536f3c1433c4eff75f9b050108232011c451a7"
URL="https://raw.githubusercontent.com/rfordatascience/tidytuesday/${COMMIT}/data/2024/2024-12-10/parfumo_data_clean.csv"

# Resolve the repo root so the script works from any directory.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${ROOT}/data/raw"
OUT="${OUT_DIR}/parfumo_data_clean.csv"

mkdir -p "${OUT_DIR}"

if [ -f "${OUT}" ]; then
  echo "Already exists, skipping download: ${OUT}"
else
  echo "Downloading ${URL}"
  curl -fL --retry 3 -o "${OUT}.tmp" "${URL}"
  mv "${OUT}.tmp" "${OUT}"
fi

echo "Rows (incl. header): $(wc -l < "${OUT}")"
echo "SHA-256: $(sha256sum "${OUT}" | cut -d' ' -f1)"
