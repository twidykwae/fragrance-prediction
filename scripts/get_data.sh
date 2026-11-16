#!/usr/bin/env bash
# Download the Parfumo dataset (TidyTuesday 2024-12-10) into data/raw/.
# Run from the project root: bash scripts/get_data.sh
#
#   TidyTuesday week : 2024-12-10
#   Pinned commit    : d0536f3c1433c4eff75f9b050108232011c451a7
#   Commit date      : 2024-11-26
#   Pinned on        : 2026-11-15
set -euo pipefail

# 1. Use a fixed commit and not "main", so that the file can never change
COMMIT="d0536f3c1433c4eff75f9b050108232011c451a7"
URL="https://raw.githubusercontent.com/rfordatascience/tidytuesday/${COMMIT}/data/2024/2024-12-10/parfumo_data_clean.csv"
OUT="data/raw/parfumo_data_clean.csv"

# 2. Make the folder, because git does not keep the data/ folder
mkdir -p data/raw

# 3. Download only if the file is not there. Save to a .tmp name first,
#    so that a broken download does not look like a complete file.
if [ -f "${OUT}" ]; then
  echo "Already exists, skipping download: ${OUT}"
else
  echo "Downloading ${URL}"
  curl -fL --retry 3 -o "${OUT}.tmp" "${URL}"
  mv "${OUT}.tmp" "${OUT}"
fi

# 4. Print the size and the checksum, so that we can confirm it is the same file
echo "Rows (incl. header): $(wc -l < "${OUT}")"
echo "SHA-256: $(sha256sum "${OUT}" | cut -d' ' -f1)"
