#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="/opt/spark/data"
mkdir -p "$DATA_DIR"
SRC="$DATA_DIR/meta_Musical_Instruments.json.gz"

if [ ! -f "$SRC" ]; then
  echo "[DATA] Downloading UCSD Amazon 2018 meta_Musical_Instruments.json.gz..."
  curl -fSL --retry 5 --retry-delay 3 \
    "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/metaFiles2/meta_Musical_Instruments.json.gz" \
    -o "$SRC"
fi

echo "[DATA] Preparing amazon_metadata.csv (clean) and amazon_metadata_missing.csv (for BT22)..."
python3 /workspace/data/prepare_amazon.py "$SRC" "$DATA_DIR/amazon_metadata.csv"
python3 /workspace/data/prepare_amazon.py "$SRC" "$DATA_DIR/amazon_metadata_missing.csv" --keep-missing
ls -lh "$DATA_DIR"/amazon_metadata*.csv
wc -l "$DATA_DIR"/amazon_metadata*.csv
