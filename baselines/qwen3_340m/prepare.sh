#!/usr/bin/env bash
# Assemble the official 21 sources plus the public development set.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=$(realpath -m "${1:?pass a new dataset root}")
workers=${WORKERS:-28}
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1
mkdir -p "$root"
python data/download_mix.py --raw-dir "$root/raw" --tokenizer-dir "$root/tokenizer"
python -c 'from kernels import get_kernel; get_kernel("kernels-community/flash-attn3", revision="7cb368cf8278b583132eb72cbf312d54586df2e2")'
python data/convert.py --source both --raw-dir "$root/raw" --out-dir "$root/work" --workers "$workers"
for split in dev final; do
    python data/build_splits_fast.py --preset "$split" --work-dir "$root/work" \
        --tokenizer "$root/tokenizer/tokenizer.json" --out "$root/$split-data" --workers "$workers"
done
python data/build_extra.py --sources extra --raw-dir "$root/raw" --dev-dir "$root/dev-data" \
    --final-dir "$root/final-data" --out-dir "$root/extras" --work-dir "$root/work-extra" --workers "$workers"
python data/build_mix.py --train-dir "$root/dev-data/train" --extra-dir "$root/extras" \
    --out "$root/train" --workers "$workers" --tokenize --tokenizer "$root/tokenizer/tokenizer.json"
ln -sfn dev-data/dev "$root/dev"
