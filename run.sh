#!/usr/bin/env bash
# Run notebooks headlessly (no browser). Results are saved into each notebook and outputs/.
#   bash run.sh                                   # run every notebook
#   bash run.sh src/GLUE/roberta_base_GLUE_LoRA.ipynb   # run selected notebooks
set -euo pipefail
cd "$(dirname "$0")"

if [ "$#" -gt 0 ]; then
  notebooks=("$@")
else
  notebooks=(src/GLUE/*.ipynb src/SUPERGLUE/*.ipynb)
fi

for nb in "${notebooks[@]}"; do
  echo ">>> Running $nb"
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$nb"
done
