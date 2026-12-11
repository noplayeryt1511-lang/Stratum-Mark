#!/usr/bin/env bash
# Full desktop matrix: waits for each model's files, generates, then oracle perplexity + analysis.
set -euo pipefail
cd "$(dirname "$0")/.."
MD=${SM_MODELS_DIR:-/home/user/models}
MODELS=${MODELS:-"qwen2.5-0.5b llama3.2-1b gemma3-1b qwen2.5-1.5b"}
files_for() { python3 -c "import json,sys;c=json.load(open('bench/models.json'));print(' '.join(m['files'][q] for m in c['models'] if m['name']=='$1' for q in m['files']))"; }
for m in $MODELS; do
  for f in $(files_for "$m"); do
    until [ -f "$MD/$f" ]; do sleep 30; done
  done
  python3 bench/run_desktop.py --models-dir "$MD" --models "$m" --no-ppl
  python3 bench/analyze.py --models-dir "$MD" || true   # interim results
done
python3 bench/run_desktop.py --models-dir "$MD" --models $MODELS
python3 bench/analyze.py --models-dir "$MD"
echo ALL_DONE
