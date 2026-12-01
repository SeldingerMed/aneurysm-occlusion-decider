#!/usr/bin/env bash
# GPU job: smoke pass, then one full fine-tune per arm. Runs from the uploaded job directory in /workspace.
# Arms come from arms.txt ("<name> <remote_train.py args...>" per line); the first arm also dumps zero-shot logits.
set -euo pipefail
JOB=$(cd "$(dirname "$0")" && pwd)
cd "$JOB"
export HF_HOME="${HOME}/.cache/hf"          # model weights stay off the synced workspace
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
REV=$(python3 -c "import json;print(json.load(open('config.json'))['revision'])")
MODEL=$(python3 -c "import json;print(json.load(open('config.json'))['model'])")
nvidia-smi --query-gpu=name,memory.total --format=csv | tee env-gpu.txt
python3 -m pip install -q --no-cache-dir torch==2.14.0 torchvision==0.29.0 transformers==5.17.0 safetensors==0.8.0 \
  pillow==12.3.0 huggingface-hub==1.31.0 "peft>=0.19" 2>&1 | tail -3
python3 -m pip install -q --no-cache-dir flash-linear-attention==0.5.2 2>&1 | tail -2 || echo "fla not installed; torch kernels"
python3 -m pip freeze > env-pip.txt
echo "== smoke"
read -r _ SMOKE_ARGS < <(head -1 arms.txt)
# shellcheck disable=SC2086
python3 remote_train.py --model "$MODEL" --revision "$REV" --out out-smoke --limit 48 --max-steps 3 $SMOKE_ARGS
first=1
while read -r ARM ARGS; do
  [ -z "${ARM:-}" ] && continue
  echo "== arm $ARM: $ARGS"
  extra=""; [ $first -eq 1 ] || extra="--skip-zero-shot"
  # shellcheck disable=SC2086
  python3 remote_train.py --model "$MODEL" --revision "$REV" --out "out-$ARM" $ARGS $extra
  first=0
done < arms.txt
tar -czf results.tgz --exclude 'out-smoke*' out-*/*.jsonl out-*/env.json out-*/DONE out-*/adapter/adapter_config.json \
  env-gpu.txt env-pip.txt
tar -czf adapter.tgz --exclude 'out-smoke*' out-*/adapter
sha256sum results.tgz adapter.tgz | tee results.sha256
echo "== done"
