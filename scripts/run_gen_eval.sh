#!/bin/bash
# Generate with vLLM, then verify on the CPUs of the same node.
# Usage (PHYSLLM_ROOT is the directory for runs and the truth cache):
#   bash scripts/run_gen_eval.sh <run_name> <problems...> -- <generate.py args>
# Writes $PHYSLLM_ROOT/runs/<run_name>/{gens.jsonl,gens.jsonl.meta.json,eval/...}
set -euo pipefail
: "${PHYSLLM_ROOT:?set PHYSLLM_ROOT}"
name=$1; shift
probs=()
while [[ $# -gt 0 && $1 != "--" ]]; do probs+=("$1"); shift; done
shift || true
out=$PHYSLLM_ROOT/runs/$name
mkdir -p "$out"
cd "$(dirname "$0")/.."
echo "[$(date +%T)] run $name on $(hostname) gpus=${CUDA_VISIBLE_DEVICES:-none} cpus=$(nproc)"
if [[ ! -s $out/gens.jsonl ]]; then
  # DP=<n>: n independent single-GPU vLLM engines on problem shards (no tensor parallelism); full logs in gen*.log.
  DP=${DP:-1}
  if [[ $DP -gt 1 ]]; then
    pids=()
    for k in $(seq 0 $((DP - 1))); do
      CUDA_VISIBLE_DEVICES=$k python -m physllm.inference.generate --problems "${probs[@]}" \
        --out "$out/gens.shard$k.jsonl" --shard "$k/$DP" "$@" > "$out/gen$k.log" 2>&1 &
      pids+=($!)
    done
    fail=0
    for k in "${!pids[@]}"; do
      wait "${pids[$k]}" || { fail=1; grep -vE "it/s\]|s/it\]" "$out/gen$k.log" | tail -n 40; }
    done
    [[ $fail == 0 ]] || exit 1
    cat "$out"/gens.shard*.jsonl > "$out/gens.jsonl.part" && mv "$out/gens.jsonl.part" "$out/gens.jsonl"
    grep -h -e total -e resuming "$out"/gen*.log || true
  else
    python -m physllm.inference.generate --problems "${probs[@]}" --out "$out/gens.jsonl" "$@" > "$out/gen.log" 2>&1 \
      || { grep -vE "it/s\]|s/it\]" "$out/gen.log" | tail -n 80; exit 1; }
    grep -vE "it/s\]|s/it\]" "$out/gen.log" | tail -n 15
  fi
fi
echo "[$(date +%T)] generation done"
python -m physllm.evaluation.evaluate --problems "${probs[@]}" --generations "$out/gens.jsonl" \
  --truth-cache "$PHYSLLM_ROOT/truth" --out "$out/eval" --workers "$(nproc)" --timeout 60 ${EVAL_ARGS:-}
echo "[$(date +%T)] done"
