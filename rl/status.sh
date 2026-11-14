#!/usr/bin/env bash
# Read-only status of a running Experiment 4 pod, from your own machine: rl/status.sh [pod-id]
# Never reads hidden-split results.
set -euo pipefail
POD=${1:-$(runpodctl pod list | python3 -c '
import json, sys
ids = [p["id"] for p in json.load(sys.stdin) if p.get("name", "").startswith("brbench-rl")]
print(ids[0] if ids else "")')}
[[ -n $POD ]] || { echo "no brbench-rl pod is running"; exit 1; }
read -r IP PORT STATUS COST < <(runpodctl pod get "$POD" | python3 -c '
import json, sys
p = json.load(sys.stdin)
s = p.get("ssh") or {}
print(s.get("ip") or "-", s.get("port") or "-", p.get("desiredStatus"), p.get("costPerHr"))')
echo "pod $POD: $STATUS, \$$COST/h"
[[ $IP != - ]] || { echo "no SSH endpoint (pod stopped?)"; exit 0; }
ssh -o BatchMode=yes -o ConnectTimeout=20 -i ~/.ssh/id_ed25519 -p "$PORT" "root@$IP" 'bash -s' <<'EOF'
R=/workspace/brbench_rl/exp4_rl
echo "== chain (last lines)"; grep -v "^ [+-~] " /workspace/brbench_rl/chain.out | tail -n 8 | cut -c1-200
echo "== GPUs"; nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader
echo "== running"; pgrep -af "build_data|train_grpo|rl.eval|rl.analyze|vllm serve" | cut -c1-90 | head -n 6
for d in "$R"/smoke_lr* "$R"/full_lr*; do
  [[ -d $d ]] || continue
  echo "== $(basename "$d")"
  [[ -f $d/train_log.jsonl ]] && { echo "steps logged: $(wc -l <"$d/train_log.jsonl")"; tail -n 3 "$d/train_log.jsonl" | cut -c1-300; }
  [[ -f $d/smoke_summary.json ]] && { echo "smoke_summary:"; cut -c1-1500 "$d/smoke_summary.json"; }
  [[ -f $d/DONE.json ]] && echo "DONE.json present"
done
echo "== spend"; tail -n 1 "$R/restarts.jsonl" 2>/dev/null | cut -c1-300
EOF
