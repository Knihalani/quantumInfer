#!/bin/bash
# P27 GPU window 10:15-11:30 UTC (8xH200): competitor baselines on GLM-5.3, one 8-GPU container at a time.
# Each run gets a harness deadline so it stops itself before the window ends; a run is not started with < 20 min left.
cd "$(dirname "$0")"
END=$(date -u -d "11:27" +%s)
PLAN='{"single":["code","chat","wikitext@512"],"single_t1":["chat","heldout"],"batched":[1,8,32,64,128],"shared":[32,128],"ttft":[8192,32768],"reps":2,"ttft_reps":5}'
run() {  # engine mode tag
  now=$(date -u +%s)
  if [ $((END - now)) -lt 1200 ]; then echo "$(date -u +%T) skip $1 $2: <20 min left"; return; fi
  dl=$((END - 60))
  echo "$(date -u +%T) start $1 $2"
  timeout $((END - now + 120)) env P27_GPU=B200:8 modal run modal_comp.py::main --engine $1 --mode $2 --tag $3 --plan "$PLAN" \
    --opts "{\"deadline\": $dl, \"max_len\": 40960, \"max_seqs\": 128}" > logs/comp_$1_$2_$3.log 2>&1
  echo "$(date -u +%T) done $1 $2 rc=$?"
}
: echo "skip (reduced depth, real checkpoint, 8 ranks)"
: timeout 900 modal run modal_p27.py --job t_glm:main_real --arg '{"nl": 4, "shard": "ep_tp"}' --gpus b200x8 > logs/real4_w1.log 2>&1
: echo " rc=$?"
run vllm mtp w1
run sglang mtp w1
run vllm plain w1
