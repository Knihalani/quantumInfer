#!/bin/bash
# P27 GPU window 12:15-14:30 UTC (8 GPUs): our engine on GLM-5.3, same 8xB200 node type as the competitors.
cd "$(dirname "$0")"
until [ $(date -u +%H%M) -ge 1215 ]; do sleep 5; done
echo "$(date -u +%T) dev unit tests (1 GPU): fp8 GEMMs, Triton dispatch == torch dispatch, tiny GLM vs HF fp32"
timeout 400 modal run modal_p27.py --job t_glm --arg '{"n_gen": 16, "fast": true}' --gpus dev > logs/w2_tglm.log 2>&1
python3 -c "import json;R=json.load(open('out/res_t_glm.json'));print({k:v for k,v in R['unit'].items() if 'align' in k})"
ALIGN=$(python3 -c "import json;R=json.load(open('out/res_t_glm.json'));print('true' if all(v for k,v in R['unit'].items() if 'align' in k) else 'false')")
echo "$(date -u +%T) align_triton=$ALIGN; start bench (8xB200)"
PLAN='{"single":["code","chat","wikitext@512"],"single_t1":["chat","heldout"],"batched":[1,8,32,64,128],"shared":[32,128],"ttft":[8192,32768],"ttft_reps":5}'
timeout 7800 modal run modal_p27.py --job bench_glm --gpus b200x8 --out out/res_bench_w2a.json \
  --arg "{\"plan\": $PLAN, \"tag\": \"w2a\", \"align_triton\": $ALIGN}" > logs/w2_bench_a.log 2>&1
echo "$(date -u +%T) bench done rc=$?"
