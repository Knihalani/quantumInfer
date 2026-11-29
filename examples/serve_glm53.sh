#!/usr/bin/env bash
# Production OpenAI-compatible serving example for GLM-5.3 on one 8-GPU node.
# Requires: pip install vllm==0.34.0 "git+https://github.com/Knihalani/quantumInfer.git#subdirectory=vllm_plugin"
set -euo pipefail
MODEL="${MODEL:-zai-org/GLM-5.3}"
PORT="${PORT:-8000}"
TP="${TP:-8}"
K="${K:-12}"
MTP_LEN="${MTP_LEN:-2}"

# fastsafetensors substantially reduces checkpoint-load time when the local HF
# cache is already present. Remove --load-format if your vLLM build lacks it.
exec vllm serve "$MODEL" \
  --tokenizer-mode glm5_next \
  --tensor-parallel-size "$TP" \
  --kv-cache-dtype fp8_e4m3 \
  --load-format fastsafetensors \
  --port "$PORT" \
  --speculative-config "{\"method\":\"quantum\",\"num_speculative_tokens\":${K},\"enable_adaptive_verification\":true,\"speculator_options\":{\"mtp_len\":${MTP_LEN},\"jacobi\":1,\"suffix\":1,\"mix\":\"tail\"}}"
