# quantumInfer

Quantum-inspired exact speculative inference for large FP8 mixture-of-experts LLMs, with a GLM-5.3 Modal implementation.

The engine combines target-exact speculative verification, multi-token prediction, whole-context suffix chains, amplitude-echo proposals, adaptive online tree selection, CUDA graph replay, block-FP8 tensor-core kernels, grouped MoE expert GEMMs, fused expert combine, and symmetric-memory tensor-parallel allreduce.

## Layout

- `engine/` — model-agnostic speculative decoding engine and core kernels.
- `p27/` — GLM-5.3 model adapter, FP8/MoE kernels, Modal launcher, benchmarks, and microbenchmarks.
- `results/` — measured benchmark artifacts.

## What “quantum-inspired” means here

The engine is classical CUDA inference organized around measurement semantics. Target-model logits act as measurement scores, a deterministic Gumbel measurement record makes sampling reproducible token-by-token, and speculative branches are only proposals. Every emitted token is measured by the target model at its own accepted prefix, so speculation changes speed rather than the model distribution within a fixed kernel configuration.

## Headline GLM-5.3 measurements

8x NVIDIA B300 on Modal, exact target-measured greedy decode, FP8 checkpoint, single user, 256 generated tokens:

| configuration | code tok/s | chat tok/s | note |
|---|---:|---:|---|
| no speculation control | 53.9 | 53.7 | 128-token sweep control |
| D3/C32 fixed tree | 144.6 | 94.2 | authoritative repeated benchmark; 148.3/96.6 in the later one-load comparison |
| D4/C8/W3 + truncated draft vocab | 106.3 | 116.7 | best chat shape in the one-load comparison |
| D3/C32/W3 repeat-loop case | 265.4 | 95.9 | code output entered a perfect periodic loop; not representative |
| vLLM 0.34 MTP5 FP8-KV direct | 525.5 | 344.1 | same 8x B300/harness; FP8 KV favors vLLM |

See `results/ANALYSIS.md` for controls, competitor context, caveats, and the full artifact list.

## npm installer CLI

The npm package is a source installer/CLI wrapper, not a JavaScript reimplementation:

```bash
npx quantuminfer quickstart
npx quantuminfer install
cd quantumInfer/p27
```

## Production vLLM plugin (active frontier)

`vllm_plugin/` packages the quantumInfer hybrid proposer as a standard vLLM general plugin. It combines MTP, whole-history suffix memory, and Jacobi fixed-point reuse inside vLLM's production runtime (continuous batching, optimized FP8 MoE/MLA kernels, CUDA graphs, OpenAI-compatible serving). The target-side verifier remains exact speculative verification within vLLM's numerical configuration.

```bash
# Install vLLM 0.34/nightly first (it is not on the public PyPI index used by pip).
# Then install the plugin without dependency resolution:
pip install --no-deps "git+https://github.com/Knihalani/quantumInfer.git#subdirectory=vllm_plugin"

# Offline or serve use: method "quantum" is registered by the installed entry point.
vllm serve zai-org/GLM-5.3 \
  --tensor-parallel-size 8 \
  --kv-cache-dtype fp8 \
  --speculative-config '{"method":"quantum","num_speculative_tokens":12,"enable_adaptive_verification":true,"speculator_options":{"mtp_len":2,"jacobi":1,"suffix":1,"mix":"tail"}}'
```

Useful proposer knobs, accepted either as `speculator_options` keys or environment variables: `mtp_len`/`QUANTUM_MTP_LEN` (default 5), `jacobi`/`QUANTUM_JACOBI`, `suffix`/`QUANTUM_SUFFIX`, `measurements`/`QUANTUM_MEAS`, `amplitude`/`QUANTUM_AMPLITUDE` (logit-margin-aware Jacobi confidence), and `mix`/`QUANTUM_MIX` (`tail`, `confidence`, or `stitch`).

Experimental frontier knobs:

- `memory_bypass`/`QUANTUM_MEMORY_BYPASS`: zero-draft memory execution. When the previous step's asynchronously published memory gate says every row has a full, sufficiently confident suffix chain, the proposer skips the MTP/DSpark draft model entirely and emits a measurement-memory/Jacobi chain. The decision uses stale double-buffered pinned gates to avoid a host/GPU synchronization; a wrong performance prediction only wastes or misses a bypass, never affects output exactness. Implemented for both `quantum` and experimental `quantumd`. Once a request enters bypass it is deliberately memory-only until completion: this avoids reusing a draft-model KV/state trajectory that missed catch-up tokens, and makes the experiment a true zero-draft universe rather than a partial acceleration.
- `memory_stream`/`QUANTUM_MEMORY_STREAM` (default 1): superposed memory drafting. Whole-history suffix scanning runs on a separate CUDA stream concurrently with the MTP draft pass, rather than sitting serially behind it.
- `vllm_plugin/quantum_infer_vllm/universe.py`: parallel-universe/tree speculation primitives: static branching topology construction, node-budget topology optimization, exact measurement-collapse semantics, and a Triton batched collapse kernel. These are the production integration substrate for branching speculative execution; full tree attention/scheduler integration is still experimental.

These frontier paths are exactness-preserving by construction: branches and prefetched memory only choose what is verified. Every emitted token still comes from the target model's measurement at the committed prefix.

## Run on Modal

Store the Hugging Face cache in a Modal volume named `qllm-big-vol` mounted at `/vol`, with GLM-5.3 present under HF's standard cache layout. Then:

```bash
cd p27
modal run modal_p27.py --job bench_glm --gpus b300x8 \
  --out out/res_glm.json \
  --arg '{"plan":{"single":["code","chat"],"single_t1":[],"batched":[],"shared":[],"ttft":[]},"reps":2,"D":3,"C":32,"E":0,"EW":1,"W":1,"align_triton":true,"ar32":true}'
```

Validation jobs:

```bash
modal run modal_p27.py --job t_align --gpus dev
modal run modal_p27.py --job t_fp8dense --gpus dev
modal run modal_p27.py --job t_symm --gpus h100x2
modal run modal_p27.py --job t_glm --gpus dev
modal run modal_p27.py --job t_echo --gpus dev
modal run modal_p27.py --job t_gsuf --gpus dev
modal run modal_p27.py --job t_jac --gpus dev
```

## Recommended GLM-5.3 shapes

Measured workload-dependent starting points:

- repetitive code / repetitive text: `D=3 C=32 W=1` — best code shape measured.
- chat / branching natural language: `D=4 C=8 W=3 dvocab=65536` — best chat shape measured.
- exact T=1 research: `D=3 C=16 J=8` — Jacobi fixed-point chain configuration currently under full-scale validation.

Example chat-shape benchmark argument fragment:

```bash
--arg '{"plan":{"single":["chat"],"single_t1":[],"batched":[],"shared":[],"ttft":[]},"reps":1,"D":4,"C":8,"W":3,"dvocab":65536,"align_triton":true,"ar32":true}'
```

## Competitor harness

The same code/chat decode harness can run vLLM or SGLang from their official images. Example direct comparison on 8x B300:

```bash
P27_GPU=B300:8 modal run modal_comp.py::main \
  --engine vllm --mode mtp --k 5 --tag b300mtp \
  --plan '{"single":["code","chat"],"reps":1}' \
  --opts '{"max_len":4096,"max_seqs":8}'
```

The reported vLLM configuration uses TP8, MTP5, and FP8 KV cache, matching the published GLM-5.3 serving recipe. FP8 KV is lossy, so that configuration is a speed-favorable competitor reference rather than an exactness-matched configuration.

## Exactness

Speculative proposals only decide which tokens are tested. Every emitted token is produced by the target model's own measurement at its own prefix, so no draft model approximation enters the output distribution. This is exact within a fixed numerical kernel configuration; as with normal batched LLM serving, changing reduction shapes/order can alter low-order floating-point bits and therefore near-tie greedy continuations.

## Status

The standalone research engine is not yet a serving replacement for vLLM or SGLang. The active production path is the vLLM plugin above, which inherits vLLM serving, batching, kernel, and deployment infrastructure while adding quantumInfer proposers. The standalone engine remains the exactness/reference and kernel research implementation.
