# quantumInfer GLM-5.3 benchmark notes

## Quantum-inspired execution model

This is a classical accelerator inspired by quantum measurement, not a quantum-hardware simulator. Target-model logits are treated as measurement amplitudes/scores; a deterministic Gumbel measurement record converts them into reproducible token outcomes. MTP heads, suffix chains, and echo only propose branches. The target model performs the authoritative measurement at every accepted prefix, so speculative execution changes latency but not the model distribution under a fixed numerical kernel configuration.

## Measured quantumInfer results

All quantumInfer numbers are target-measured decode results: proposals only affect speed, while every emitted token is measured by the target model at its own prefix. Measurements use the FP8 checkpoint on Modal, 8x NVIDIA B300, tensor parallelism plus expert relayout, CUDA graph replay, greedy decoding, and 128-256 generated tokens. They are single-user research-engine numbers, not continuous-batching serving numbers.

| configuration | code tok/s | code tokens/pass | chat tok/s | chat tokens/pass |
|---|---:|---:|---:|---:|
| initial integrated baseline, 8x B200, D3/C8 | 95.7 | 4.72 | 69.8 | 3.45 |
| first optimized, 8x B200, D3/C8 | 87.3 | 2.93 | 98.9 | 3.31 |
| optimized, 8x B300, D3/C8 | 113.4 | 3.40 | 108.4 | 3.27 |
| tuned/wide tree sweep, 8x B300, D3/C32 | 169.2 | 6.10 | 103.5 | 3.76 |
| tuned/echo sweep, 8x B300, D3/C16/E8/EW3 | 151.6 | 5.57 | 99.1 | 3.66 |
| bounded online tree before rank-consistency fix, 8x B300 | 78.9 | 2.93 | 88.6 | 3.31 |
| fixed bounded online tree, 8x B300, adaptive C8/C32 + echo/no-echo | 139.2 | 5.20 | 91.1 | 3.36 |
| final repeated, 8x B300, D3/C32, fused router | 144.6 | 5.20 | 94.2 | 3.40 |
| repeat-loop case, 8x B300, D3/C32/W3 | 265.4 | 9.81 | 95.9 | 3.59 |

The final authoritative repeated benchmark is `res_glm_final_c32_b300.json`: code 144.6 tok/s at 5.20 target-verified tokens/pass; chat 94.2 tok/s at 3.40 tokens/pass; zero runtime errors over three timed repetitions per case.

### Direct-decode control and shape search

A same-model control with no speculative rows ran at 53.9 tok/s code and 53.7 tok/s chat on 8x B300. In the final shape-search job, D3/C32 ran 93.2/104.8 tok/s, D3/C48 86.3/100.2, and hybrid echo variants were slower (78.9-88.6 code, 77.3-82.8 chat). These shape-search numbers are 128-token single-pass sweep measurements and are not directly comparable to the authoritative 256-token repeated benchmark above.

### Non-degenerate long-context text controls

512-token continuation prompts, 256 generated tokens, D3/C32/W1:

| prompt source | tok/s | target-verified tokens/pass | tail periodicity |
|---|---:|---:|---:|
| WikiText | 91.1 | 3.40 | 0.04 |
| Shakespeare | 68.1 | 2.52 | 0.04 |
| WikiText, W3 | 88.6 | 3.45 | n/a |
| Shakespeare, W3 | 73.5 | 2.83 | n/a |

### Repeat-loop caveat

The D3/C32/W3 code result is real target-model decode but not representative general throughput: the greedy output enters a perfect periodic token loop, which suffix/MTP branching is exceptionally good at verifying. Its chat result is non-degenerate. The benchmark harness now reports `tail_periodicity` for every saved stream so repeat-loop artefacts are explicit rather than hidden.

### Plain-decode and static-batch controls

The matched no-speculation single-user control is 50.3 tok/s on WikiText and 50.2 tok/s on Shakespeare, so D3/C32/W1 is 1.81x/1.36x faster on those non-degenerate controls; W3 is 1.76x/1.46x. Static exact-sampling batch decode (random 32-token prompts, 128 generated tokens, no continuous batching) reaches 175-176 aggregate tok/s at B4, 305-308 at B8, and 530-531 at B16 across the 8-GPU node.


### Fused-candidate multi-shape comparison (2026-11-28 evening)

One checkpoint load, 8x B300, exact greedy decode, low tail periodicity in every stream:

| configuration | code tok/s | chat tok/s | interpretation |
|---|---:|---:|---|
| D3/C32/W1 | 148.3 (5.20 tok/pass) | 96.6 (3.40) | long suffix chain wins repetitive code |
| D4/C8/W3 + 65,536-token draft vocab | 106.3 (3.36) | 116.7 (3.70) | wider/deeper MTP wins chat and cuts pass cost |
| same + in-graph echo E2 | 103.9 (3.31) | 115.1 (3.70) | echo costs only ~0.4 ms/pass after graph capture, but adds no greedy acceptance here |

The important discovery is that no single fixed tree is globally best: code wants long suffix chains, chat wants wider/deeper MTP branching. This is exactly the regime the online tree rule is meant to exploit. In-graph echo reduced the marginal echo cost from host-visible enough to erase its acceptance gain (73.2 vs 77.7 tok/s T=1 chat) to roughly 0.4 ms/pass.

## Cross-round research discoveries

These are broader quantum-inspired inference findings that motivated the GLM design; they were measured primarily on Qwen3-0.6B/8B unless explicitly marked GLM-5.3:

- Deterministic Gumbel coupling through the measurement record came within 3-6% of the optimal coupling for tested proposers. In other words, rejection sampling or another exact verifier could not materially beat the record verifier using the same proposer.
- Exact T=1 speculation has a measured ceiling: on unpredictable text, no untrained proposer reached even 3.2x the weight-read roofline. Full-size quantized copies propose well but cost too much; small drafters are cheap but agree too little.
- Exact weights have an information floor: measured bf16 weight entropy was about 10.46-10.50 bits/weight, and exact low-rank or context coding did not break that floor. A separate engine nevertheless stored only a lossless ~12-bit form and decoded it directly into tensor-core fragments without materializing bf16 weights.
- Energy did not follow FLOPs. Speculative engines sometimes executed 1.7-4.8x more FLOPs per emitted token yet used fewer joules, because energy tracked weight reads and elapsed time more closely than arithmetic count.
- Exact KV state had a measured lossless floor around 66-69% of bf16 bytes; recompute and lossy-proposal routes did not yield a 10x exact-memory win for 128-token turns.
- A research cold-start engine for Qwen3-8B reached first token in 1.46s median from an empty container using a static CUDA binary and streamed lossless weights, versus 28.9s for the fastest measured vLLM cold-start configuration. That design is not yet ported to GLM-5.3.
- On the same Modal GLM-5.3 checkpoint volume, the custom parallel loader initialized the multi-shape quantumInfer benchmark in 128.7s, while vLLM 0.34.0 reported 873.0s just to load weights (before warmup): about 6.8x faster cold weight loading for quantumInfer.
- On GLM-5.3 itself, verify-pass cost is nearly flat for modest tree widths but not free at 32+ rows: workload-dependent tree shape selection matters more than simply maximizing speculative width.

## Direct vLLM competitor measurement

Same GLM-5.3 checkpoint, same Modal volume, same 8x NVIDIA B300 node shape, same code/chat single-user harness, vLLM 0.34.0 with TP8, MTP5 speculative decoding, and FP8 KV cache (the published vLLM recipe configuration; FP8 KV is lossy and favors vLLM):

| engine | code tok/s | chat tok/s | notes |
|---|---:|---:|---|
| quantumInfer best fixed/code shape | 148.3 | 96.6 | D3/C32, exact target-measured greedy |
| quantumInfer best chat shape | 106.3 | 116.7 | D4/C8/W3 + truncated draft vocab |
| vLLM 0.34.0 MTP5 FP8-KV | 525.5 | 344.1 | direct measurement, same harness |

Shape-specialized quantumInfer ratios against direct vLLM: 0.28x on code and 0.34x on chat. The fixed D3/C32 shape alone is 0.28x vLLM on code and 0.28x on chat. These are single-user research/decode numbers, not production continuous-batching throughput.

The decisive comparison is acceptance versus pass cost. quantumInfer matches or slightly exceeds vLLM's measured target-verified acceptance (5.20 versus 5.10 tokens/pass on code; 3.70 versus 3.47 on chat with the best chat shape), but vLLM executes a pass in roughly 9.7-10.1ms versus roughly 31.7-35.2ms for the research engine. In other words, acceptance is no longer the bottleneck; production kernel, collective, and runtime efficiency is. The highest-value follow-up is therefore to port the measurement-record tree proposers onto a vLLM-class optimized runtime rather than to widen the speculative tree blindly.

### Full-scale Jacobi T=1 result

D3/C16/W1 exact T=1 chat on 8x B300: J8 measured 87.7 tok/s at 2.87 tokens/pass versus the same-shape no-Jacobi control at 77.7 tok/s and 2.50 tokens/pass. Speed ratio 1.13x. Artifacts: `res_glm_t1_j8_b300.json` and `res_glm_t1_e0_b300.json`.

## External competitor reference points

These are published serving measurements, not controlled same-harness comparisons:

- [InferenceX/SemiAnalysis GLM-5.3 on B200](https://inferencex.semianalysis.com/run/glm-5-3-on-b200), real-hardware AgentX concurrency sweep, 2026-10-22 to 2026-11-06:

| per-user interactivity target | aggregate tokens/s/GPU | best engine/precision |
|---:|---:|---|
| 50 tok/s | 13,575 | SGLang FP8 |
| 75 tok/s | 18,177 | Dynamo SGLang FP4 |
| 100 tok/s | 17,724 | Dynamo SGLang FP4 |
| 150 tok/s | 13,021 | Dynamo SGLang FP4 |
| 200 tok/s | 9,876 | Dynamo SGLang FP4 |

Peak measured throughput across all their configurations is 19,950 tokens/s/GPU. These are aggregate high-concurrency serving totals, so they are not numerically comparable to quantumInfer's single-user tok/s; the useful comparison is that quantumInfer's single-user decode speed is already in the 100-150 tok/s interactivity range, while its aggregate batching throughput is far below production serving systems.
- NVIDIA Dynamo GLM-5.3-Flash synthetic speculative benchmark: simulated acceptance length 2.5657; SGLang aggregated B200 reports 579.1 system output tok/s/GPU and 50.7 user output tok/s P50 at concurrency 56; GB200 disaggregated reports 619.7 system output tok/s/GPU and 80.1 user output tok/s P50 at concurrency 128.

These competitor numbers are high-concurrency serving totals, often FP4 or simulated-acceptance configurations. quantumInfer's current numbers are exact FP8 single-user decode across an 8-GPU node. Therefore quantumInfer should not yet be claimed as a serving-throughput winner; its current advantage is speculative-tree depth/acceptance research and exactness, while vLLM/SGLang/Dynamo remain far ahead as production serving systems.

## Integration audit

Integrated into the active GLM-5.3 path:

1. Target-exact speculative verification and the deterministic 23-bit Gumbel measurement record, including the alias-free sequence/position record id.
2. CUDA-graph replay of the whole speculative tree pass, including target measurement, MTP draft propagation, and acceptance-dependent extraction.
3. GLM multi-token prediction heads, sibling branching, and vocabulary-truncated draft projection with the tensor-parallel row-order fix.
4. Whole-context suffix chains with loop extrapolation, plus the new in-graph tensor-history suffix scan.
5. Amplitude-echo proposals, fused Triton Gumbel top-k candidate generation, and the new in-graph echo path.
6. Adaptive online tree selection over depth, sibling width, suffix length, and echo width, with shape-switch state handoff.
7. FP8 block-dequantized tensor-core GEMM, split-K FP8 GEMM, and exact scale-per-block dequantization semantics.
8. Capacity-free grouped MoE dispatch/align, parallel expert GEMM, fused weighted expert combine, and fused scaled-sigmoid routing.
9. Mixed MLA attention fusion, TP/EP expert relayout, vocab-sharded LM head with gathered logits, and symmetric-memory one-shot allreduce.
10. Static exact-sampling batching measurements through the same measurement record.

Evaluated but not enabled by default:

- Echo is exact and now nearly free structurally, but full-scale measurements remain slightly negative in the current GLM shape: T=1 host echo 73.2 tok/s versus 77.7 without echo; in-graph greedy echo 103.9/115.1 versus 106.3/116.7 without echo. It stays optional rather than being hidden overhead.
- Wider MTP branching is workload-dependent: W3 is the best chat shape measured, while long suffix chains are better for repetitive code/text.
- The 265 tok/s repeat-loop result is a real target-model stream but is excluded from headline claims because GLM entered a perfect periodic loop.

Not yet ported to GLM-5.3:

- Jacobi fixed-point chains are present in the core engine and exposed in both fixed and online GLM benchmark harnesses. Tiny-random GLM exactness validation passes at greedy and T=1, including same-shape online-tree switching; in that smoke test J6 raised T=1 acceptance from 2.17 to 3.90 tokens/pass while preserving the exact output stream. Full-scale GLM T=1 measurement is the remaining validation step. Earlier 8B evidence showed roughly +10-12% at exact T=1 but little or no greedy gain. Trajectory n-gram pools remain a follow-up because whole-context suffix chains already cover much of the same greedy-text structure.
- Many-worlds shared-prompt batching and Collapse-style dynamic batch removal. They are serving/workload machinery rather than single-user decode innovations.
- Dedicated-stream symmetric-memory allreduce. The multi-stream warning remains unresolved, and the unvalidated experiment was deliberately reverted rather than integrated.

## Key innovations integrated

1. Target-exact tree verification: every emitted token is the target model measurement at its own prefix.
2. Multi-token prediction plus whole-context suffix chains in one CUDA-graph captured verification tree.
3. Wide 32+ row speculative trees enabled by replacing 32-bit ancestor masks with 64-bit masks.
4. Amplitude echo: target logits from the prior pass are re-measured under future deterministic record fields to create free proposals. Echo candidate extraction is now fused and captured in the CUDA graph instead of running as eager host-side full-vocab Gumbel arithmetic.
5. In-graph whole-context suffix drafting: the suffix n-gram lookup scans a compact token-history tensor inside the same CUDA graph. Tiny-model validation produces exactly the same greedy/T=1 streams and identical acceptance as the host-dictionary implementation.
6. Bounded OnlineTree adaptation over suffix/echo/MTP shapes, with measured per-shape graph cost and SPMD rank-consensus shape selection.
7. Parallel expert dispatch/align: exact CUDA-graph-safe expert sorting in about 8-12 us even for wide trees.
8. Split-K block-FP8 dense GEMMs with row-width-aware tile tuning and fused reduction.
9. Grouped block-FP8 MoE expert GEMMs plus fused routed-weight expert combine.
10. Mixed-format MLA projection fusion across FP8 row-concatenated q/kv/indexer projections.
11. NVSHMEM symmetric-memory one-shot tensor-parallel allreduce, about 10-11 us versus 23-40 us NCCL in decode-shaped microbenchmarks.

## Surprising discoveries

- Long suffix chains are extremely strong on repetitive code: D3/C32 reached 6.10 exact target-verified tokens/pass and 169 tok/s in the sweep.
- The same long suffix chain hurts chat because speculative row cost rises faster than acceptance; adaptivity is necessary in general.
- Echo helps code but is not universally positive once its extra rows and host fill cost are included.
- The first online rule was terrible because SPMD ranks could choose different shapes; after forcing rank-zero shape consensus it reached 139.2/91.1 tok/s, close to but still behind the best fixed shape. Distributed control-plane consistency was a hidden performance bug.
- CUDA-graph timing exposed operations that look cheap eagerly but dominate captured decode: dispatch alignment, reduction glue, and collective latency.
- Tiny reduction-order differences across tree widths can flip near-tie greedy tokens and lead to numerically valid but different token trajectories; speculative acceptance comparisons are therefore partly chaotic, not a clean scalar model property.
- The wide-tree blocker was a hidden 31-row ancestor bitmask limit, not a model-quality or speculative-decoding limit.
