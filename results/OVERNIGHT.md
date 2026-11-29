# quantumInfer overnight production benchmark program

Status: in progress toward the 09:00 UTC deadline. This file is updated as validated results land.

## Reproduced fixed controls, GLM-5.3 on 8xB300, vLLM 0.34 runtime

| configuration | code tok/s | chat tok/s | code tokens/pass | chat tokens/pass | mean iteration time |
|---|---:|---:|---:|---:|---:|
| vLLM MTP5, fixed verification | 524.9 | 343.5 | 5.10 | 3.47 | 9.7-10.1 ms |
| vLLM MTP8, fixed verification | 504.3 | 345.4 | 6.17 | 4.10 | 11.9-12.2 ms |

Measurement method: cache reset before every run, greedy single-user decode, `(n-1)/(t(256 new)-t(1 new))`, first repetition discarded. MTP acceptance is already strong; making the chain longer without cost-aware verification is not a free win.

External production context: [InferenceX GLM-5.3 on B200](https://inferencex.semianalysis.com/run/glm-5-3-on-b200) reports high-concurrency serving frontiers rather than this single-user decode metric; SGLang FP8 sustains 13,575 tokens/s/GPU at 50 tokens/s/user, while Dynamo/SGLang FP4 leads several higher-interactivity points. quantumInfer's production program therefore tracks single-user speed, continuous batching, shared-prefix, long-context, TTFT/cold start, memory, and FP4/FP8 runtime variants separately.

## Active innovations under test

- Measurement-memory Jacobi fixed-point decoding: reuse target measurements already computed at speculative positions as the next fixed-point iterate.
- Online Jacobi bandit: per-position posterior acceptance confidence, updated only from causally observed positions.
- Empirical-Bayes suffix priors: exact match length gives a prior before online acceptance counts escape the cold-start trap.
- Coherent suffix overlap stitching: suffix memory may take over only at the first disagreement, so the stitch never splices tokens conditioned on two different futures.
- Amplitude-aware Jacobi confidence: target-logit margin modulates trust in fixed-point measurements.
- Production vLLM entry-point plugin with structured `speculator_options` and exact verifier semantics.

## First focused production results, 8xB300 GLM-5.3

| configuration | code tok/s | chat tok/s | code tokens/pass | chat tokens/pass |
|---|---:|---:|---:|---:|
| DSpark8 fixed | 499.9 | 374.8 | 5.35 | 3.86 |
| suffix8 adaptive | 376.2 | 318.3 | 3.19 | 2.83 |
| MTP5 adaptive | 486.5 | 318.6 | 5.08 | 3.47 |
| MTP8 adaptive | 563.2 | 307.0 | 6.40 | 3.67 |
| quantum2 K12 tail-memory | 448.7 | 379.8 | 6.00 | 4.98 |
| quantum2 confidence-switch | 226.2 | 195.6 | 2.92 | 2.53 |
| quantum2 unconditional stitch | 412.8 | 310.8 | 5.54 | 4.06 |

Key finding: quantum measurement memory is the first configuration tested that materially improves natural-chat acceptance, reaching 4.98 verified tokens/pass. Its current weakness is cost calibration, not acceptance quality. Per-position measurements show strong gains at positions 2-6 but positions 7-11 of a K12 chain are almost dead because a long accepted jump shifts them beyond the retrospective measurement horizon. The next optimization is truthful chain trimming/prior calibration rather than more blind depth.

## Production caveats discovered overnight

- Exact speculative verification means the proposer cannot intentionally change the sampled distribution. Greedy token streams can still diverge after near ties when verification batch shapes change reduction order in FP8/BF16 kernels; quantum2 matched the MTP control for 58/64 initial greedy code tokens and 31/64 chat tokens before diverging. Treat bitwise greedy continuation equality across different speculative shapes as a numerical reproducibility problem, not proof of semantic contamination.
- Adaptive verification is not automatically a win. MTP5 adaptive was slower than fixed MTP5, while MTP8 adaptive was much faster on code and slower on chat. Cost-aware use must be workload-dependent.
- The measurement-memory fixed point has a finite horizon: after a long accepted jump, deep positions leave the K+1 target-measurement window. Blindly extending chains therefore creates dead tail work; the production proposer must price horizon coverage honestly.
- NPM publication is live as `quantuminfer@0.2.0`. The Python plugin itself is installed from the public Git repository until a PyPI token is available.
