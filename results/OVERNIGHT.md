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
