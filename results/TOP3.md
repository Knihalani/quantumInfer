# Top-three frontier execution status — 2026-11-29

This note covers the direct execution of the three highest-ceiling inference ideas. GPU validation is still blocked by Modal workspace `ac-I1QAEvG8Z6CWP1VhldNpGi` exceeding its spend limit; everything below that can be validated locally has been validated locally.

## 1. Parallel-universe speculative execution

Implemented in `vllm_plugin/quantum_infer_vllm/universe.py`:

- static branching-tree topology construction (`branching_topology`);
- ranked candidate placement (`populate_tree_tokens`);
- absolute tree positions and ancestor-only attention masks (`tree_positions`, `ancestor_mask`, `root_paths`);
- exact measurement-collapse semantics (`collapse_measurements`);
- batched Triton collapse kernel scaffold (`collapse_measurements_triton`);
- node-budget topology optimization (`optimize_branching_topology`);
- online ranked-coverage estimation (`UniverseCoverageEstimator`).

Validation: 7 CPU tests pass in `vllm_plugin/tests/test_universe.py`. The tests prove that if one root universe is wrong and another is correct, collapse follows the correct universe and emits exactly the target measurement stream plus the correct bonus token.

Integration boundary: vLLM 0.34 currently verifies linear chains only. Full production parallel universes require tree attention metadata/masks plus scheduler/model-runner support for shared-prefix branch rows. The implemented module is the exact planner/collapse substrate for that integration; it does not pretend that linear-chain vLLM already has tree attention.

## 2. Zero-draft measurement-memory bypass

Implemented in both `quantum` and experimental `quantumd` paths in `vllm_plugin/quantum_infer_vllm/spec.py`:

- double-buffered pinned CPU gates published asynchronously from GPU confidence state;
- no `.item()` or host synchronization on current GPU results;
- all-or-nothing batch bypass because rows share one draft-model launch;
- bypass chains combine suffix memory with retrospective measurement/Jacobi memory;
- Jacobi memory can replace any suffix position when its posterior confidence is higher;
- absorbing memory-universe semantics: once a request enters bypass, it remains memory-only until completion.

The absorbing rule is deliberate. Skipping an MTP/DSpark draft step also skips draft-state/KV catch-up for committed tokens. Re-entering the draft model later could use a stale draft-state trajectory. Output exactness would still be protected by target verification, but draft quality would be corrupted. The absorbing design makes the experiment a true zero-draft universe rather than a partial and silently degraded acceleration.

## 3. Superposed verify/draft pipeline execution

Implemented the production-feasible portion without forked vLLM core changes:

- suffix/measurement-memory scan runs on a separate CUDA stream;
- the memory stream waits on already-queued target/postprocess work, then executes concurrently with MTP/DSpark drafting;
- the main stream joins the memory stream only before chain mixing;
- implemented in both `quantum` and `quantumd`;
- `memory_stream`/`QUANTUM_MEMORY_STREAM` controls it, default enabled.

True target-overlapped drafting is architecturally impossible in the unmodified vLLM speculator contract: target-dependent draft prefill consumes the current target hidden states, so it cannot correctly begin before those hidden states exist. The side-stream implementation overlaps every memory proposal component that is independent of draft activations. Deeper overlap requires a vLLM-core pipeline split or speculative/dirty draft-state catch-up design.

## Validation performed locally

- `python3 -m py_compile` passes for the production plugin and benchmark-copy speculator.
- `pytest vllm_plugin/tests/test_universe.py`: 7 passed.
- No GPU benchmark has run after these changes because Modal spend remains blocked.


## CPU-emulated GPU behavioral validation

`quantum_infer_vllm.cpu_simulation` now emulates exact target measurement streams, memory-only verification, MTP+memory execution, stream-overlap cost accounting, and branching-universe collapse on CPU. It is a control-flow/cost model, not a substitute for CUDA benchmarking.

Current validation: 10/10 tests pass (`test_universe.py` plus `test_cpu_simulation.py`). The emulated zero-draft, MTP-memory, and branching outputs exactly match direct target-measurement baselines. In the cost model, moving memory scanning off the critical path reduces simulated zero-draft pass time from 10.45ms to 10.0ms and MTP+memory pass time from 12.85ms to 12.4ms under the default cost assumptions; those are architecture-validating numbers, not hardware benchmark claims.

## Armed GPU comparison

When the spend limit is raised, the first matrix should be:

```bash
cd research/quantum-llm/gpu/exp_p27_scale
P27_GPU=B300:8 modal run modal_comp.py::matrix \
  --specs quantum2:12,quantum2ms0:12,quantum2mb:12,quantumd:12,quantumdms0:12,quantumdmb:12,dsparka:8,mtpa:8 \
  --plan '{"single":["code","chat"],"reps":1}' \
  --opts '{"max_len":4096,"max_seqs":8}' \
  --tag top3
```

Interpretation:

- `quantum2` vs `quantum2ms0`: side-stream memory/draft overlap effect.
- `quantum2mb`: zero-draft MTP bypass.
- `quantumd` vs `quantumdms0`: overlap effect in the DSpark hybrid.
- `quantumdmb`: zero-draft DSpark bypass.
- `dsparka` and `mtpa`: strongest known vLLM-runtime controls.

## Exactness invariant

None of these mechanisms emits a draft token directly. Branches, memory, prefetching, and bypasses only decide which tokens are tested. Every emitted token remains a target-model measurement at its committed prefix within the serving numerical configuration.

## Follow-on low-level hardening and innovation (29 Nov evening)

Implemented and pushed after the initial top-three prototypes:

- Corrected suffix-fusion placement so fusion happens only after draft and suffix chains exist; added source-integrity regression tests.
- Fused bypass-gate confidence/survival computation into the suffix tail kernel.
- Fused zero-draft Jacobi/measurement-memory replacement for both quantum and quantumd paths.
- Fixed Jacobi statistics ordering in zero-draft mode so verification statistics describe the just-collapsed chain rather than the next proposal.
- Added measurement-probe waveform control (`QUANTUM_PROBE_PERIOD`, `QUANTUM_PROBE_WIDTH`, `QUANTUM_PROBE_CONFIDENCE`) to periodically admit deep measurement probes and attack the dead-tail horizon problem.
- Integrated the contextual measurement field into zero-draft execution: cross-request target measurements can now propose tokens even when no draft model runs.
- Added runner-up resonance branch memory: low-margin target measurements can collapse to the runner-up when an independent suffix/draft proposal agrees with it (`QUANTUM_BRANCH_MEMORY=1`).
- Added a fused Triton top-2/margin measurement-capture kernel, replacing separate argmax/topk/index-copy hot-path operations when branch or amplitude memory is active.
- Fixed branch-memory epoch isolation: runner-up tokens and margins are cleared with the measurement epoch.
- Fixed memory publication when the fused tail is empty and memory-stream device references.
- CPU/Triton-interpreter validation: 13/13 tests pass, including fused memory, suffix confidence/gates, measurement-field behavior, exact CPU simulations, capture top-2 correctness, and fusion-placement integrity.
- Published NPM `quantuminfer@0.2.3` containing these changes.

These remain implementation/CPU-validated innovations, not new hardware benchmark claims. Real CUDA validation is still blocked by the Modal workspace spend limit.

## Persistent parallel-universe measurement rings — 29 Nov post-release

Added a production-fused absolute-position measurement ring. Unlike the original one-epoch chain-local memory, ring entries survive multiple accepted jumps, so probe waveforms can measure deep futures before the committed stream reaches them. Each entry carries the exact two-token causal context that produced it; replay selects only matching contexts, and a reversion-only causal cascade removes downstream measurements invalidated by upstream branch collapse.

The ring is associative: four parallel causal universes per absolute position by default, with same-universe replacement, empty-way insertion, and hash eviction. CPU/Triton-interpreter tests cover absolute-position survival, stochastic seeded capture, causal-context gating, cascade reversion, and parallel-universe selection. Full suite: 32/32 passing. This is exactness-preserving because all replayed tokens remain proposals verified by the target model.

Also corrected measurement capture for nonzero temperature: it now reproduces vLLM's seeded Murmur3/Gumbel measurement stream rather than incorrectly storing deterministic argmax measurements, and enlarged the fused capture scan block to 8192 vocabulary lanes.

Measurement capture now runs on a side CUDA stream overlapped with rejection sampling, with an event dependency only when the next proposal consumes the measurement rings. NPM `quantuminfer@0.2.5` / plugin `0.3.2` contain the associative ring, causal cascade, stochastic capture, and overlapped capture work.
