# CPU-simulated architecture benchmark
**Not hardware evidence.** Cost assumptions: target pass 10ms, MTP step 1.2ms, memory scan 0.45ms, branch node 0.08ms. Exact means emitted tokens equal direct target measurements.
| perturb period | configuration | tokens/pass | simulated tokens/ms | exact |
|---:|---|---:|---:|---|
| 29 | zero-draft serial | 9.366 | 0.8963 | True |
| 29 | zero-draft superposed | 9.366 | 0.9366 | True |
| 29 | MTP+memory serial | 7.111 | 0.5534 | True |
| 29 | MTP+memory superposed | 7.111 | 0.5735 | True |
| 29 | parallel-universe tree | 3.840 | 0.3664 | True |
| 7 | zero-draft serial | 6.857 | 0.6562 | True |
| 7 | zero-draft superposed | 6.857 | 0.6857 | True |
| 7 | MTP+memory serial | 6.857 | 0.5336 | True |
| 7 | MTP+memory superposed | 6.857 | 0.5530 | True |
| 7 | parallel-universe tree | 3.491 | 0.3331 | True |
| 3 | zero-draft serial | 2.977 | 0.2849 | True |
| 3 | zero-draft superposed | 2.977 | 0.2977 | True |
| 3 | MTP+memory serial | 2.977 | 0.2317 | True |
| 3 | MTP+memory superposed | 2.977 | 0.2401 | True |
| 3 | parallel-universe tree | 3.000 | 0.2863 | True |

Key simulated findings:

- Superposed memory improves zero-draft simulated throughput by about 4.5% and MTP+memory by about 3.6-4.0% by removing the 0.45ms scan from the critical path.
- Zero-draft wins in highly periodic worlds because it avoids all draft-model cost; this is exactly the regime the bypass gate is meant to detect.
- The current shallow depth-3/root-width-2 parallel-universe shape is not cost-competitive in this toy cost model. That does not invalidate branching; it shows node budget/depth must be optimized and branching should be reserved for high-uncertainty contexts rather than periodic memory-dominated contexts.
- Every configuration preserved exact target-measurement streams in the simulation.
