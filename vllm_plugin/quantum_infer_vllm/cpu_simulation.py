"""CPU behavioral simulator for quantum speculative execution.

This is not a throughput benchmark. It emulates the exact speculative-decoding
control flow and GPU cost accounting closely enough to test correctness and
compare design tradeoffs when CUDA hardware is unavailable.
"""
from dataclasses import dataclass
import torch

from .universe import branching_topology, collapse_measurements, populate_tree_tokens


@dataclass
class CostModel:
    target_pass_ms: float = 10.0
    mtp_step_ms: float = 1.2
    dspark_pass_ms: float = 1.8
    memory_scan_ms: float = 0.45
    branch_node_ms: float = 0.08


class PeriodicTarget:
    """Deterministic target whose greedy stream is periodic with perturbations."""

    def __init__(self, period=(11, 12, 13, 14, 15, 16, 17), perturb_every=29):
        self.period = period
        self.perturb_every = perturb_every

    def token(self, pos: int) -> int:
        tok = self.period[pos % len(self.period)]
        if pos and pos % self.perturb_every == 0:
            tok += 100
        return int(tok)


def exact_baseline(target: PeriodicTarget, start: int, steps: int) -> list[int]:
    return [target.token(start + i) for i in range(steps)]


def simulate_linear_memory(target, start=0, steps=128, k=12, cost=CostModel(), overlap=False):
    """Zero-draft memory chain on a mostly periodic stream."""
    pos = start
    emitted = []
    passes = 0
    ms = 0.0
    while len(emitted) < steps:
        drafts = [target.token(pos + i) if (pos + i) % target.perturb_every else -1 for i in range(k)]
        measurements = [target.token(pos + i) for i in range(k + 1)]
        accepted = 0
        while accepted < k and drafts[accepted] == measurements[accepted]:
            accepted += 1
        emitted.extend(measurements[: accepted + 1])
        pos += accepted + 1
        passes += 1
        mem_cost = cost.memory_scan_ms if not overlap else 0.0
        ms += cost.target_pass_ms + mem_cost
    return {"emitted": emitted[:steps], "passes": passes, "ms": ms, "tok_per_pass": steps / passes, "tok_per_ms": steps / ms}


def simulate_mtp(target, start=0, steps=128, k=12, mtp_len=2, cost=CostModel(), memory_tail=True, overlap=False):
    """MTP prefix plus optional memory tail. MTP is accurate early, weak late."""
    pos = start
    emitted = []
    passes = 0
    ms = 0.0
    while len(emitted) < steps:
        drafts = []
        for i in range(k):
            correct = target.token(pos + i)
            if i < mtp_len:
                # Model drafts are strong near the prefix but not perfect.
                tok = correct if (pos + i) % 7 else correct + 1
            elif memory_tail:
                tok = correct if (pos + i) % target.perturb_every else -1
            else:
                tok = correct + 1
            drafts.append(tok)
        measurements = [target.token(pos + i) for i in range(k + 1)]
        accepted = 0
        while accepted < k and drafts[accepted] == measurements[accepted]:
            accepted += 1
        emitted.extend(measurements[: accepted + 1])
        pos += accepted + 1
        passes += 1
        mem = cost.memory_scan_ms if memory_tail and not overlap else 0.0
        ms += cost.target_pass_ms + mtp_len * cost.mtp_step_ms + mem
    return {"emitted": emitted[:steps], "passes": passes, "ms": ms, "tok_per_pass": steps / passes, "tok_per_ms": steps / ms}


def simulate_branching(target, start=0, steps=128, depth=3, width=2, node_budget=6, cost=CostModel()):
    """Exact parallel-universe execution with rank-2 alternatives at the root."""
    topo = branching_topology(depth=depth, width=width, branch_depths=(1,))
    assert topo.num_nodes <= node_budget
    pos = start
    emitted = []
    passes = 0
    ms = 0.0
    while len(emitted) < steps:
        candidates = torch.full((depth, width), -1, dtype=torch.int64)
        measurements = [target.token(pos)]
        for node in range(topo.num_nodes):
            measurements.append(target.token(pos + int(topo.depths[node])))
        # Primary universe follows exact periodicity. Alternative universe handles
        # perturbations by offering the true token as rank 2 at depth 1.
        for d in range(depth):
            candidates[d, 0] = target.period[(pos + d) % len(target.period)]
            candidates[d, 1] = target.token(pos + d)
        drafts = populate_tree_tokens(topo, candidates)
        meas = torch.tensor(measurements, dtype=torch.int64)
        out, accepted = collapse_measurements(topo, drafts, meas)
        emitted.extend(out)
        pos += len(out)
        passes += 1
        ms += cost.target_pass_ms + topo.num_nodes * cost.branch_node_ms
    return {"emitted": emitted[:steps], "passes": passes, "ms": ms, "tok_per_pass": steps / passes, "tok_per_ms": steps / ms}
