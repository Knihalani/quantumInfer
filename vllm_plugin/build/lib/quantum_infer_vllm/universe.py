"""Parallel-universe speculative tree primitives.

These primitives implement the exact collapse semantics needed by tree/branch
speculation independently of any serving-stack integration. A production backend
must provide tree attention and target measurements at every universe node; this
module owns the branch topology and exact measurement-collapse logic.
"""
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class TreeTopology:
    """A static speculative universe forest for one request.

    parents[i] is the parent node index, or -1 when node i branches directly
    from the committed root. depths[i] is one plus the parent's depth.
    """

    parents: torch.Tensor
    depths: torch.Tensor
    ranks: torch.Tensor | None = None

    @property
    def num_nodes(self) -> int:
        return int(self.parents.numel())


def chain_topology(depth: int, device=None) -> TreeTopology:
    parents = torch.arange(depth, device=device, dtype=torch.int32) - 1
    depths = torch.arange(1, depth + 1, device=device, dtype=torch.int32)
    return TreeTopology(parents=parents, depths=depths,
                        ranks=torch.zeros_like(parents))


def branching_topology(depth: int, width: int, branch_depths=(1,), device=None) -> TreeTopology:
    """Build a deterministic width-limited tree.

    Every depth listed in branch_depths has up to width siblings. Other depths
    are chains below each surviving branch. This is the canonical production
    shape: wide near the root where uncertainty is highest, narrow deeper where
    measurement cost dominates.
    """
    if depth < 1 or width < 1:
        raise ValueError("depth and width must be positive")
    branch_depths = tuple(sorted(set(int(x) for x in branch_depths if 0 < int(x) < depth)))
    parents: list[int] = []
    depths: list[int] = []
    ranks: list[int] = []
    # Each frontier entry is (depth, parent_index, lane). Lanes become shared
    # chain continuations after the branching depths.
    frontier = [(-1, -1, 0)]
    for d in range(1, depth + 1):
        new_frontier = []
        for _, parent, lane in frontier:
            replicas = width if d in branch_depths else 1
            for r in range(replicas):
                idx = len(parents)
                parents.append(parent)
                depths.append(d)
                # At explicit branching depths r is the alternative-universe rank.
                # Along non-branching chain depths, propagate the lane modulo the
                # width so independent root branches may consume different ranked
                # continuation candidates rather than collapsing to one chain.
                ranks.append(r if d in branch_depths else lane % width)
                new_lane = lane * width + r if d in branch_depths else lane
                new_frontier.append((d, idx, new_lane))
        frontier = new_frontier
    return TreeTopology(
        parents=torch.tensor(parents, dtype=torch.int32, device=device),
        depths=torch.tensor(depths, dtype=torch.int32, device=device),
        ranks=torch.tensor(ranks, dtype=torch.int32, device=device),
    )


def populate_tree_tokens(topology: TreeTopology, candidate_tokens: torch.Tensor) -> torch.Tensor:
    """Place ranked per-depth candidate tokens into a topology.

    candidate_tokens is [max_depth, width]. Rank 0 is the primary chain; larger
    ranks are alternative universes. This is a lane-correlated approximation:
    exact production drafting must still score every node conditioned on its own
    root path, but this layout is sufficient for static-shape simulation and for
    proposers whose candidate table is already path-agnostic.
    """
    if topology.ranks is None:
        raise ValueError("topology does not carry candidate ranks")
    cand = candidate_tokens.long()
    out = torch.full((topology.num_nodes,), -1, dtype=torch.int64, device=cand.device)
    depths = topology.depths.to(cand.device).long()
    ranks = topology.ranks.to(cand.device).long()
    valid = ((depths >= 1) & (depths <= cand.shape[0])
             & (ranks >= 0) & (ranks < cand.shape[1]))
    if not bool(valid.all()):
        raise ValueError("topology exceeds candidate tensor shape")
    return cand[depths - 1, ranks]


def collapse_measurements(
    topology: TreeTopology,
    draft_tokens: torch.Tensor,
    measurement_tokens: torch.Tensor,
    max_steps: int | None = None,
) -> tuple[list[int], int]:
    """Collapse parallel universes into one exact emitted path.

    Args:
        topology: Static tree topology.
        draft_tokens: int token id per tree node, shape [num_nodes].
        measurement_tokens: exact target measurement at the root followed by
            one measurement per tree node, shape [num_nodes + 1]. For greedy
            decoding these are target argmax tokens; for sampled decoding they
            are target samples measured at the exact corresponding prefix.
        max_steps: optional emitted-token cap.

    Returns:
        (emitted token ids, accepted draft-token count). The emitted stream is
        exact because every emitted token is the target measurement at its own
        committed prefix; tree membership only controls how far the exact
        measurement path can advance within one parallel pass.
    """
    if topology.num_nodes == 0:
        return ([int(measurement_tokens[0])], 0)
    draft_tokens = draft_tokens.reshape(-1)
    measurement_tokens = measurement_tokens.reshape(-1)
    if draft_tokens.numel() != topology.num_nodes:
        raise ValueError("draft token count does not match topology")
    if measurement_tokens.numel() != topology.num_nodes + 1:
        raise ValueError("need root measurement plus one measurement per node")
    max_steps = topology.num_nodes + 1 if max_steps is None else max_steps

    children: dict[int, list[int]] = {}
    for node, parent in enumerate(topology.parents.tolist()):
        children.setdefault(int(parent), []).append(node)

    emitted: list[int] = []
    accepted = 0
    current = -1
    # A node measurement at index current+1 is the target measurement after
    # consuming that node's token; the root measurement is index 0.
    measurement_index = 0
    while len(emitted) < max_steps:
        next_token = int(measurement_tokens[measurement_index])
        emitted.append(next_token)
        match = -1
        for child in children.get(current, []):
            if int(draft_tokens[child]) == next_token:
                match = child
                break
        if match < 0:
            break
        accepted += 1
        current = match
        measurement_index = match + 1
    return emitted, accepted


def linear_reference(measurement_tokens: torch.Tensor, steps: int) -> list[int]:
    """The no-speculation target measurement stream used by tests."""
    return [int(x) for x in measurement_tokens[:steps].reshape(-1).tolist()]


def survival_curve(acceptance_by_depth: torch.Tensor) -> torch.Tensor:
    """Conditional per-depth acceptance -> probability a chain reaches depth d."""
    acc = acceptance_by_depth.reshape(-1).clamp(0.0, 1.0).float()
    return torch.cat([torch.ones(1, device=acc.device), torch.cumprod(acc, dim=0)])


def expected_accepted_linear(acceptance_by_depth: torch.Tensor) -> float:
    """Expected accepted draft tokens in one linear chain."""
    surv = survival_curve(acceptance_by_depth)
    return float(surv[1:].sum().item())

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _collapse_measurements_kernel(
        parents_ptr,  # [N] int32, shared static topology
        drafts_ptr,  # [B,N] int64
        measurements_ptr,  # [B,N+1] int64
        out_tokens_ptr,  # [B,N+1] int64
        out_len_ptr,  # [B] int32
        out_acc_ptr,  # [B] int32
        N,
        MAX_NODES: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        active = N > 0
        current = tl.zeros((), tl.int32) - 1
        measurement_index = tl.zeros((), tl.int32)
        accepted = tl.zeros((), tl.int32)
        emitted = tl.zeros((), tl.int32)
        for step in tl.static_range(MAX_NODES + 1):
            tok = tl.load(
                measurements_ptr + b * (N + 1) + measurement_index,
                mask=active,
                other=0,
            )
            tl.store(out_tokens_ptr + b * (N + 1) + step, tok, mask=active)
            emitted += active.to(tl.int32)
            match = tl.zeros((), tl.int32) - 1
            for j in tl.static_range(MAX_NODES):
                parent = tl.load(parents_ptr + j, mask=j < N, other=-2)
                draft = tl.load(drafts_ptr + b * N + j, mask=(j < N) & active, other=-2)
                is_match = active & (j < N) & (parent == current) & (draft == tok) & (match < 0)
                match = tl.where(is_match, j, match)
            found = active & (match >= 0)
            accepted += found.to(tl.int32)
            current = tl.where(found, match, current)
            measurement_index = tl.where(found, match + 1, measurement_index)
            active = active & found
        tl.store(out_len_ptr + b, emitted)
        tl.store(out_acc_ptr + b, accepted)

    def collapse_measurements_triton(
        topology: TreeTopology,
        draft_tokens: torch.Tensor,
        measurement_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batched GPU collapse. Returns padded tokens, lengths, accepted counts."""
        if draft_tokens.dim() != 2 or measurement_tokens.dim() != 2:
            raise ValueError("drafts must be [B,N] and measurements [B,N+1]")
        B, N = draft_tokens.shape
        if measurement_tokens.shape != (B, N + 1):
            raise ValueError("measurement shape must be [B,N+1]")
        if N > 1024:
            raise ValueError("tree too large for static collapse kernel")
        out = torch.full((B, N + 1), -1, dtype=torch.int64, device=draft_tokens.device)
        out_len = torch.zeros((B,), dtype=torch.int32, device=draft_tokens.device)
        out_acc = torch.zeros((B,), dtype=torch.int32, device=draft_tokens.device)
        _collapse_measurements_kernel[(B,)](
            topology.parents.to(draft_tokens.device),
            draft_tokens,
            measurement_tokens,
            out,
            out_len,
            out_acc,
            N,
            MAX_NODES=triton.next_power_of_2(max(N, 1)),
            num_warps=1,
        )
        return out, out_len, out_acc
except Exception:  # pragma: no cover - Triton is optional for CPU-side tests.
    pass


def optimize_branching_topology(
    candidate_coverage: torch.Tensor,
    node_budget: int,
    max_width: int = 3,
) -> tuple[TreeTopology, float]:
    """Search small static trees for maximum expected accepted depth.

    candidate_coverage is [depth, width]: entry [d,r] is the probability that
    the exact target token at depth d+1 is among the first r+1 ranked candidate
    universes. The objective is the expected number of draft tokens accepted in
    one pass under the lane-correlated static-tree approximation. This planner
    is intentionally exactness-neutral: it changes only which universes are
    verified, never which tokens are emitted.
    """
    cov = candidate_coverage.float().clamp(0.0, 1.0)
    depth, width_dim = cov.shape
    max_width = min(max_width, width_dim)
    best: tuple[TreeTopology, float] | None = None
    # Width is treated as uniform across branching depths. The node budget is
    # small in production, so exhaustive subset search is cheap and deterministic.
    for use_depth in range(1, depth + 1):
        for width in range(1, max_width + 1):
            for mask in range(1 << use_depth):
                branch_depths = tuple(d + 1 for d in range(use_depth) if mask & (1 << d))
                topo = branching_topology(use_depth, width, branch_depths, device=cov.device)
                if topo.num_nodes > node_budget:
                    continue
                reach = 1.0
                expected = 0.0
                for d in range(use_depth):
                    w = width if (d + 1) in branch_depths else 1
                    reach *= float(cov[d, w - 1].item())
                    expected += reach
                # Prefer fewer nodes at exact ties: verification cost matters even when
                # the expected token objective is indistinguishable.
                if best is None or expected > best[1] + 1e-9 or (
                    abs(expected - best[1]) <= 1e-9 and topo.num_nodes < best[0].num_nodes
                ):
                    best = (topo, expected)
    if best is None:
        raise ValueError("node_budget cannot fit even a depth-1 chain")
    return best


def tree_positions(topology: TreeTopology, committed_len: int | torch.Tensor) -> torch.Tensor:
    """Absolute positions of tree nodes after a committed prefix length.

    If committed_len is scalar the result is [N]; if it is [B] the result is
    [B,N]. Position equality at a shared depth is deliberate: parallel
    universes occupy the same causal distance from the root, and only one can
    survive measurement collapse.
    """
    if torch.is_tensor(committed_len):
        return committed_len.reshape(-1, 1) + topology.depths.to(committed_len.device).reshape(1, -1)
    return topology.depths + int(committed_len)


def ancestor_mask(topology: TreeTopology) -> torch.Tensor:
    """Boolean [N,N] tree attention mask: mask[i,j] means node j is visible to i."""
    n = topology.num_nodes
    parents = topology.parents.cpu().tolist()
    visible = torch.zeros((n, n), dtype=torch.bool)
    for i in range(n):
        j = i
        while j >= 0:
            visible[i, j] = True
            if j == 0 and parents[j] < 0:
                break
            pj = parents[j]
            if pj < 0:
                break
            j = pj
    return visible


def root_paths(topology: TreeTopology) -> list[list[int]]:
    """Node-index paths from each depth-1 universe root through each node."""
    parents = topology.parents.cpu().tolist()
    paths: list[list[int]] = []
    for i in range(len(parents)):
        path = [i]
        p = parents[i]
        while p >= 0:
            path.append(p)
            p = parents[p]
        paths.append(list(reversed(path)))
    return paths


class UniverseCoverageEstimator:
    """Online empirical-Bayes estimator for ranked parallel-universe coverage.

    It learns P(target token is among the first r ranked candidates) per depth.
    The estimator is exactness-neutral because it only chooses verification
    geometry; the collapse still emits target measurements only.
    """

    def __init__(self, depth: int, width: int, prior_alpha: float = 4.0, device=None):
        self.depth = depth
        self.width = width
        self.prior_alpha = prior_alpha
        self.hits = torch.zeros((depth, width), dtype=torch.float32, device=device)
        self.trials = torch.zeros((depth,), dtype=torch.float32, device=device)

    def observe(self, depth_index: int, ranked_tokens, target_token: int) -> None:
        if not 0 <= depth_index < self.depth:
            raise ValueError("depth out of range")
        ranked = [int(x) for x in ranked_tokens[: self.width]]
        target = int(target_token)
        self.trials[depth_index] += 1
        for rank, token in enumerate(ranked):
            if token == target:
                self.hits[depth_index, rank:] += 1
                return

    def coverage(self) -> torch.Tensor:
        alpha = self.prior_alpha
        # Weakly decreasing rank prior: rank1 starts at 0.65, each additional
        # candidate contributes half the remaining uncertainty mass.
        pri = []
        for r in range(self.width):
            pri.append(min(0.99, 0.65 + (1.0 - 0.65) * (1.0 - 0.5 ** (r + 1))))
        prior = torch.tensor(pri, dtype=torch.float32, device=self.hits.device).unsqueeze(0)
        return (self.hits + prior * alpha) / (self.trials.unsqueeze(1) + alpha)

    def plan(self, node_budget: int, max_width: int | None = None) -> tuple[TreeTopology, float]:
        return optimize_branching_topology(
            self.coverage(), node_budget=node_budget, max_width=max_width or self.width
        )
