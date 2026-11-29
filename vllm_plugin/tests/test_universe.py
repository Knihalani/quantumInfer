import torch

from quantum_infer_vllm.universe import (
    branching_topology,
    chain_topology,
    collapse_measurements,
    expected_accepted_linear,
    optimize_branching_topology,
    populate_tree_tokens,
)


def test_linear_collapse_matches_measurement_stream():
    topo = chain_topology(4)
    drafts = torch.tensor([5, 6, 99, 99])
    measurements = torch.tensor([5, 6, 7, 8, 9])
    emitted, accepted = collapse_measurements(topo, drafts, measurements)
    assert emitted == [5, 6, 7]
    assert accepted == 2


def test_branching_universe_recovers_correct_root_branch():
    topo = branching_topology(depth=3, width=2, branch_depths=(1,))
    drafts = torch.tensor([42, 5, 100, 6, 102, 103])
    measurements = torch.tensor([5, 8, 6, 9, 9, 10, 11])
    emitted, accepted = collapse_measurements(topo, drafts, measurements)
    assert emitted == [5, 6, 9]
    assert accepted == 2


def test_ranked_candidate_population():
    topo = branching_topology(depth=3, width=2, branch_depths=(1,))
    candidates = torch.tensor([[42, 5], [100, 6], [102, 103]])
    tokens = populate_tree_tokens(topo, candidates)
    assert tokens.tolist() == [42, 5, 100, 6, 102, 103]


def test_topology_optimizer_respects_budget_and_improves_chain():
    coverage = torch.tensor([
        [0.55, 0.85, 0.95],
        [0.80, 0.90, 0.95],
        [0.82, 0.91, 0.96],
        [0.84, 0.92, 0.97],
    ])
    topo, score = optimize_branching_topology(coverage, node_budget=6, max_width=2)
    assert topo.num_nodes <= 6
    assert score > expected_accepted_linear(coverage[:, 0])


def test_topology_optimizer_minimum_budget():
    topo, _ = optimize_branching_topology(torch.full((4, 2), 0.8), node_budget=1)
    assert topo.num_nodes == 1


def test_tree_positions_and_ancestor_mask():
    from quantum_infer_vllm.universe import ancestor_mask, root_paths, tree_positions
    topo = branching_topology(depth=3, width=2, branch_depths=(1,))
    pos = tree_positions(topo, 100)
    assert pos.tolist()[:2] == [101, 101]
    mask = ancestor_mask(topo)
    # Correct root branch node 1 sees itself and its depth-2 child node 3 sees both.
    assert bool(mask[1, 1])
    assert bool(mask[3, 1])
    # Parallel wrong-root universe node 0 is not visible to the correct branch child.
    assert not bool(mask[3, 0])
    paths = root_paths(topo)
    assert paths[3] == [1, 3]


def test_universe_coverage_estimator_learns_and_plans():
    from quantum_infer_vllm.universe import UniverseCoverageEstimator
    est = UniverseCoverageEstimator(depth=3, width=2, prior_alpha=1.0)
    # rank-2 candidate saves depth 1 repeatedly, so width-2 coverage must rise.
    for _ in range(8):
        est.observe(0, [10, 20], 20)
    cov = est.coverage()
    assert cov[0, 1] > cov[0, 0]
    topo, score = est.plan(node_budget=4, max_width=2)
    assert topo.num_nodes <= 4
    assert score > 0
