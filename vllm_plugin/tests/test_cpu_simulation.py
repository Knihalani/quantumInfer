from quantum_infer_vllm.cpu_simulation import (
    CostModel,
    PeriodicTarget,
    exact_baseline,
    simulate_branching,
    simulate_linear_memory,
    simulate_mtp,
)


def test_cpu_emulated_zero_and_mtp_streams_are_exact():
    target = PeriodicTarget()
    truth = exact_baseline(target, 0, 96)
    assert simulate_linear_memory(target, steps=96)["emitted"] == truth
    assert simulate_mtp(target, steps=96)["emitted"] == truth


def test_cpu_cost_model_shows_overlap_and_zeroDraft_benefit():
    target = PeriodicTarget()
    serial = simulate_linear_memory(target, steps=96, overlap=False)
    overlapped = simulate_linear_memory(target, steps=96, overlap=True)
    assert serial["emitted"] == overlapped["emitted"]
    assert overlapped["ms"] < serial["ms"]
    assert overlapped["tok_per_ms"] > serial["tok_per_ms"]


def test_cpu_branching_simulation_produces_exact_stream():
    target = PeriodicTarget()
    truth = exact_baseline(target, 0, 48)
    result = simulate_branching(target, steps=48)
    assert result["emitted"] == truth
    assert result["passes"] > 0
