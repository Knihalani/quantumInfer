import os
os.environ.setdefault("TRITON_INTERPRET", "1")

import torch

from quantum_infer_vllm.memory_kernels import quantum_memory_tail_fused


def reference_tail(drafts, conf, prev, meas, margins, total, prevlen, idx, stats, mask,
                   outer_k, tail_start, prior, alpha, ucb=0.0, ampw=0.5,
                   use_meas=True, use_amp=False):
    drafts = drafts.clone(); conf = conf.clone(); prev = prev.clone(); prevlen = prevlen.clone(); mask = mask.clone()
    n = drafts.shape[0]; K = prev.shape[1]
    cur = total[idx].long()
    shift = (cur - prevlen[idx]).clamp(0, K - 1)
    pos = torch.arange(outer_k)
    src = pos.unsqueeze(0) + shift.unsqueeze(1)
    valid_draft = (src < K) & (shift.unsqueeze(1) > 0)
    valid_meas = (src <= K) & (shift.unsqueeze(1) > 0)
    jac = torch.gather(prev[idx], 1, src.clamp(max=K - 1))
    live = valid_draft
    if use_meas:
        jmeas = torch.gather(meas[idx], 1, src.clamp(max=K))
        usem = valid_meas & (jmeas >= 0)
        jac = torch.where(usem, jmeas, jac)
        live = usem | (valid_draft & ~usem)
    tail = slice(tail_start, outer_k)
    ok = live[:, tail] & (jac[:, tail] >= 0)
    drafts[:, tail] = torch.where(ok, jac[:, tail], drafts[:, tail])
    js = stats[tail]
    jc = (js[:, 0] + prior * alpha) / (js[:, 1] + alpha)
    if ucb:
        jc = (jc + ucb / torch.sqrt(js[:, 1] + 1.0)).clamp(max=.99)
    jgrid = jc.unsqueeze(0).expand_as(conf[:, tail])
    if use_amp and use_meas:
        marg = torch.gather(margins[idx], 1, src.clamp(max=K))[:, tail]
        amp = torch.sigmoid((marg - 1.5) * 1.5).clamp(1e-3, .99)
        jgrid = torch.exp((1 - ampw) * torch.log(jgrid.clamp_min(1e-3)) + ampw * torch.log(amp))
    conf[:, tail] = torch.where(ok, jgrid, conf[:, tail])
    mask[idx, tail] = mask[idx, tail] | ok
    prev[idx, :outer_k] = drafts[:, :outer_k]
    prevlen[idx] = cur
    return drafts, conf, prev, prevlen, mask


def run_case(use_meas=True, use_amp=False, ucb=0.0):
    torch.manual_seed(3)
    B, R, K, outer = 3, 4, 12, 10
    drafts = torch.randint(0, 100, (B, K), dtype=torch.int64)
    conf = torch.rand(B, K) * .3
    prev = torch.randint(0, 100, (R, K), dtype=torch.int64)
    meas = torch.full((R, K + 1), -1, dtype=torch.int64)
    meas[:, ::2] = torch.randint(0, 100, (R, (K + 2) // 2), dtype=torch.int64)
    margins = torch.randn(R, K + 1).abs() * 2
    total = torch.tensor([20, 25, 30, 35], dtype=torch.int64)
    plen = torch.tensor([18, 19, 29, 30], dtype=torch.int64)
    idx = torch.tensor([3, 0, 2], dtype=torch.int64)
    stats = torch.rand(K, 2) * 5
    mask = torch.zeros(R, K, dtype=torch.bool)
    args = [drafts, conf, prev, meas, margins, total, plen, idx, stats, mask]
    expected = reference_tail(*args, outer_k=outer, tail_start=2, prior=.55, alpha=8,
                              ucb=ucb, use_meas=use_meas, use_amp=use_amp)
    quantum_memory_tail_fused(drafts[:, :outer], conf[:, :outer], prev, meas, margins,
                              total, plen, idx, stats, mask, outer_k=outer,
                              tail_start=2, jacobi_prior=.55, prior_alpha=8,
                              jacobi_ucb=ucb, use_measurements=use_meas,
                              use_amplitude=use_amp)
    if use_meas:
        assert torch.all(meas[idx, :K] == -1)
    got = (drafts[:, :outer], conf[:, :outer], prev[:, :outer], plen, mask)
    expected = (expected[0][:, :outer], expected[1][:, :outer], expected[2][:, :outer], expected[3], expected[4])
    for g, e in zip(got, expected):
        if g.dtype.is_floating_point:
            assert torch.allclose(g, e, atol=2e-5), (g, e)
        else:
            assert torch.equal(g, e), (g, e)


def test_fused_memory_tail_matches_torch_reference():
    run_case(use_meas=True, use_amp=False)


def test_fused_memory_tail_matches_reference_without_measurements():
    run_case(use_meas=False, use_amp=False)


def test_fused_memory_tail_matches_amplitude_reference():
    run_case(use_meas=True, use_amp=True)


def test_fused_suffix_tail_matches_torch_reference():
    from quantum_infer_vllm.memory_kernels import quantum_suffix_tail_fused
    torch.manual_seed(4)
    B, R, K, outer = 3, 4, 12, 10
    drafts = torch.randint(0, 100, (B, K), dtype=torch.int64)
    conf = torch.rand(B, K) * .2
    sd = torch.randint(100, 200, (B, K), dtype=torch.int64)
    sc = torch.zeros(B, K)
    num_valid = torch.tensor([10, 7, 12], dtype=torch.int32)
    last_bucket = torch.tensor([0, 5, 10, 17], dtype=torch.int32)
    stats = torch.randint(0, 8, (18, K, 2), dtype=torch.int64)
    pri = torch.linspace(.2, .95, 9)
    idx = torch.tensor([2, 0, 3], dtype=torch.int64)
    gate = torch.zeros(R, 2)
    alpha, scale, cscale, ucb = 8.0, .7, .5, .1
    quantum_suffix_tail_fused(drafts[:, :outer], conf[:, :outer], sd[:, :outer], sc[:, :outer],
                              num_valid, last_bucket, stats, pri, idx, gate,
                              outer_k=outer, tail_start=2, match_prior_alpha=alpha,
                              match_prior_scale=scale, corpus_prior_scale=cscale,
                              suffix_ucb=ucb)
    exp_sc = torch.zeros_like(sc)
    exp_gate = torch.zeros_like(gate)
    for b in range(B):
        req = int(idx[b]); bucket = max(int(last_bucket[req]), 0)
        for pos in range(outer):
            acc = float(stats[bucket, pos, 0]); obs = float(stats[bucket, pos, 1])
            pr = float(pri[bucket % 9]) * scale
            if bucket // 9 == 1: pr *= cscale
            cf = (acc + pr * alpha) / (obs + alpha)
            cf = min(cf + ucb / ((obs + 1) ** .5), .99)
            if pos >= int(num_valid[b]): cf = 0.0
            exp_sc[b, pos] = cf
        exp_gate[req, 0] = float(int(num_valid[b]) >= outer)
        vals = [max(float(exp_sc[b, p]), 1e-3) for p in range(outer)]
        import math
        exp_gate[req, 1] = math.exp(sum(math.log(x) for x in vals))
    assert torch.allclose(sc[:, :outer], exp_sc[:, :outer], atol=2e-6)
    assert torch.equal(drafts[:, 2:outer], sd[:, 2:outer])
    assert torch.equal(conf[:, 2:outer], sc[:, 2:outer])
    assert torch.allclose(gate, exp_gate, atol=2e-5)


def test_low_margin_runner_up_resonance_replaces_counterfactual_measurement():
    K, outer = 12, 10
    drafts = torch.full((1, K), 60, dtype=torch.int64)
    conf = torch.full((1, K), 0.2)
    prev = torch.full((1, K), -1, dtype=torch.int64)
    meas = torch.full((1, K + 1), -1, dtype=torch.int64)
    alt = torch.full((1, K + 1), -1, dtype=torch.int64)
    margins = torch.full((1, K + 1), 10.0)
    meas[0, 3] = 50
    alt[0, 3] = 60
    margins[0, 3] = 0.5
    total = torch.tensor([1], dtype=torch.int64)
    plen = torch.zeros(1, dtype=torch.int64)
    idx = torch.zeros(1, dtype=torch.int64)
    stats = torch.ones(K, 2)
    mask = torch.zeros(1, K, dtype=torch.bool)

    no_branch = drafts.clone()
    no_conf = conf.clone()
    quantum_memory_tail_fused(no_branch[:, :outer], no_conf[:, :outer], prev.clone(), meas.clone(),
                              margins.clone(), total, plen.clone(), idx, stats, mask.clone(),
                              outer_k=outer, tail_start=2, jacobi_prior=.55, prior_alpha=8,
                              use_measurements=True, use_branch=False)

    branch = drafts.clone()
    branch_conf = conf.clone()
    quantum_memory_tail_fused(branch[:, :outer], branch_conf[:, :outer], prev.clone(), meas.clone(),
                              margins.clone(), total, plen.clone(), idx, stats, mask.clone(),
                              outer_k=outer, tail_start=2, jacobi_prior=.55, prior_alpha=8,
                              use_measurements=True, use_branch=True,
                              measurement_alt=alt.clone())
    assert int(no_branch[0, 2]) == 50
    assert int(branch[0, 2]) == 60


def test_capture_measurement_top2_kernel_matches_torch():
    from quantum_infer_vllm.memory_kernels import capture_measurement_top2
    torch.manual_seed(7)
    rows, vocab, R, K = 5, 517, 3, 4
    logits = torch.randn(rows, vocab)
    idx = torch.tensor([0, 2, 1, 2, 0], dtype=torch.int64)
    pos = torch.tensor([0, 3, 2, 4, 1], dtype=torch.int64)
    meas = torch.full((R, K + 1), -1, dtype=torch.int64)
    marg = torch.zeros(R, K + 1)
    alt = torch.full((R, K + 1), -1, dtype=torch.int64)
    capture_measurement_top2(logits, idx, pos, pos, torch.zeros(3), torch.zeros(3, dtype=torch.int64), meas, marg, alt, K, block=64)
    top2 = torch.topk(logits, 2, dim=-1)
    flat = idx * (K + 1) + pos
    assert torch.equal(meas.view(-1)[flat], top2.indices[:, 0])
    assert torch.equal(alt.view(-1)[flat], top2.indices[:, 1])
    assert torch.allclose(marg.view(-1)[flat], top2.values[:, 0] - top2.values[:, 1], atol=1e-5)


def test_capture_measurement_argmax_only_mode():
    from quantum_infer_vllm.memory_kernels import capture_measurement_top2
    torch.manual_seed(8)
    rows, vocab, R, K = 4, 313, 2, 5
    logits = torch.randn(rows, vocab)
    idx = torch.tensor([0, 1, 1, 0], dtype=torch.int64)
    pos = torch.tensor([0, 2, 4, 3], dtype=torch.int64)
    meas = torch.full((R, K + 1), -1, dtype=torch.int64)
    capture_measurement_top2(logits, idx, pos, pos, torch.zeros(2), torch.zeros(2, dtype=torch.int64), meas, None, None, K, block=64)
    flat = idx * (K + 1) + pos
    assert torch.equal(meas.view(-1)[flat], logits.argmax(dim=-1))


def test_probe_waveform_kernel_fires_and_resets():
    from quantum_infer_vllm.memory_kernels import quantum_probe_waveform
    conf = torch.full((1, 8), 0.2)
    phase = torch.zeros(1, dtype=torch.int32)
    idx = torch.zeros(1, dtype=torch.int64)
    ns = torch.zeros(1, dtype=torch.int32)
    quantum_probe_waveform(conf, phase, idx, ns, 8, 3, 2, 0.95, adaptive=False)
    assert int(phase[0]) == 1
    assert torch.all(conf == 0.2)
    quantum_probe_waveform(conf, phase, idx, ns, 8, 3, 2, 0.95, adaptive=False)
    quantum_probe_waveform(conf, phase, idx, ns, 8, 3, 2, 0.95, adaptive=False)
    assert int(phase[0]) == 0
    assert torch.all(conf[:, :6] == 0.2)
    assert torch.all(conf[:, 6:] == 0.95)


def test_probe_waveform_kernel_adapts_period_and_width():
    from quantum_infer_vllm.memory_kernels import quantum_probe_waveform
    conf = torch.full((1, 8), 0.2)
    phase = torch.zeros(1, dtype=torch.int32)
    idx = torch.zeros(1, dtype=torch.int64)

    ns_jump = torch.full((1,), 6, dtype=torch.int32)
    quantum_probe_waveform(conf, phase, idx, ns_jump, 8, 6, 2, 0.95, adaptive=True)
    assert int(phase[0]) == 0
    assert abs(float(conf[0, 7]) - 0.95) < 1e-6
    assert abs(float(conf[0, 6]) - 0.2) < 1e-6

    conf2 = torch.full((1, 8), 0.2)
    phase2 = torch.zeros(1, dtype=torch.int32)
    ns_reject = torch.ones(1, dtype=torch.int32)
    for _ in range(5):
        quantum_probe_waveform(conf2, phase2, idx, ns_reject, 8, 6, 2, 0.95, adaptive=True)
    assert int(phase2[0]) == 0
    assert torch.all(conf2[:, 5:] == 0.95)


def test_measurement_coherence_requires_matching_causal_context():
    K, outer = 12, 10
    meas = torch.full((1, K + 1), -1, dtype=torch.int64)
    meas[0, 3] = 50
    margins = torch.zeros(1, K + 1)
    total = torch.tensor([1], dtype=torch.int64)
    plen = torch.zeros(1, dtype=torch.int64)
    idx = torch.zeros(1, dtype=torch.int64)
    stats = torch.ones(K, 2)
    mask = torch.zeros(1, K, dtype=torch.bool)

    def run(coherent):
        drafts = torch.full((1, K), 20, dtype=torch.int64)
        conf = torch.full((1, K), 0.2)
        prev = torch.full((1, K), 20 if coherent else 21, dtype=torch.int64)
        quantum_memory_tail_fused(drafts[:, :outer], conf[:, :outer], prev, meas.clone(), margins,
                                  total, plen.clone(), idx, stats, mask.clone(), outer_k=outer,
                                  tail_start=2, jacobi_prior=.55, prior_alpha=8,
                                  use_measurements=True, use_coherence=True)
        return int(drafts[0, 2])

    assert run(True) == 50
    assert run(False) == 20


def test_capture_top2_boundary_vocab_and_ties():
    from quantum_infer_vllm.memory_kernels import capture_measurement_top2
    rows, vocab, R, K = 2, 37, 1, 2
    logits = torch.zeros(rows, vocab)
    logits[0, 5] = 3.0
    logits[0, 9] = 2.0
    logits[1, 4] = 1.0
    logits[1, 7] = 1.0
    idx = torch.zeros(rows, dtype=torch.int64)
    pos = torch.tensor([0, 1], dtype=torch.int64)
    meas = torch.full((R, K + 1), -1, dtype=torch.int64)
    marg = torch.zeros(R, K + 1)
    alt = torch.full((R, K + 1), -1, dtype=torch.int64)
    capture_measurement_top2(logits, idx, pos, pos, torch.zeros(3), torch.zeros(3, dtype=torch.int64), meas, marg, alt, K, block=64)
    assert int(meas[0, 0]) == 5
    assert int(alt[0, 0]) == 9
    assert abs(float(marg[0, 0]) - 1.0) < 1e-6
    assert int(meas[0, 1]) in (4, 7)
    assert int(alt[0, 1]) in (4, 7)
    assert abs(float(marg[0, 1])) < 1e-6


def test_memory_horizon_density_modulates_probe_waveform():
    from quantum_infer_vllm.memory_kernels import quantum_memory_tail_fused, quantum_probe_waveform
    K, outer = 12, 10
    drafts = torch.full((1, K), 20, dtype=torch.int64)
    conf = torch.full((1, K), 0.2)
    prev = torch.full((1, K), 20, dtype=torch.int64)
    meas = torch.full((1, K + 1), -1, dtype=torch.int64)
    meas[0, 3] = 50
    meas[0, 4] = 51
    margins = torch.zeros(1, K + 1)
    total = torch.tensor([1], dtype=torch.int64)
    plen = torch.zeros(1, dtype=torch.int64)
    idx = torch.zeros(1, dtype=torch.int64)
    stats = torch.ones(K, 2)
    mask = torch.zeros(1, K, dtype=torch.bool)
    horizon = torch.zeros(1, dtype=torch.int32)
    quantum_memory_tail_fused(drafts[:, :outer], conf[:, :outer], prev, meas, margins,
                              total, plen, idx, stats, mask, outer_k=outer,
                              tail_start=2, jacobi_prior=.55, prior_alpha=8,
                              use_measurements=True, horizon=horizon)
    assert int(horizon[0]) >= 1

    probe_conf = torch.full((1, K), 0.2)
    phase = torch.zeros(1, dtype=torch.int32)
    ns = torch.zeros(1, dtype=torch.int32)
    dense = torch.full((1,), 4, dtype=torch.int32)
    quantum_probe_waveform(probe_conf, phase, idx, ns, 8, 4, 2, 0.95,
                          adaptive=False, horizon=dense)
    # Dense horizon extends the effective period, so the first step does not fire.
    assert int(phase[0]) == 1
    assert torch.all(probe_conf == 0.2)


def test_stochastic_capture_matches_murmur3_gumbel_reference():
    from quantum_infer_vllm.memory_kernels import capture_measurement_top2
    import numpy as np

    def rotl(v, r):
        return ((v << np.uint32(r)) | (v >> np.uint32(32 - r))).astype(np.uint32)

    def mix(h, key):
        key = (key * np.uint32(0xCC9E2D51)).astype(np.uint32)
        key = rotl(key, 15)
        key = (key * np.uint32(0x1B873593)).astype(np.uint32)
        h = (h ^ key).astype(np.uint32)
        h = rotl(h, 13)
        return (h * np.uint32(5) + np.uint32(0xE6546B64)).astype(np.uint32)

    def fmix(h):
        h = (h ^ (h >> np.uint32(16))).astype(np.uint32)
        h = (h * np.uint32(0x85EBCA6B)).astype(np.uint32)
        h = (h ^ (h >> np.uint32(13))).astype(np.uint32)
        h = (h * np.uint32(0xC2B2AE35)).astype(np.uint32)
        return (h ^ (h >> np.uint32(16))).astype(np.uint32)

    def uniform(seed, pos, offset):
        h = np.uint32(0)
        h = mix(h, np.uint32(seed & 0xFFFFFFFF))
        h = mix(h, np.uint32((seed >> 32) & 0xFFFFFFFF))
        h = mix(h, np.uint32(pos & 0xFFFFFFFF))
        h = mix(h, np.uint32(offset))
        r = fmix((h ^ np.uint32(16)).astype(np.uint32))
        hi = float(np.uint16(r >> np.uint32(16))) * 1.52587890625e-05
        lo = (float(np.uint16(r & np.uint32(0xFFFF))) + 0.5) * 2.3283064365386963e-10
        return hi + lo

    def log1p_neg(u):
        if u < 0.25:
            poly = 1.0 / 8.0
            for den in (7, 6, 5, 4, 3, 2, 1):
                poly = 1.0 / den + u * poly
            return -u * poly
        return float(np.log(1.0 - u))

    rows, vocab, R, K = 2, 97, 1, 2
    torch.manual_seed(9)
    logits = torch.randn(rows, vocab)
    idx = torch.zeros(rows, dtype=torch.int64)
    local = torch.tensor([0, 1], dtype=torch.int64)
    absolute = torch.tensor([17, 18], dtype=torch.int64)
    temp = torch.ones(1)
    seeds = torch.tensor([123456789], dtype=torch.int64)
    meas = torch.full((R, K + 1), -1, dtype=torch.int64)
    marg = torch.zeros(R, K + 1)
    alt = torch.full((R, K + 1), -1, dtype=torch.int64)
    capture_measurement_top2(logits, idx, local, absolute, temp, seeds,
                             meas, marg, alt, K, block=64)
    for row in range(rows):
        noise = []
        for token in range(vocab):
            u = uniform(int(seeds[0]), int(absolute[row]), token)
            noise.append(-float(np.log(-log1p_neg(u))))
        noised = logits[row] + torch.tensor(noise, dtype=torch.float32)
        top2 = torch.topk(noised, 2)
        flat = int(local[row])
        assert int(meas.view(-1)[flat]) == int(top2.indices[0])
        assert int(alt.view(-1)[flat]) == int(top2.indices[1])
        assert abs(float(marg.view(-1)[flat]) - float(top2.values[0] - top2.values[1])) < 2e-5


def test_absolute_measurement_ring_survives_large_shift():
    from quantum_infer_vllm.memory_kernels import quantum_memory_tail_fused
    B, R, K, W = 1, 1, 4, 8
    drafts = torch.full((B, K), 10, dtype=torch.int64)
    conf = torch.full((B, K), 0.1)
    prev_drafts = torch.full((R, K), -1, dtype=torch.int64)
    measurements = torch.full((R, K + 1), -1, dtype=torch.int64)
    margins = torch.zeros(R, K + 1)
    total_len = torch.tensor([10], dtype=torch.int64)
    prev_len = torch.tensor([6], dtype=torch.int64)
    idx = torch.zeros(B, dtype=torch.int64)
    stats = torch.zeros(K, 2)
    stats[:, 0] = 8
    stats[:, 1] = 10
    mask = torch.zeros((R, K), dtype=torch.bool)
    ring_meas = torch.full((R, W), -1, dtype=torch.int64)
    ring_marg = torch.zeros(R, W)
    ring_alt = torch.full((R, W), -1, dtype=torch.int64)
    ring_pos = torch.full((R, W), -1, dtype=torch.int64)
    target_abs = 10  # input position for chain position 1 at length 10
    ring_meas[0, target_abs % W] = 77
    ring_pos[0, target_abs % W] = target_abs
    quantum_memory_tail_fused(
        drafts, conf, prev_drafts, measurements, margins, total_len, prev_len,
        idx, stats, mask, outer_k=K, tail_start=1, jacobi_prior=0.5,
        prior_alpha=2.0, use_measurements=True,
        ring_measurements=ring_meas, ring_margins=ring_marg,
        ring_alt=ring_alt, ring_pos=ring_pos)
    assert int(drafts[0, 1]) == 77
    assert bool(mask[0, 1])
    # Ring memory is persistent: unlike one-epoch chain-local measurements it is
    # deliberately not cleared after publication.
    assert int(ring_meas[0, target_abs % W]) == 77
    assert int(ring_pos[0, target_abs % W]) == target_abs


def test_capture_populates_absolute_measurement_ring():
    from quantum_infer_vllm.memory_kernels import capture_measurement_top2
    rows, vocab, R, K, W = 2, 37, 1, 2, 8
    logits = torch.full((rows, vocab), -10.0)
    logits[0, 9] = 3.0
    logits[0, 8] = 2.0
    logits[1, 5] = 4.0
    logits[1, 4] = 1.0
    idx = torch.zeros(rows, dtype=torch.int64)
    local = torch.tensor([0, 1], dtype=torch.int64)
    absolute = torch.tensor([11, 14], dtype=torch.int64)
    temp = torch.zeros(1)
    seeds = torch.zeros(1, dtype=torch.int64)
    meas = torch.full((R, K + 1), -1, dtype=torch.int64)
    marg = torch.zeros(R, K + 1)
    alt = torch.full((R, K + 1), -1, dtype=torch.int64)
    ring_meas = torch.full((R, W), -1, dtype=torch.int64)
    ring_marg = torch.zeros(R, W)
    ring_alt = torch.full((R, W), -1, dtype=torch.int64)
    ring_pos = torch.full((R, W), -1, dtype=torch.int64)
    capture_measurement_top2(
        logits, idx, local, absolute, temp, seeds, meas, marg, alt, K,
        block=64, ring_measurements=ring_meas, ring_margins=ring_marg,
        ring_alt=ring_alt, ring_pos=ring_pos)
    for row, tok, runner, ap in ((0, 9, 8, 11), (1, 5, 4, 14)):
        slot = ap % W
        assert int(ring_meas[0, slot]) == tok
        assert int(ring_alt[0, slot]) == runner
        assert int(ring_pos[0, slot]) == ap
        assert float(ring_marg[0, slot]) > 0


def test_ring_context_fingerprint_gates_stale_replay():
    from quantum_infer_vllm.memory_kernels import capture_measurement_top2, quantum_memory_tail_fused
    R, K, W, rows, vocab = 1, 4, 8, 2, 37
    token_ids = torch.zeros((R, 16), dtype=torch.int64)
    token_ids[0, :5] = torch.tensor([1, 2, 3, 4, 5])
    # Committed length is 5. Row 0 predicts token position 5 from input position 4;
    # row 1 predicts position 6 after draft token 20 at position 5.
    logits = torch.full((rows, vocab), -10.0)
    logits[:, 30] = 5.0
    logits[:, 29] = 4.0
    idx_rows = torch.zeros(rows, dtype=torch.int64)
    local = torch.tensor([0, 1], dtype=torch.int64)
    absolute = torch.tensor([4, 5], dtype=torch.int64)
    temp = torch.zeros(1)
    seeds = torch.zeros(1, dtype=torch.int64)
    meas = torch.full((R, K + 1), -1, dtype=torch.int64)
    marg = torch.zeros(R, K + 1)
    alt = torch.full((R, K + 1), -1, dtype=torch.int64)
    ring_meas = torch.full((R, W), -1, dtype=torch.int64)
    ring_marg = torch.zeros(R, W)
    ring_alt = torch.full((R, W), -1, dtype=torch.int64)
    ring_pos = torch.full((R, W), -1, dtype=torch.int64)
    ring_ctx = torch.full((R, W), -1, dtype=torch.int64)
    draft_sampled = torch.tensor([5, 20], dtype=torch.int64)
    capture_measurement_top2(
        logits, idx_rows, local, absolute, temp, seeds, meas, marg, alt, K,
        block=64, ring_measurements=ring_meas, ring_margins=ring_marg,
        ring_alt=ring_alt, ring_pos=ring_pos, ring_ctx=ring_ctx,
        draft_sampled=draft_sampled, token_ids=token_ids)
    assert int(ring_pos[0, 5]) == 5
    assert ring_ctx[0, 5] >= 0

    def run(draft0):
        drafts = torch.full((1, K), 10, dtype=torch.int64)
        drafts[0, 0] = draft0
        conf = torch.full((1, K), 0.1)
        prev_drafts = torch.full((R, K), -1, dtype=torch.int64)
        total_len = torch.tensor([5], dtype=torch.int64)
        prev_len = torch.zeros(R, dtype=torch.int64)
        idx = torch.zeros(1, dtype=torch.int64)
        stats = torch.zeros(K, 2)
        stats[:, 0] = 8
        stats[:, 1] = 10
        mask = torch.zeros((R, K), dtype=torch.bool)
        quantum_memory_tail_fused(
            drafts, conf, prev_drafts, meas, marg, total_len, prev_len,
            idx, stats, mask, outer_k=K, tail_start=1, jacobi_prior=0.5,
            prior_alpha=2.0, use_measurements=True,
            ring_measurements=ring_meas, ring_margins=ring_marg,
            ring_alt=ring_alt, ring_pos=ring_pos, ring_ctx=ring_ctx,
            token_ids=token_ids)
        return int(drafts[0, 1])

    assert run(20) == 30
    assert run(21) == 10


def test_causal_cascade_reverts_invalidated_downstream_memory():
    from quantum_infer_vllm.memory_kernels import quantum_memory_tail_fused
    R, K, W = 1, 4, 8
    token_ids = torch.zeros((R, 16), dtype=torch.int64)
    token_ids[0, :5] = torch.tensor([1, 2, 3, 4, 5])
    meas = torch.full((R, K + 1), -1, dtype=torch.int64)
    marg = torch.zeros(R, K + 1)
    ring_meas = torch.full((R, W), -1, dtype=torch.int64)
    ring_marg = torch.zeros(R, W)
    ring_alt = torch.full((R, W), -1, dtype=torch.int64)
    ring_pos = torch.full((R, W), -1, dtype=torch.int64)
    ring_ctx = torch.full((R, W), -1, dtype=torch.int64)

    def ctx(a, b):
        return (a + 1) * 1000003 + (b + 1)

    # cur=5. Position 0 has input position 4 and measurement 30. Position 1's
    # measurement 40 was captured only in the universe where position 0 was 20.
    ring_meas[0, 4] = 30
    ring_pos[0, 4] = 4
    ring_ctx[0, 4] = ctx(4, 5)
    ring_meas[0, 5] = 40
    ring_pos[0, 5] = 5
    ring_ctx[0, 5] = ctx(5, 20)

    def run(cascade_rounds):
        drafts = torch.full((1, K), 10, dtype=torch.int64)
        drafts[0, 0] = 20
        conf = torch.full((1, K), 0.1)
        prev_drafts = torch.full((R, K), -1, dtype=torch.int64)
        total_len = torch.tensor([5], dtype=torch.int64)
        prev_len = torch.tensor([5], dtype=torch.int64)
        idx = torch.zeros(1, dtype=torch.int64)
        stats = torch.zeros(K, 2)
        stats[:, 0] = 8
        stats[:, 1] = 10
        mask = torch.zeros((R, K), dtype=torch.bool)
        quantum_memory_tail_fused(
            drafts, conf, prev_drafts, meas, marg, total_len, prev_len,
            idx, stats, mask, outer_k=K, tail_start=0, jacobi_prior=0.5,
            prior_alpha=2.0, use_measurements=True,
            ring_measurements=ring_meas, ring_margins=ring_marg,
            ring_alt=ring_alt, ring_pos=ring_pos, ring_ctx=ring_ctx,
            token_ids=token_ids, cascade_rounds=cascade_rounds)
        return drafts.clone()

    no_cascade = run(0)
    assert int(no_cascade[0, 0]) == 30
    assert int(no_cascade[0, 1]) == 40
    cascaded = run(1)
    assert int(cascaded[0, 0]) == 30
    # Once position 0 collapses from 20 to 30, the deeper measurement captured
    # after 20 is causally invalid and must be reverted.
    assert int(cascaded[0, 1]) == 10


def test_multiway_ring_preserves_parallel_causal_universes():
    from quantum_infer_vllm.memory_kernels import quantum_memory_tail_fused
    R, K, W, WAYS = 1, 4, 8, 2
    token_ids = torch.zeros((R, 16), dtype=torch.int64)
    token_ids[0, :5] = torch.tensor([1, 2, 3, 4, 5])
    meas = torch.full((R, K + 1), -1, dtype=torch.int64)
    marg = torch.zeros(R, K + 1)
    ring_meas = torch.full((R, W), -1, dtype=torch.int64)
    ring_marg = torch.zeros(R, W)
    ring_alt = torch.full((R, W), -1, dtype=torch.int64)
    ring_pos = torch.full((R, W), -1, dtype=torch.int64)
    ring_ctx = torch.full((R, W), -1, dtype=torch.int64)

    def ctx(a, b):
        return (a + 1) * 1000003 + (b + 1)

    # Absolute input position 5 uses ring slot 1; width 8 with two ways gives a
    # base index of 2. The two context universes land in different ways.
    c20 = ctx(5, 20)
    c21 = ctx(5, 21)
    assert c20 % WAYS != c21 % WAYS
    base = (5 % (W // WAYS)) * WAYS
    for context, token in ((c20, 30), (c21, 40)):
        way = context % WAYS
        ring_meas[0, base + way] = token
        ring_pos[0, base + way] = 5
        ring_ctx[0, base + way] = context

    def run(draft0):
        drafts = torch.full((1, K), 10, dtype=torch.int64)
        drafts[0, 0] = draft0
        conf = torch.full((1, K), 0.1)
        prev_drafts = torch.full((R, K), -1, dtype=torch.int64)
        total_len = torch.tensor([5], dtype=torch.int64)
        prev_len = torch.tensor([5], dtype=torch.int64)
        idx = torch.zeros(1, dtype=torch.int64)
        stats = torch.zeros(K, 2)
        stats[:, 0] = 8
        stats[:, 1] = 10
        mask = torch.zeros((R, K), dtype=torch.bool)
        quantum_memory_tail_fused(
            drafts, conf, prev_drafts, meas, marg, total_len, prev_len,
            idx, stats, mask, outer_k=K, tail_start=1, jacobi_prior=0.5,
            prior_alpha=2.0, use_measurements=True, cascade_rounds=0,
            ring_measurements=ring_meas, ring_margins=ring_marg,
            ring_alt=ring_alt, ring_pos=ring_pos, ring_ctx=ring_ctx,
            token_ids=token_ids, ring_ways=WAYS)
        return int(drafts[0, 1])

    assert run(20) == 30
    assert run(21) == 40
    assert run(22) == 10
