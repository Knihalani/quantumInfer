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
