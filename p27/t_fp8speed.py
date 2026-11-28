"""Microbench/correctness for GLM-shaped grouped fp8 expert GEMMs on one GPU."""
import torch
import quant as Q


def bench(fn, n=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t0 = torch.cuda.Event(True); t1 = torch.cuda.Event(True)
    t0.record()
    for _ in range(n):
        fn()
    t1.record(); torch.cuda.synchronize()
    return t0.elapsed_time(t1) / n


def case(E=256, k=8, R=1, N=512, K=6144, qn=128, qk=128):
    torch.manual_seed(0)
    dev = 'cuda'
    a = torch.randn(R, K, device=dev, dtype=torch.bfloat16)
    w = (torch.randn(E, N, K, device=dev) * .02).to(torch.float8_e4m3fn)
    s = torch.rand(E, N // qn, K // qk, device=dev) * .01 + .001
    g = torch.Generator(device='cpu').manual_seed(R * 100 + N + K)
    idx = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(R)]).to(dev)
    out = {'shape': [E, k, R, N, K]}
    def make(BM, gv):
        pr, be, po = Q.moe_align(idx, E, 0, BM)
        pr2 = torch.where(pr >= 0, torch.arange(pr.shape[0], device=pr.device, dtype=pr.dtype), pr)
        return pr, be, po, pr2, (lambda: Q.moe_fp8_gemm(a, w, s, qn, qk, pr, be, BM, gemv1=gv))
    pr0, be0, po0, _, base = make(16, False)
    fast = lambda: Q.moe_fp8e_gemm(a, w, s, qn, qk, pr0, be0, 16)
    y0, y1 = base(), fast()
    sel0 = y0[po0.reshape(-1)].reshape(-1, N)
    sel1 = y1[po0.reshape(-1)].reshape(-1, N)
    rel = ((sel0 - sel1).abs().max() / sel0.abs().max()).item()
    out.update(ms_base=bench(base), ms_even=bench(fast), maxdiff=(sel0 - sel1).abs().max().item(), relmax=rel,
               nonempty0=int((pr0 >= 0).sum()), p0=len(pr0))
    if R in (12, 64):
        out['tune'] = {f'bn{bn}w{nw}': bench(lambda bn=bn, nw=nw: Q.moe_fp8e_gemm(
            a, w, s, qn, qk, pr0, be0, 16, BN=bn, nw=nw), n=30) for bn in (32, 64, 128) for nw in (4, 8)}
    return out


def main():
    return {'up_r1': case(R=1, N=512, K=6144), 'down_r1': case(R=1, N=6144, K=256),
            'up_r12': case(R=12, N=512, K=6144), 'down_r12': case(R=12, N=6144, K=256),
            'up_r64': case(R=64, N=512, K=6144), 'down_r64': case(R=64, N=6144, K=256)}
