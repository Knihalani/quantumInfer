"""CUDA-profile a captured GLM speculative decode pass; rank 0 returns the top kernels/ops."""
import time
import torch


def main(rank=0, world=1, model="/vol/hf/hub/models--zai-org--GLM-5.3/snapshots/ba32f8c19c8738e2c57c71798c601d477a7bf844",
         reps=3, fast=True, ar32=True, align_triton=True, D=3, C=8, E=0, EW=1, W=1):
    import pmodel
    import pblocks as PB
    import quant as Q
    import spec as SP
    PB.FAST = fast
    PB.AR32 = ar32
    Q.ALIGN_TRITON = align_triton
    t0 = time.time()
    tp = {"rank": rank, "world": world, "group": None}
    m = pmodel.PModel(model, B=1, smax=512, tp=tp, expert_shard="ep_tp", verbose=(rank == 0))
    eng = SP.SpecEngine(m, D=D, C=C, W=W, T=0.0, E=E, EW=EW)
    ids = torch.randint(100, 100000, (64,), generator=torch.Generator().manual_seed(0)).tolist()
    eng.capture(use_graph=True)
    out = eng.generate(ids, 8)
    torch.cuda.synchronize()
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            eng.graph.replay()
        torch.cuda.synchronize()
    rows = []
    for e in prof.key_averages():
        ct = getattr(e, 'device_time_total', 0) or getattr(e, 'cuda_time_total', 0)
        rows.append({"key": e.key[:160], "count": e.count, "cuda_ms": ct / 1000, "cpu_ms": e.cpu_time_total / 1000})
    rows.sort(key=lambda x: x["cuda_ms"], reverse=True)
    return {"load_s": time.time() - t0, "tok_per_pass": out.get("tok_per_pass"), "top": rows[:80],
            "total_cuda_ms": sum(x["cuda_ms"] for x in rows)}
