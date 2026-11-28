"""NCCL all-reduce microbenchmark inside CUDA graphs, matching P27 decode shapes."""
import time
import torch
import torch.distributed as dist


def one(shape, dtype, n=200, graph=True):
    x = torch.randn(*shape, device='cuda', dtype=dtype)
    def body():
        dist.all_reduce(x)
    for _ in range(5): body()
    torch.cuda.synchronize()
    if graph:
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3): body()
        torch.cuda.current_stream().wait_stream(s)
        with torch.cuda.graph(g):
            body()
        fn = g.replay
    else:
        fn = body
    dist.barrier(); torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); dist.barrier()
    return (time.perf_counter() - t0) / n * 1000


def main(rank=0, world=1):
    rows = []
    for R in (1, 12, 64):
        for dt in (torch.bfloat16, torch.float32):
            rows.append({'R': R, 'dtype': str(dt).split('.')[-1], 'ms_graph': one((R, 6144), dt), 'ms_eager': one((R, 6144), dt, graph=False)})
    return {'rows': rows}
