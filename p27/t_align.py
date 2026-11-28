"""Dispatch-align microbench for decode-tree top-k shapes."""
import torch
import quant as Q

def bench(fn,n=300):
    for _ in range(5): fn()
    torch.cuda.synchronize(); a=torch.cuda.Event(True); b=torch.cuda.Event(True); a.record()
    for _ in range(n): fn()
    b.record(); torch.cuda.synchronize(); return a.elapsed_time(b)/n

def gbench(fn,n=200):
    for _ in range(3): fn()
    torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize()
    a=torch.cuda.Event(True); b=torch.cuda.Event(True); a.record()
    for _ in range(n): g.replay()
    b.record(); torch.cuda.synchronize(); return a.elapsed_time(b)/n


def main():
    rows=[]
    for R in (1,12,20,36,64,128):
      g=torch.Generator().manual_seed(R)
      idx=torch.stack([torch.randperm(256,generator=g)[:8] for _ in range(R)]).cuda()
      for BM in (8,16,64):
        row={'R':R,'BM':BM,'torch_ms':bench(lambda: Q.moe_align_torch(idx,256,0,BM))}
        try:
          a=Q.moe_align_torch(idx,256,0,BM); b=Q.moe_align_fast(idx,256,0,BM)
          row['fast_eq']=all(bool((x==y).all()) for x,y in zip(a,b))
          row['fast_ms']=bench(lambda: Q.moe_align_fast(idx,256,0,BM))
          row['fast_graph_ms']=gbench(lambda: Q.moe_align_fast(idx,256,0,BM))
          row['torch_graph_ms']=gbench(lambda: Q.moe_align_torch(idx,256,0,BM))
        except Exception as e: row['fast_err']=repr(e)[:200]
        if R*8<=256:
          Q.ALIGN_TRITON,fast=True,Q.ALIGN_FAST
          Q.ALIGN_FAST=False
          row['triton_ms']=bench(lambda: Q.moe_align(idx,256,0,BM))
          Q.ALIGN_TRITON,Q.ALIGN_FAST=False,fast
        rows.append(row)
    return {'rows':rows}
