"""Tile sweep for dense block-fp8 projections at GLM decode-tree shapes."""
import torch, triton
import quant as Q


def bench(fn, n=100):
    for _ in range(5): fn()
    torch.cuda.synchronize()
    a=torch.cuda.Event(True); b=torch.cuda.Event(True); a.record()
    for _ in range(n): fn()
    b.record(); torch.cuda.synchronize(); return a.elapsed_time(b)/n


def lin(x,w,s,qn,qk,BN,nw):
    M,K=x.shape; N=w.shape[0]; y=torch.empty(M,N,dtype=x.dtype,device=x.device)
    BM=16
    Q._fp8blk_k[(triton.cdiv(M,BM),triton.cdiv(N,BN))](x,w,s,y,M,N,K,x.stride(0),w.stride(0),s.stride(0),y.stride(0),triton.cdiv(K,qk),BM=BM,BN=BN,BK=qk,QN=qn,num_warps=nw)
    return y


def case(N,K,M=12):
    torch.manual_seed(N+K)
    qn=qk=128
    x=torch.randn(M,K,device='cuda',dtype=torch.bfloat16)
    w=(torch.randn(N,K,device='cuda')*.02).to(torch.float8_e4m3fn)
    s=torch.rand((N+qn-1)//qn,(K+qk-1)//qk,device='cuda')*.01+.001
    rows={'sk2':bench(lambda: Q.fp8blk_sk_linear(x,w,s,qn,qk,SK=2),n=100),
          'sk4':bench(lambda: Q.fp8blk_sk_linear(x,w,s,qn,qk,SK=4),n=100),
          'sk8':bench(lambda: Q.fp8blk_sk_linear(x,w,s,qn,qk,SK=8),n=100),
          'base_graph':gbench(lambda: lin(x,w,s,qn,qk,64,4),n=200),
          'sk4_graph':gbench(lambda: Q.fp8blk_sk_linear(x,w,s,qn,qk,SK=4),n=200)}
    for bn in (32,64,128):
      for nw in (4,8):
        for sk in (2,4,8):
          rows[f'g_bn{bn}w{nw}sk{sk}']=gbench(lambda bn=bn,nw=nw,sk=sk: Q.fp8blk_sk_linear(x,w,s,qn,qk,BN=bn,nw=nw,SK=sk),n=200)
    for bn in (16,32,64,128):
      for nw in (4,8):
        if bn*nw: rows[f'bn{bn}w{nw}']=bench(lambda bn=bn,nw=nw: lin(x,w,s,qn,qk,bn,nw),n=100)
    y0=lin(x,w,s,qn,qk,64,4).float(); y1=Q.fp8blk_sk_linear(x,w,s,qn,qk,SK=4).float()
    return {'N':N,'K':K,'skdiff':(y0-y1).abs().max().item(),'rows':rows}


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
    out={}
    for M in (12,44):
      for nm,N,K in [('qa',2048,6144),('qb',2048,2048),('kva',576,6144),('o',6144,2048),('iwk',128,6144),('iwq',4096,2048)]:
        out[f'{nm}_m{M}']=case(N,K,M)
    return out
