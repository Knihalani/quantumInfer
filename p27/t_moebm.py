"""Expert padding-block-size sweep for grouped fp8 MoE GEMM."""
import torch
import quant as Q

def bench(fn,n=100):
    for _ in range(5): fn()
    torch.cuda.synchronize(); a=torch.cuda.Event(True); b=torch.cuda.Event(True); a.record()
    for _ in range(n): fn()
    b.record(); torch.cuda.synchronize(); return a.elapsed_time(b)/n

def one(R,N,K,BM):
    torch.manual_seed(0); E=256; k=8; qn=qk=128
    a=torch.randn(R,K,device='cuda',dtype=torch.bfloat16)
    w=(torch.randn(E,N,K,device='cuda')*.02).to(torch.float8_e4m3fn)
    s=torch.rand(E,N//qn,K//qk,device='cuda')*.01+.001
    g=torch.Generator().manual_seed(R)
    idx=torch.stack([torch.randperm(E,generator=g)[:k] for _ in range(R)]).cuda()
    pr,be,po=Q.moe_align_torch(idx,E,0,BM)
    fn=lambda: Q.moe_fp8_gemm(a,w,s,qn,qk,pr,be,BM)
    try:
      y=fn(); return {'ms':bench(fn),'p':len(pr),'err':None}
    except Exception as e: return {'ms':None,'p':len(pr),'err':repr(e)[:200]}

def main():
    rows=[]
    for R in (1,12,64):
      for N,K in ((512,6144),(6144,256)):
        for BM in (1,2,4,8,16,32):
          r=one(R,N,K,BM); r.update(R=R,N=N,K=K,BM=BM); rows.append(r)
    return {'rows':rows}
