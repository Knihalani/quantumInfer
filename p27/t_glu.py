"""fused fp8 MoE GLU epilogue exactness/performance."""
import torch

def gb(fn,n=200):
 for _ in range(3): fn()
 torch.cuda.synchronize(); g=torch.cuda.CUDAGraph()
 with torch.cuda.graph(g): fn()
 torch.cuda.synchronize(); a=torch.cuda.Event(True); b=torch.cuda.Event(True); a.record()
 for _ in range(n): g.replay()
 b.record(); torch.cuda.synchronize(); return a.elapsed_time(b)/n

def main():
 import quant as Q
 import torch.nn.functional as F
 rows=[]
 for R in (1,12,64):
  torch.manual_seed(R); E,I,K,k=32,256,6144,8; qn=qk=128; BM=16
  x=torch.randn(R,K,device='cuda',dtype=torch.bfloat16)
  w=(torch.randn(E,2*I,K,device='cuda')*.02).to(torch.float8_e4m3fn)
  s=torch.rand(E,2*I//qn,K//qk,device='cuda')*.01+.001
  idx=torch.stack([torch.randperm(E,device='cuda')[:k] for _ in range(R)])
  pr,be,po=Q.moe_align(idx,E,0,BM)
  a=Q.moe_fp8glu_gemm(x,w,s,qn,qk,pr,be,BM,I)
  h=Q.moe_fp8_gemm(x,w,s,qn,qk,pr,be,BM)
  ref=F.silu(h[:,:I])*h[:,I:]
  def unf():
   hh=Q.moe_fp8_gemm(x,w,s,qn,qk,pr,be,BM); return F.silu(hh[:,:I])*hh[:,I:]
  rows.append({'R':R,'maxdiff':(a[pr>=0].float()-ref[pr>=0].float()).abs().max().item(),'rel':((a[pr>=0].float()-ref[pr>=0].float()).abs().max()/ref[pr>=0].float().abs().max()).item(),
    'fused64_ms':gb(lambda:Q.moe_fp8glu_gemm(x,w,s,qn,qk,pr,be,BM,I)),'fused32_ms':gb(lambda:Q.moe_fp8glu_gemm(x,w,s,qn,qk,pr,be,BM,I,BN=32)),'fused16_ms':gb(lambda:Q.moe_fp8glu_gemm(x,w,s,qn,qk,pr,be,BM,I,BN=16)),'unfused_ms':gb(unf)})
 return {'rows':rows}
