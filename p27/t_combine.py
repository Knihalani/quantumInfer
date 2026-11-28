"""fused MoE combine exactness + CUDA-graph timing."""
import torch

def bench_graph(fn,n=300):
 for _ in range(3): fn()
 torch.cuda.synchronize(); g=torch.cuda.CUDAGraph()
 with torch.cuda.graph(g): fn()
 torch.cuda.synchronize(); a=torch.cuda.Event(True); b=torch.cuda.Event(True); a.record()
 for _ in range(n): g.replay()
 b.record(); torch.cuda.synchronize(); return a.elapsed_time(b)/n

def main():
 import quant as Q
 out=[]
 for R,D,k in ((1,6144,8),(12,6144,8),(64,6144,8)):
  torch.manual_seed(R)
  P=640
  y=torch.randn(P,D,device='cuda',dtype=torch.float32)
  po=torch.randint(0,P+20,(R*k,),device='cuda',dtype=torch.long)-20
  w=torch.randn(R,k,device='cuda',dtype=torch.float32)
  z=Q.moe_combine(y,po,w,R,k)
  yp=torch.cat([y,torch.zeros(1,D,device='cuda')],0)
  sel=yp[torch.where(po>=0,po,torch.full_like(po,P))].view(R,k,-1)
  ref=(sel*w[...,None]).sum(1)
  row={'R':R,'maxdiff':(z-ref).abs().max().item(),'rel':((z-ref).abs().max()/ref.abs().max()).item(),
       'graph_ms':bench_graph(lambda:Q.moe_combine(y,po,w,R,k))}
  out.append(row)
 return {'rows':out}
