import torch, torch.nn.functional as F

def gb(fn,n=200):
 for _ in range(3): fn()
 torch.cuda.synchronize(); g=torch.cuda.CUDAGraph()
 with torch.cuda.graph(g): fn()
 torch.cuda.synchronize(); a=torch.cuda.Event(True); b=torch.cuda.Event(True); a.record()
 for _ in range(n): g.replay()
 b.record(); torch.cuda.synchronize(); return a.elapsed_time(b)/n

def main():
 import quant as Q
 rows=[]
 for R in (1,12,64):
  torch.manual_seed(R); E,K,k=256,6144,8
  x=torch.randn(R,K,device='cuda',dtype=torch.bfloat16)
  wr=(torch.randn(E,K,device='cuda')*.02).bfloat16()
  bias=torch.randn(E,device='cuda')
  def ref():
   z=F.linear(x.float(),wr.float()); sc=torch.sigmoid(z); ch=sc+bias[None]
   ix=ch.topk(k,-1,sorted=False)[1]; w=sc.gather(1,ix); w=w/(w.sum(-1,keepdim=True)+1e-20); return ix,w*2.5
  try:
   ri,rw=ref(); ii,iw=Q.router8(x,wr,bias,k,2.5)
   agree=(ri.sort(1)[0]==ii.sort(1)[0]).float().mean().item()
   rows.append({'R':R,'agree':agree,'wdiff':(rw.gather(1,ri.argsort(1)).float()-iw.gather(1,ii.argsort(1)).float()).abs().max().item(),
    'ref_ms':gb(ref),'fused_ms':gb(lambda:Q.router8(x,wr,bias,k,2.5))})
  except Exception as e: rows.append({'R':R,'err':repr(e)})
 return {'rows':rows}
