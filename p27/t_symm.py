"""Symmetric-memory one-shot all-reduce microbenchmark vs NCCL."""
import time
import torch
import torch.distributed as dist


def timeit(fn,n=200):
    for _ in range(5): fn()
    torch.cuda.synchronize(); dist.barrier()
    t0=time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); dist.barrier()
    return (time.perf_counter()-t0)/n*1000


def main(rank=0,world=1):
    import torch.distributed._symmetric_memory as sm
    gn=dist.group.WORLD.group_name
    rows=[]
    for R in (1,12,64):
      for dt in (torch.bfloat16,torch.float32):
        row={'R':R,'dtype':str(dt).split('.')[-1]}
        x=torch.randn(R,6144,device='cuda',dtype=dt)
        row['nccl_ms']=timeit(lambda: dist.all_reduce(x))
        try:
            pool=sm.get_mem_pool(f'cuda:{rank}')
            with torch.cuda.use_mem_pool(pool):
                y=torch.randn(R,6144,device='cuda',dtype=dt)
            x2=torch.randn(R,6144,device='cuda',dtype=dt)
            def osa():
                torch.ops.symm_mem.one_shot_all_reduce_copy(y,x2,'sum',gn)
            row['symm_ms']=timeit(osa)
            torch.manual_seed(1000+rank)
            x2.copy_(torch.randn(R,6144,device='cuda',dtype=dt))
            z=torch.ops.symm_mem.one_shot_all_reduce_copy(y,x2,'sum',gn)
            row['out_shape']=list(z.shape)
            ref=x2.clone(); dist.all_reduce(ref)
            row['maxdiff']=(z.float()-ref.float()).abs().max().item()
            try:
              for _ in range(2): osa()
              torch.cuda.synchronize(); dist.barrier()
              gg=torch.cuda.CUDAGraph()
              with torch.cuda.graph(gg): osa()
              def rg(): gg.replay()
              row['symm_graph_ms']=timeit(rg)
            except Exception as e: row['graph_error']=repr(e)[:240]
        except Exception as e:
            row['symm_error']=repr(e)
        rows.append(row)
    return {'rows':rows,'nvshmem':__import__('torch.distributed._symmetric_memory').distributed._symmetric_memory.is_nvshmem_available()}
