"""Lane P27 launcher.
  modal run modal_p27.py --job t_tiny --arg '{}'                      one H100 (dev)
  modal run modal_p27.py --job bench_k31 --gpus b300x8 --arg '{...}'   8 GPUs, SPMD ranks (torch.multiprocessing)
Job = /root/p27/<module>.py main(rank=, world=, **arg) (multi) or main(**arg) (dev).  Engine core gpu/engine is
mounted at /root/engine.  Weights: qllm-big-vol at /vol (HF_HOME=/vol/hf, read only).  Results: qllm-p27-vol."""
import json
import os

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
GPUDIR = os.path.dirname(HERE)
ROOT = os.path.dirname(GPUDIR)


def repo_path(*parts):
    """original research-tree location, with the flat standalone-repo layout as fallback."""
    a = os.path.join(ROOT, *parts)
    return a if os.path.exists(a) else os.path.join(GPUDIR, *parts)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
    .pip_install("torch==2.14.0", index_url="https://download.pytorch.org/whl/cu130")
    .pip_install("transformers==5.24.1", "safetensors", "huggingface_hub", "numpy", "einops", "fla-core==0.5.2",
                 "compressed-tensors==0.20.1", "tiktoken", "sentencepiece", "protobuf", "jinja2", "accelerate",
                 "blobfile", "pillow")
    .env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false",
          "TRITON_CACHE_DIR": "/tmp/triton", "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1"})
    .add_local_file(repo_path("data", "input.txt"), "/root/data/shakespeare.txt")
    .add_local_file(repo_path("data", "wikitext", "test.txt"), "/root/data/wikitext.txt")
    .add_local_dir(os.path.join(GPUDIR, "engine"), "/root/engine", ignore=["__pycache__", "*.txt", "*.json"])
    .add_local_dir(HERE, "/root/p27", ignore=["*.json", "*.log", "__pycache__", "*.txt", "logs", "out", "recipes",
                                               "*.md"])
)
app = modal.App("qllm-p27-r11", image=image)
wvol = modal.Volume.from_name("qllm-big-vol")
rvol = modal.Volume.from_name("qllm-p27-vol", create_if_missing=True)
VOLS = {"/vol": wvol, "/rvol": rvol}


def _setup():
    import sys
    sys.path[:0] = ["/root/p27", "/root/engine"]


def _save(R, name):
    os.makedirs("/rvol/results", exist_ok=True)
    json.dump(R, open(f"/rvol/results/{name}.json", "w"), indent=1, default=str)
    rvol.commit()


def _rank_main(rank, world, job, arg, port, q):
    import sys
    sys.path[:0] = ["/root/p27", "/root/engine"]
    import importlib
    import torch
    import torch.distributed as dist
    torch.cuda.set_device(rank)
    import datetime
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                            device_id=torch.device("cuda", rank), timeout=datetime.timedelta(minutes=8))
    mod, _, fn = job.partition(":")
    try:
        R = getattr(importlib.import_module(mod), fn or "main")(rank=rank, world=world, **arg)
        if rank == 0:
            q.put(R)
    except Exception:
        import traceback
        tb = traceback.format_exc()
        print(f"[rank {rank}] FAILED\n{tb}", flush=True)
        if rank == 0:
            q.put({"error": tb})
    finally:
        # do not tear NCCL down (graphs may still hold communicators): flush and exit hard
        import sys as _s
        _s.stdout.flush()
        q.close()
        q.join_thread()  # make sure rank 0's result left the queue feeder before the hard exit
        torch.cuda.synchronize()
        os._exit(0)


def _multi(job, arg, name):
    import time
    import torch
    import torch.multiprocessing as mp
    t = time.time()
    world = torch.cuda.device_count()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = 29500 + int(time.time()) % 1000
    procs = [ctx.Process(target=_rank_main, args=(r, world, job, json.loads(arg), port, q)) for r in range(world)]
    for p in procs:
        p.start()
    R = None
    while R is None and any(p.is_alive() for p in procs):
        try:
            R = q.get(timeout=10)
        except Exception:
            pass
    for p in procs:
        p.join(timeout=60)
        if p.is_alive():
            p.terminate()
    if R is None:
        R = {"error": "no result from rank 0", "exitcodes": [p.exitcode for p in procs]}
    R["job_s"] = time.time() - t
    _save(R, name)
    return R


@app.function(gpu="H100!", timeout=3 * 3600, memory=131072, cpu=8, volumes=VOLS)
def dev(job: str, arg: str = "{}", name: str = ""):
    import importlib
    import time
    _setup()
    t = time.time()
    mod, _, fn = job.partition(":")
    try:
        R = getattr(importlib.import_module(mod), fn or "main")(**json.loads(arg))
    except Exception:
        import traceback
        R = {"error": traceback.format_exc()}
    if isinstance(R, dict):
        R["job_s"] = time.time() - t
    _save(R, name or job.replace(":", "_"))
    return R


MULTI_KW = dict(timeout=6 * 3600, memory=1024 * 1024, cpu=64, volumes=VOLS)


@app.function(gpu="B300:8", **MULTI_KW)
def b300x8(job: str, arg: str = "{}", name: str = ""):
    return _multi(job, arg, name or job)


@app.function(gpu="B200:8", **MULTI_KW)
def b200x8(job: str, arg: str = "{}", name: str = ""):
    return _multi(job, arg, name or job)


@app.function(gpu="H200:8", **MULTI_KW)
def h200x8(job: str, arg: str = "{}", name: str = ""):
    return _multi(job, arg, name or job)


@app.function(gpu="H100:8", timeout=6 * 3600, memory=512 * 1024, cpu=32, volumes=VOLS)
def h100x8(job: str, arg: str = "{}", name: str = ""):
    return _multi(job, arg, name or job)


@app.function(gpu="H100:2", timeout=2 * 3600, memory=128 * 1024, cpu=16, volumes=VOLS)
def h100x2(job: str, arg: str = "{}", name: str = ""):
    return _multi(job, arg, name or job)


@app.local_entrypoint()
def main(job: str, arg: str = "{}", gpus: str = "dev", out: str = ""):
    name = os.path.splitext(os.path.basename(out))[0] if out else job.replace(":", "_")
    f = {"dev": dev, "b300x8": b300x8, "h200x8": h200x8, "b200x8": b200x8, "h100x8": h100x8, "h100x2": h100x2}[gpus]
    R = f.remote(job, arg, name)
    out = out or os.path.join(HERE, "out", f"res_{name}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(R, open(out, "w"), indent=1, default=str)
    s = json.dumps(R.get("summary", R) if isinstance(R, dict) else R, indent=1, default=str)
    print(s[:8000])
    print("wrote", out)
