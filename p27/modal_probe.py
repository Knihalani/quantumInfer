"""Lane P27: which multi-GPU configurations does Modal give this workspace?   modal run modal_probe.py --which b300
Each probe starts one container, prints nvidia-smi / NVLink topology / host RAM, and exits."""
import modal

img = modal.Image.debian_slim(python_version="3.11")
app = modal.App("qllm-p27-probe", image=img)
SH = ("nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv; nvidia-smi topo -m | head -12; "
      "free -g | head -2; nproc; df -h /tmp | tail -1")


def _run():
    import subprocess
    return subprocess.run(SH, shell=True, capture_output=True, text=True).stdout


@app.function(gpu="B300:8", timeout=600)
def b300():
    return _run()


@app.function(gpu="B200:8", timeout=600)
def b200():
    return _run()


@app.function(gpu="H200:8", timeout=600)
def h200():
    return _run()


@app.function(gpu="H100:8", timeout=600)
def h100():
    return _run()


# 2 x 8 x B200 clustered (modal.clustered(size=2, rdma=True)) cannot even be defined in this workspace:
#   InvalidError("Cluster GPU count cannot exceed Workspace's max concurrent GPUs (10)")  (09:19 UTC)


@app.local_entrypoint()
def main(which: str = "b300"):
    import time
    t = time.time()
    f = {"b300": b300, "b200": b200, "h200": h200, "h100": h100}[which]
    try:
        print(f.remote())
    except Exception as e:
        print("PROBE FAILED", which, type(e).__name__, e)
    print(f"probe {which} took {time.time() - t:.0f} s")
