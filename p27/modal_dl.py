"""Lane P27: download the scale-ladder checkpoints (+ two single-GPU dev models) to Modal volume qllm-big-vol
(v2), HF_HOME=/vol/hf, revisions pinned.     modal run --detach modal_dl.py::main --group A|B
  (09:10 model set replaced: Kimi-K3.1-Pro headline, MiniMax-M3.1-Flash; old Qwen3.5/K2 downloads stopped)
  K0 / K1: moonshotai/Kimi-K3.1-Pro, even / odd safetensors shards (two CPU containers, 1.56 TB)
  (09:25 headline relaxed -> zai-org/GLM-5.3, 755.7 GB, split in thirds G0/G1/G2; Kimi downloads stopped)
  M: tiny-random/kimi-k3.1-pro, Inferact/Kimi-K3.1-Pro-DSpark, MiniMaxAI/MiniMax-M3.1-Flash
"""
import time

import modal

VOL = modal.Volume.from_name("qllm-big-vol", create_if_missing=True, version=2)
REPOS = {"moonshotai/Kimi-K3.1-Pro": "80aff651e9b2d2f5b9f70f92a0a7a77054418e16",
         "MiniMaxAI/MiniMax-M3.1-Flash": "ce7f4df87d2e05262f5775f373dac4772f134041",
         "Inferact/Kimi-K3.1-Pro-DSpark": "50f5a10c9385fb9a225c534dda8f7a1f5ae87110",
         "tiny-random/kimi-k3.1-pro": "507bf23a377e31775c3a79b63b2c42bd6e4b9cc0",
         "zai-org/GLM-5.3": "ba32f8c19c8738e2c57c71798c601d477a7bf844"}
GROUPS = {"G0": [("zai-org/GLM-5.3", (0, 3))], "G1": [("zai-org/GLM-5.3", (1, 3))],
          "G2": [("zai-org/GLM-5.3", (2, 3))], "K0": [("moonshotai/Kimi-K3.1-Pro", (0, 2))], "K1": [("moonshotai/Kimi-K3.1-Pro", (1, 2))],
          "M": [("tiny-random/kimi-k3.1-pro", None), ("Inferact/Kimi-K3.1-Pro-DSpark", None),
                ("MiniMaxAI/MiniMax-M3.1-Flash", None)]}
IGNORE = ["figures/*", "*.png", ".eval_results/*", "assets/*"]
img = (modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub[hf_xet]==0.36.0")
       .env({"HF_HOME": "/vol/hf", "HF_XET_HIGH_PERFORMANCE": "1"}))
app = modal.App("qllm-p27-dl")


@app.function(image=img, volumes={"/vol": VOL}, timeout=10 * 3600, cpu=16, memory=32768)
def dl(repos: list):
    import os
    from huggingface_hub import HfApi, snapshot_download
    out = {}
    for r, half in repos:
        t = time.time()
        allow = None
        if half is not None:
            files = HfApi().list_repo_files(r, revision=REPOS[r])
            sh = sorted(f for f in files if f.endswith(".safetensors"))
            allow = [f for i, f in enumerate(sh) if i % half[1] == half[0]] + [f for f in files if not f.endswith(".safetensors")]
        p = snapshot_download(r, revision=REPOS[r], max_workers=48, ignore_patterns=IGNORE, allow_patterns=allow)
        sz = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(p) for f in fs)
        out[r] = dict(path=p, s=round(time.time() - t, 1), bytes=sz, GBps=round(sz / 1e9 / (time.time() - t), 3))
        print("DONE", r, half, out[r], flush=True)
        VOL.commit()
    return out


@app.function(image=img, volumes={"/vol": VOL}, timeout=600)
def ls(cmd: str = "du -shL /vol/hf/hub/*"):
    import subprocess
    VOL.reload()
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


@app.local_entrypoint()
def main(group: str = "M"):
    import json
    print(json.dumps(dl.remote(GROUPS[group]), indent=1))


@app.local_entrypoint()
def show(cmd: str = "du -shL /vol/hf/hub/*"):
    print(ls.remote(cmd))
