"""Lane P27: vLLM / SGLang on zai-org/GLM-5.3 (FP8) on one 8xH200 node, BENCH27 cells that make sense at scale.
Reuses lane C27's benchmark loop and adapters (gpu/exp_c27_engines/harness27.py, adapters.py; read-only copies in the
image) so competitor timing is identical across lanes.
    modal run modal_comp.py --engine vllm --mode plain --plan '{...}' --tag A
Writes out/comp_<engine>_<mode>_<tag>.json + out/streams_<...>.npz.
Modes:  vllm   plain  TP8, bf16 KV (exact-comparable)        mtp   recipe best: TP8 + fp8 KV + MTP 5 spec tokens
        sglang plain  TP8                                    mtp   NEXTN (EAGLE-style) with the model's MTP layer
"""
import json
import os
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
GPUDIR = os.path.dirname(HERE)
ROOT = os.path.dirname(GPUDIR)


def repo_path(*parts):
    """original research-tree location, with the flat standalone-repo layout as fallback."""
    a = os.path.join(ROOT, *parts)
    return a if os.path.exists(a) else os.path.join(GPUDIR, *parts)
C27 = repo_path("c27") if os.path.exists(repo_path("c27")) else os.path.join(GPUDIR, "exp_c27_engines")
VOL = modal.Volume.from_name("qllm-big-vol")
RVOL = modal.Volume.from_name("qllm-p27-vol", create_if_missing=True)
ENV = {"HF_HOME": "/vol/hf", "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
       "VLLM_CACHE_ROOT": "/rvol/cache/vllm", "FLASHINFER_WORKSPACE_BASE": "/rvol/cache/flashinfer"}
TAGS = {"vllm": "vllm/vllm-openai:v0.34.0", "sglang": "lmsysorg/sglang:v0.5.23"}
MODEL = "/vol/hf/hub/models--zai-org--GLM-5.3/snapshots/ba32f8c19c8738e2c57c71798c601d477a7bf844"
GPU = os.environ.get("P27_GPU", "H200:8")


def _img(engine):
    im = (modal.Image.from_registry(TAGS[engine]).entrypoint([])
          .run_commands("command -v python >/dev/null || ln -sf $(command -v python3) /usr/local/bin/python")
          .env(ENV))
    for src, dst in [(os.path.join(C27, "harness27.py"), "/root/c27/harness27.py"),
                     (os.path.join(C27, "adapters.py"), "/root/c27/adapters.py"),
                     (repo_path("data", "input.txt"), "/root/c27/shakespeare.txt"),
                     (repo_path("data", "wikitext", "test.txt"), "/root/c27/wikitext.txt")]:
        im = im.add_local_file(src, dst)
    return im


IMAGES = {e: _img(e) for e in TAGS}
app = modal.App("qllm-p27-comp")


def spec_for(engine, mode, k):
    if mode == "plain":
        return None
    if engine == "vllm" and mode == "mtp":
        return {"method": "mtp", "num_speculative_tokens": k or 5}
    if engine == "sglang" and mode == "mtp":
        s = k or 3
        return {"speculative_algorithm": "EAGLE", "speculative_num_steps": s, "speculative_eagle_topk": 1,
                "speculative_num_draft_tokens": s + 1}
    raise ValueError(mode)


def _common(engine, mode, plan, k, opts, version):
    import sys
    sys.path.insert(0, "/root/c27")
    import torch
    import harness27
    from transformers import AutoTokenizer
    mem = harness27.MemPoll()
    tag = f"{engine}_{mode}" + (f"_k{k}" if k else "") + (f"_{opts['tag']}" if opts.get("tag") else "")
    os.makedirs("/rvol/results", exist_ok=True)
    out_path = f"/rvol/results/comp_{tag}.json"
    tok = AutoTokenizer.from_pretrained(MODEL)
    R = dict(engine=engine, engine_version=version, image=TAGS[engine], model="zai-org/GLM-5.3", model_path=MODEL,
             mode=mode, k=k, gpu=torch.cuda.get_device_name(), n_gpus=torch.cuda.device_count(),
             started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), opts=opts, plan=plan,
             container=os.environ.get("MODAL_TASK_ID"))
    spec = spec_for(engine, mode, k)
    extra = dict(opts.get("extra") or {})
    t0 = time.time()
    if engine == "vllm":
        from adapters import VLLM
        extra.setdefault("tensor_parallel_size", 8)
        if mode == "mtp" and opts.get("recipe_kv", True):
            extra.setdefault("kv_cache_dtype", "fp8")  # recipe's best config (fp8 KV is lossy; recorded)
        A = VLLM(MODEL, mode, spec, extra=extra, max_num_seqs=opts.get("max_seqs", 256),
                 max_model_len=opts.get("max_len", 40960))
    else:
        from adapters import SGLang
        extra.setdefault("tp_size", 8)
        A = SGLang(MODEL, mode, spec, extra=extra, max_running=opts.get("max_seqs", 256), ctx=opts.get("max_len", 40960))
    R["load_s"] = time.time() - t0
    R["config"] = {k2: (v if isinstance(v, (int, float, str, bool, dict, list, type(None))) else repr(v))
                   for k2, v in A.config.items()}
    print("engine up in", R["load_s"], flush=True)
    harness27.run_all(A, tok, R, plan, out_path=out_path, deadline=opts.get("deadline"), mem=mem)
    R["mem_peak_mib_gpu0"] = mem.peak
    R["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    json.dump(R, open(out_path, "w"), indent=1)
    RVOL.commit()
    R["_streams"] = harness27.STREAMS
    return R


KW = dict(gpu=GPU, volumes={"/vol": VOL, "/rvol": RVOL}, timeout=4 * 3600, memory=1024 * 1024, cpu=64, retries=0)


@app.function(image=IMAGES["vllm"], **KW)
def run_vllm(mode, plan, k=None, opts=None):
    import vllm
    return _common("vllm", mode, plan, k, opts or {}, vllm.__version__)


@app.function(image=IMAGES["sglang"], **KW)
def run_sglang(mode, plan, k=None, opts=None):
    import sglang
    return _common("sglang", mode, plan, k, opts or {}, sglang.__version__)


def save_streams(S, p):
    import numpy as np
    keys, lens, flat = [], [], []
    for key, v in S.items():
        seqs = v if (v and isinstance(v[0], list)) else [v]
        for i, s in enumerate(seqs):
            keys.append(f"{key}/{i}" if (v and isinstance(v[0], list)) else key)
            lens.append(len(s))
            flat.extend(s)
    np.savez_compressed(p, keys=np.array(keys), lens=np.array(lens, dtype=np.int32), ids=np.array(flat, dtype=np.int32))


@app.local_entrypoint()
def main(engine: str = "vllm", mode: str = "plain", plan: str = "{}", k: int = 0, opts: str = "{}", tag: str = ""):
    o = json.loads(opts)
    if tag:
        o["tag"] = tag
    name = f"{engine}_{mode}" + (f"_k{k}" if k else "") + (f"_{o['tag']}" if o.get("tag") else "")
    t = time.time()
    try:
        R = {"vllm": run_vllm, "sglang": run_sglang}[engine].remote(mode, json.loads(plan), k or None, o)
    except Exception as e:
        R = {"engine": engine, "mode": mode, "fatal": repr(e)[-5000:]}
    R["wall_s"] = time.time() - t
    S = R.pop("_streams", None)
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    if S:
        save_streams(S, os.path.join(HERE, "out", f"streams_comp_{name}.npz"))
    p = os.path.join(HERE, "out", f"comp_{name}.json")
    json.dump(R, open(p, "w"), indent=1)
    print("wrote", p, "errors:", R.get("errors") or R.get("fatal"))


@app.function(image=IMAGES["vllm"], volumes={"/vol": VOL}, timeout=1800, cpu=4, memory=16384)
def prep_vllm():
    import vllm
    from vllm import ModelRegistry
    return {"vllm": vllm.__version__, "glm_moe_dsa": "GlmMoeDsaForCausalLM" in ModelRegistry.get_supported_archs(),
            "model_present": os.path.exists(MODEL + "/config.json")}


@app.function(image=IMAGES["sglang"], volumes={"/vol": VOL}, timeout=1800, cpu=4, memory=16384)
def prep_sglang():
    import sglang
    import glob
    import subprocess
    r = subprocess.run("grep -rl 'GlmMoeDsaForCausalLM' $(python -c 'import sglang,os;print(os.path.dirname(sglang.__file__))')/srt/models | head",
                       shell=True, capture_output=True, text=True).stdout
    return {"sglang": sglang.__version__, "glm_files": r}


@app.local_entrypoint()
def prep():
    print(prep_vllm.remote())
    print(prep_sglang.remote())
