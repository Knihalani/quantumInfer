"""One-load multi-configuration GLM benchmark: compare speculative shapes without paying checkpoint load each time."""
import statistics
import time

import torch

import bench_glm as BG


def main(rank=0, world=1, model=BG.SNAP, configs=None, reps=1, tag="multi", fast=True, align_triton=True,
         ar32=True, fp8a8=False, t1=False):
    import pmodel
    import pblocks as PB
    import spec as SP
    import quant as Q
    from transformers import AutoTokenizer
    PB.FAST, PB.AR32, PB.MOE_FP8A8 = fast, ar32, fp8a8
    Q.ALIGN_TRITON = align_triton
    configs = configs or []
    t0 = time.time()
    tp = {"rank": rank, "world": world, "group": None}
    m = pmodel.PModel(model, B=1, smax=256, tp=tp, expert_shard="ep_tp", verbose=(rank == 0))
    tok = AutoTokenizer.from_pretrained(model)
    R = {"model": model, "gpu": torch.cuda.get_device_name(), "world": world, "load_s": time.time() - t0,
         "configs": [], "errors": []}
    if t1:
        cases = [("t1/chat", BG.chat_ids(tok, BG.CHAT_Q), 1.0, 5001)]
    else:
        cases = [("code", tok("def fibonacci(n):", add_special_tokens=False).input_ids, 0.0, 0),
                 ("chat", BG.chat_ids(tok, BG.CHAT_Q), 0.0, 0)]
    m.alloc(1, 2048)
    S = []
    for ci, cfg in enumerate(configs):
        CR = {"config": cfg, "single": []}
        for name, ids, T, seq in cases:
            eng = None
            try:
                eng = SP.SpecEngine(m, D=cfg.get("D", 3), C=cfg.get("C", 8), W=cfg.get("W", 1), T=T,
                                    uid=seq, E=cfg.get("E", 0), EW=cfg.get("EW", 1), SN=cfg.get("SN", 4),
                                    dvocab=cfg.get("dvocab") or None, in_graph_suffix=cfg.get("in_graph_suffix", False), J=cfg.get("J", 0))
                eng.capture(use_graph=True)
                runs = []
                for r in range(reps + 1):
                    m.reset()
                    BG.sync()
                    tq = time.perf_counter()
                    o1 = eng.generate(ids, 1)
                    t1 = time.perf_counter() - tq
                    m.reset()
                    BG.sync()
                    tq = time.perf_counter()
                    o = eng.generate(ids, 256)
                    BG.sync()
                    tn = time.perf_counter() - tq
                    if r == 0:
                        BG._streams_add(S, f"c{ci}/{name}", ids, o["out"], T, seq if T else None)
                        continue
                    runs.append({"t1": t1, "t256": tn, "tok_s": 255 / max(tn - t1, 1e-9),
                                 "tok_per_pass": o["tok_per_pass"], "engine_decode_tok_s": o["decode_tok_s"]})
                ts = [x["tok_s"] for x in runs]
                CR["single"].append({"name": name, "tok_s": statistics.mean(ts), "tok_s_min": min(ts),
                                     "tok_s_max": max(ts), "tokens_per_pass": statistics.mean(x["tok_per_pass"] for x in runs),
                                     "runs": runs})
                if rank == 0:
                    print("multi", ci, name, round(statistics.mean(ts), 1), round(runs[-1]["tok_per_pass"], 2), flush=True)
                    BG._save_partial(R, tag)
            except Exception:
                import traceback
                R["errors"].append(f"c{ci}/{name}: {traceback.format_exc()[-2000:]}")
                if rank == 0:
                    print(R["errors"][-1], flush=True)
            del eng
            torch.cuda.empty_cache()
        R["configs"].append(CR)
    R["streams"] = S if rank == 0 else []
    return R
