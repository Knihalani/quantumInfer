"""Online speculative-shape sweep for GLM on the multi-GPU box: decode speed and acceptance by MTP depth/suffix."""
import time
import torch

SNAP = "/vol/hf/hub/models--zai-org--GLM-5.3/snapshots/ba32f8c19c8738e2c57c71798c601d477a7bf844"


def main(rank=0, world=1, model=SNAP, fast=True, ar32=True, fp8a8=False, shapes=None, n=128, reps=1, SN=4):
    import pmodel
    import pblocks as PB
    import quant as Q
    import spec as SP
    from transformers import AutoTokenizer
    PB.FAST = fast
    PB.AR32 = ar32
    PB.MOE_FP8A8 = fp8a8
    Q.ALIGN_TRITON = True
    t0 = time.time()
    tp = {"rank": rank, "world": world, "group": None}
    m = pmodel.PModel(model, B=1, smax=512, tp=tp, expert_shard="ep_tp", verbose=(rank == 0))
    tok = AutoTokenizer.from_pretrained(model)
    prompts = {
        "code": tok("def fibonacci(n):", add_special_tokens=False).input_ids,
        "chat": tok("Explain in three sentences why the sky is blue.", add_special_tokens=False).input_ids,
    }
    shapes = shapes or [[3, 8, 0, 1], [3, 16, 0, 1], [3, 24, 0, 1], [3, 32, 0, 1], [3, 8, 0, 1, 3], [3, 8, 8, 3], [3, 16, 8, 3], [4, 16, 0, 1]]
    rows = []
    for sh in shapes:
        D, C = sh[0], sh[1]
        E = sh[2] if len(sh) > 2 else 0
        EW = sh[3] if len(sh) > 3 else 1
        W = sh[4] if len(sh) > 4 else 1
        eng = None
        try:
            eng = SP.SpecEngine(m, D=D if m.mtp is not None else 0, C=C, W=W, T=0.0, E=E, EW=EW, SN=SN)
            eng.capture(use_graph=True)
            for case, ids in prompts.items():
                for r in range(reps + 1):
                    m.reset()
                    eng.start(ids)   # fresh suffix/host state and committed lengths for every repetition
                    torch.cuda.synchronize()
                    tq = time.perf_counter()
                    passes = 0
                    while len(eng.out) < n + 1:
                        eng.step()
                        a = int(eng.alen[0])
                        e = eng.em[0, :a].tolist()
                        eng.out += e
                        eng.suf.extend(e)
                        eng._fill_suffix()
                        eng._fill_echo()
                        passes += 1
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - tq
                    if r == reps - 1:
                        rows.append({"D": D, "C": C, "E": E, "EW": EW, "W": W, "case": case, "decode_tok_s": n / dt, "tok_per_pass": n / passes,
                                     "passes": passes, "s": dt})
                        if rank == 0:
                            print("sweep", rows[-1], flush=True)
        except Exception as e:
            rows.append({"D": D, "C": C, "E": E, "EW": EW, "W": W, "error": repr(e)})
        del eng
        torch.cuda.empty_cache()
    return {"rows": rows, "load_s": time.time() - t0, "ar32": ar32, "fast": fast, "fp8a8": fp8a8}
