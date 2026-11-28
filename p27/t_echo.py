"""In-graph amplitude echo smoke/exactness test on tiny-random GLM."""
import torch

def main(n_gen=24, seed=0):
    import t_glm
    import pmodel
    import spec as SP
    path = t_glm.snap("tiny-random/glm-5.3")
    m = pmodel.PModel(path, B=1, smax=256, verbose=False)
    ids = torch.randint(100, m.V - 100, (40,), generator=torch.Generator().manual_seed(seed)).cuda().tolist()
    R = {}
    # fused top-k smoke: bounds and per-row uniqueness
    from record import gumbel_topk
    z = torch.randn(6, m.V, device="cuda", dtype=torch.bfloat16)
    rid = torch.arange(6, device="cuda", dtype=torch.long) + 17
    tk = gumbel_topk(z, rid, 1.0, 3)
    R["topk_shape"] = list(tk.shape)
    R["topk_bounds"] = bool((tk >= 0).all() and (tk < m.V).all())
    R["topk_unique"] = all(len(set(row)) == 3 for row in tk.cpu().tolist())
    for T in (0.0, 1.0):
        outs = {}
        for E in (0, 2):
            eng = SP.SpecEngine(m, D=2 if m.mtp else 0, C=4, T=T, uid=991 + int(T), E=E, EW=2)
            eng.capture(use_graph=True)
            m.reset()
            o = eng.generate(ids, n_gen)
            outs[E] = o
            R[f"T{T}_E{E}_tok_per_pass"] = o["tok_per_pass"]
        R[f"T{T}_echo_exact"] = outs[0]["out"] == outs[2]["out"]
    R["summary"] = {k: v for k, v in R.items() if k.startswith("T") or k.startswith("topk")}
    return R
