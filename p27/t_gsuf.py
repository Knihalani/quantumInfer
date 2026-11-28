"""In-graph suffix exactness/equivalence smoke test."""
import torch

def main(n_gen=40, seed=0):
    import t_glm
    import pmodel
    import spec as SP
    path = t_glm.snap("tiny-random/glm-5.3")
    m = pmodel.PModel(path, B=1, smax=256, verbose=False)
    ids = torch.randint(100, m.V - 100, (36,), generator=torch.Generator().manual_seed(seed)).cuda().tolist()
    R = {}
    for T in (0.0, 1.0):
        outs = {}
        for gs in (False, True):
            eng = SP.SpecEngine(m, D=2 if m.mtp else 0, C=6, T=T, uid=733 + int(T), SN=3, in_graph_suffix=gs)
            eng.capture(use_graph=True)
            m.reset()
            outs[gs] = eng.generate(ids, n_gen)
            R[f"T{T}_gs{int(gs)}_tok_per_pass"] = outs[gs]["tok_per_pass"]
        R[f"T{T}_exact"] = outs[False]["out"] == outs[True]["out"]
        R[f"T{T}_same_acceptance"] = abs(outs[False]["tok_per_pass"] - outs[True]["tok_per_pass"]) < 1e-9
    R["summary"] = dict(R)
    return R
