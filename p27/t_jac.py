"""Jacobi fixed-point chain exactness smoke test on tiny-random GLM."""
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
        for J in (0, 6):
            eng = SP.SpecEngine(m, D=2 if m.mtp else 0, C=4, J=J, T=T, uid=911 + int(T), SN=3)
            eng.capture(use_graph=True)
            m.reset()
            outs[J] = eng.generate(ids, n_gen)
            R[f"T{T}_J{J}_tok_per_pass"] = outs[J]["tok_per_pass"]
        R[f"T{T}_exact"] = outs[0]["out"] == outs[6]["out"]
    R["summary"] = dict(R)
    return R
