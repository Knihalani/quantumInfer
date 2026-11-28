"""Online-tree Jacobi/suffix shape-switch smoke test on tiny-random GLM."""
import torch

def main(n_gen=32, seed=1):
    import t_glm
    import pmodel
    import spec as SP
    path = t_glm.snap("tiny-random/glm-5.3")
    m = pmodel.PModel(path, B=1, smax=256, verbose=False)
    ids = torch.randint(100, m.V - 100, (28,), generator=torch.Generator().manual_seed(seed)).cuda().tolist()
    R = {}
    for T in (0.0, 1.0):
        fixed = SP.SpecEngine(m, D=2 if m.mtp else 0, C=4, J=3, T=T, uid=1200 + int(T), SN=3,
                              in_graph_suffix=True)
        fixed.capture(use_graph=True)
        m.reset()
        ref = fixed.generate(ids, n_gen)["out"]
        same = SP.OnlineTree(m, Ds=(2,), Ws=(1,), C=4, Cs=(4,), J=3, T=T, uid=1200 + int(T), SN=3,
                             in_graph_suffix=True, start=(2, 1))
        same.prepare(ids)
        m.reset()
        out_same = same.generate(ids, n_gen)["out"]
        multi = SP.OnlineTree(m, Ds=(1, 2), Ws=(1,), C=4, Cs=(0, 4), J=3, T=T, uid=1200 + int(T), SN=3,
                              in_graph_suffix=True, start=(1, 1))
        multi.prepare(ids)
        m.reset()
        out_multi = multi.generate(ids, n_gen)
        R[f"T{T}_same_shape_exact"] = out_same == ref
        R[f"T{T}_multi_shape_completed"] = len(out_multi["out"]) == n_gen and out_multi["passes"] > 0
    R["summary"] = dict(R)
    return R
