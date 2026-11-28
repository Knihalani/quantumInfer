"""Dev test on tiny-random/kimi-k3.1-pro (one GPU): our blocks vs the HF reference modeling in fp32.
  1 mxfp4 decode == compressed-tensors decode (bit exact)
  2 fp32 HF logits vs our bf16 engine: prefill, plain decode (tree N=1), chain verify (tree N=5), SpecEngine greedy
  3 fla chunk_kda prefill == path-walk prefill (state layout check)
"""
import glob
import os
import time

import torch


def snap(repo):
    d = glob.glob(f"/vol/hf/hub/models--{repo.replace('/', '--')}/snapshots/*")
    return sorted(d)[0]


def main(repo="tiny-random/kimi-k3.1-pro", T=40, n_gen=24, seed=0, modeling_src=None):
    import pmodel
    import pblocks as PB
    import pref
    import quant as Q
    from ctx import RowCtx, chain
    import spec as SP
    path = snap(repo)
    R = {"path": path, "device": torch.cuda.get_device_name()}
    from adapter import WeightIndex
    W = WeightIndex(path)
    # 1. mxfp4 decode
    k = [x for x in W.map if x.endswith("experts.0.w1.weight_packed")][0]
    p, s = W.get(k), W.get(k.replace("_packed", "_scale"))
    mine = Q.mxfp4_dequant(p, s, torch.float32)
    try:
        from compressed_tensors.compressors.quantized_compressors.fp4_quantized import unpack_fp4_from_uint8
        ref = unpack_fp4_from_uint8(p, p.shape[0], p.shape[1] * 2, dtype=torch.float32)
        sc = Q.e8m0_to_f32(s).repeat_interleave(32, -1)
        R["mxfp4_vs_ct_maxdiff"] = float((ref * sc - mine).abs().max())
    except Exception as e:
        R["mxfp4_vs_ct"] = repr(e)[:300]
    R["mxfp4_bf16_exact"] = bool((mine.to(torch.bfloat16).float() == mine).all())
    # 2. reference
    ms = modeling_src or path
    t0 = time.time()
    ref, info = pref.full_ref(path, ms)
    R["ref_load"] = info
    g = torch.Generator().manual_seed(seed)
    V = ref.config.vocab_size
    ids = torch.randint(100, V - 100, (T + n_gen,), generator=g).cuda()
    zr = pref.ref_logits(ref, ids)  # (T+n, V) fp32
    R["ref_s"] = time.time() - t0
    # ours
    m = pmodel.PModel(path, B=1, smax=256)
    h = m.prefill(ids[:T], b=0)
    z = m.logits(h).float()
    d = (z - zr[:T]).abs()
    R["prefill_maxdiff"] = float(d.max())
    R["prefill_argmax_agree"] = float((z.argmax(-1) == zr[:T].argmax(-1)).float().mean())
    R["prefill_gap_max"] = float(pref.gaps(zr[:T], z.argmax(-1)).max())
    # plain decode: tree N=1 rows, teacher forced
    one = chain(1)
    lens = torch.full((1,), T, dtype=torch.int32, device="cuda")
    zs = []
    for i in range(n_gen):
        ctx = RowCtx.tree(one, lens, 1)
        hh = m.tree(ids[T + i:T + i + 1].view(1, 1), ctx)
        zs.append(m.logits(hh).float())
        ctx.set_accept(torch.zeros(1, dtype=torch.long, device="cuda"))
        m.commit(ctx)
        lens += 1
    zd = torch.cat(zs)
    R["decode_maxdiff"] = float((zd - zr[T:T + n_gen]).abs().max())
    R["decode_argmax_agree"] = float((zd.argmax(-1) == zr[T:T + n_gen].argmax(-1)).float().mean())
    # chain verify of 5 rows from a fresh prefill: rows = ids[T..T+4]
    m.reset()
    m.prefill(ids[:T], b=0)
    c5 = chain(5)
    lens = torch.full((1,), T, dtype=torch.int32, device="cuda")
    ctx = RowCtx.tree(c5, lens, 1)
    hh = m.tree(ids[T:T + 5].view(1, 5), ctx)
    z5 = m.logits(hh).float()
    R["chain5_maxdiff"] = float((z5 - zr[T:T + 5]).abs().max())
    # accept 3 rows, then continue with N=1 and compare to the reference at T+3
    ctx.set_accept(torch.tensor([2], device="cuda"))
    m.commit(ctx)
    lens += 3
    ctx = RowCtx.tree(one, lens, 1)
    hh = m.tree(ids[T + 3:T + 4].view(1, 1), ctx)
    R["after_commit3_maxdiff"] = float((m.logits(hh).float() - zr[T + 3:T + 4]).abs().max())
    # 3. fla vs path-walk prefill
    try:
        m.reset()
        PB.PREFILL_FLA = True
        h1 = m.prefill(ids[:T], b=0)
        S1 = [L.mix.S.clone() for L in m.layers if hasattr(L.mix, "S")]
        m.reset()
        PB.PREFILL_FLA = False
        h2 = m.prefill(ids[:T], b=0)
        S2 = [L.mix.S.clone() for L in m.layers if hasattr(L.mix, "S")]
        R["fla_vs_walk_hidden"] = float((h1.float() - h2.float()).abs().max())
        R["fla_vs_walk_state"] = max(float((a - b).abs().max()) for a, b in zip(S1, S2))
        R["fla_vs_walk_stateT"] = max(float((a - b.transpose(-1, -2)).abs().max()) for a, b in zip(S1, S2))
        PB.PREFILL_FLA = True
    except Exception as e:
        R["fla_err"] = repr(e)[:400]
    # 4. SpecEngine greedy (suffix chain only; no MTP head) vs reference greedy continuation
    m.reset()
    PB.PREFILL_FLA = False
    eng = SP.SpecEngine(m, D=0, C=4, T=0.0)
    out = eng.generate(ids[:T].tolist(), n_gen)
    o = torch.tensor(out["out"], device="cuda")
    full = torch.cat([ids[:T], o])
    zr2 = pref.ref_logits(ref, full)
    gp = pref.gaps(zr2[T - 1:T - 1 + n_gen], o)
    R["spec_greedy"] = {"tok_per_pass": out["tok_per_pass"], "gap_max": float(gp.max()), "n": int(o.numel())}
    R["summary"] = {k: v for k, v in R.items() if k not in ("ref_load",)}
    return R
