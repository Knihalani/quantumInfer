"""Dev test (one GPU) on tiny-random/glm-5.3 (native transformers glm_moe_dsa, block-fp8 32x32, DSA top-128):
our blocks (bf16 activations, exact fp8 weights) vs the HF implementation in fp32 on exactly dequantised weights.
Also unit tests: fp8 block GEMM, grouped fp8 MoE GEMM + capacity-free dispatch."""
import glob
import os
import time

import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def snap(repo, rev=None):
    d = glob.glob(f"/vol/hf/hub/models--{repo.replace('/', '--')}/snapshots/*")
    if not d:
        os.environ.pop("HF_HUB_OFFLINE", None)
        from huggingface_hub import snapshot_download
        return snapshot_download(repo, revision=rev)
    return sorted(d)[0]


def hf_fp32(path, device="cuda", nl=None):
    """native HF model (no remote code) in fp32 with every weight decoded exactly (block fp8 -> w8 * s).
    nl: keep only the first nl decoder layers (reduced-depth check on a huge checkpoint)."""
    from transformers import AutoConfig, AutoModelForCausalLM
    from adapter import WeightIndex
    import pref
    cfg = AutoConfig.from_pretrained(path)
    if nl:
        cfg.num_hidden_layers = nl
        for k in ("mlp_layer_types", "indexer_types", "layer_types"):
            if getattr(cfg, k, None):
                setattr(cfg, k, list(getattr(cfg, k))[:nl])
    if hasattr(cfg, "quantization_config"):
        del cfg.quantization_config
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        m = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    W = WeightIndex(path)
    names = dict(m.named_parameters())
    names.update(dict(m.named_buffers()))
    sd = {}
    for k in names:
        if k in W.map:
            sd[k] = pref.deq(W, k, torch.float32, device)
        elif k.endswith("experts.gate_up_proj") or k.endswith("experts.down_proj"):
            base = k.rsplit(".", 1)[0]
            E = names[k].shape[0]
            if k.endswith("gate_up_proj"):
                sd[k] = torch.stack([torch.cat([pref.deq(W, f"{base}.{e}.gate_proj.weight"),
                                                pref.deq(W, f"{base}.{e}.up_proj.weight")], 0) for e in range(E)])
            else:
                sd[k] = torch.stack([pref.deq(W, f"{base}.{e}.down_proj.weight") for e in range(E)])
    m = m.to_empty(device=device)
    miss, unexp = m.load_state_dict(sd, strict=False)
    for n, b in m.named_buffers():  # rotary inv_freq etc. (non-persistent buffers): recompute
        pass
    m.model.rotary_emb.__init__(m.config)
    m.model.rotary_emb.to(device)
    m.eval()
    return m, [x for x in miss if "rotary" not in x]


def unit_fp8():
    import quant as Q
    R = {}
    torch.manual_seed(0)
    N, K, qn, qk = 384, 512, 128, 128
    w = (torch.randn(N, K, device="cuda") * 3).to(torch.float8_e4m3fn)
    s = torch.rand(N // qn, K // qk, device="cuda") * 0.01 + 1e-3
    W = Q.fp8blk_dequant(w, s)
    for M in (1, 7, 40, 300):
        x = torch.randn(M, K, device="cuda").to(torch.bfloat16)
        y = Q.fp8blk_linear(x, w, s, qn, qk, out_dtype=torch.float32)
        yr = x.double() @ W.double().t()
        R[f"fp8_lin_M{M}_relerr"] = float((y.double() - yr).abs().max() / yr.abs().max())
    # grouped MoE + dispatch
    E, k, Rr = 8, 3, 21
    w8 = (torch.randn(E, N, K, device="cuda")).to(torch.float8_e4m3fn)
    s8 = torch.rand(E, N // qn, K // qk, device="cuda") * 0.01 + 1e-3
    x = torch.randn(Rr, K, device="cuda").to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, device="cuda")[:k] for _ in range(Rr)])
    Q.ALIGN_TRITON = True
    for R_ in (1, 5, 40):  # Triton single-program dispatch == torch dispatch
        ii = torch.stack([torch.randperm(256, device="cuda")[:8] for _ in range(R_)])
        for e0_, El_ in ((0, 256), (64, 32)):
            a = Q.moe_align(ii, El_, e0_, 16)
            b = Q.moe_align_torch(ii, El_, e0_, 16)
            R[f"align_R{R_}_e{e0_}_equal"] = all(bool((x == y).all()) for x, y in zip(a, b))
    for e0, El in ((0, E), (2, 3)):
        pr, be, po = Q.moe_align(ids, El, e0, 16)
        c = Q.moe_fp8_gemm(x, w8[e0:e0 + El].contiguous(), s8[e0:e0 + El].contiguous(), qn, qk, pr, be, 16,
                           out_dtype=torch.float32)
        err = 0.0
        cnt = 0
        for r in range(Rr):
            for j in range(k):
                e = int(ids[r, j])
                slot = int(po[r * k + j])
                if not (e0 <= e < e0 + El):
                    assert slot == -1
                    continue
                cnt += 1
                ref = x[r].double() @ Q.fp8blk_dequant(w8[e], s8[e]).double().t()
                err = max(err, float((c[slot].double() - ref).abs().max() / ref.abs().max()))
        R[f"moe_fp8_e0{e0}_relerr"] = err
        R[f"moe_fp8_e0{e0}_pairs"] = cnt
    return R


def main(repo="tiny-random/glm-5.3", T=40, T2=200, n_gen=24, seed=0, fast=False):
    import pblocks as PB
    PB.FAST = fast
    import pmodel
    import pref
    from ctx import RowCtx, chain
    import spec as SP
    R = {"device": torch.cuda.get_device_name()}
    R["unit"] = unit_fp8()
    path = snap(repo)
    R["path"] = path
    t0 = time.time()
    ref, miss = hf_fp32(path)
    R["ref_missing"] = miss[:10]
    g = torch.Generator().manual_seed(seed)
    V = ref.config.vocab_size
    ids = torch.randint(100, V - 100, (T2 + n_gen,), generator=g).cuda()
    zr_all = pref.ref_logits(ref, ids)
    R["ref_s"] = time.time() - t0
    for smax in (120, 512):  # 120 <= topk 128: dense kernel path; 512: indexer + sparse path
        m = pmodel.PModel(path, B=1, smax=smax)
        TT = T if smax < 128 else T2
        zr = pref.ref_logits(ref, ids[:TT + n_gen]) if TT != T2 else zr_all
        RR = {}
        h = m.prefill(ids[:TT], b=0)
        z = m.logits(h).float()
        RR["prefill_maxdiff"] = float((z - zr[:TT]).abs().max())
        RR["prefill_rel"] = float((z - zr[:TT]).abs().max() / zr[:TT].std())
        RR["zr_std"] = float(zr[:TT].std())
        RR["nonfinite"] = int((~torch.isfinite(z)).sum())
        RR["prefill_argmax_agree"] = float((z.argmax(-1) == zr[:TT].argmax(-1)).float().mean())
        RR["prefill_gap_max"] = float(pref.gaps(zr[:TT], z.argmax(-1)).max())
        one = chain(1)
        lens = torch.full((1,), TT, dtype=torch.int32, device="cuda")
        zs = []
        ng = min(n_gen, smax - TT - 8)
        for i in range(ng):
            ctx = RowCtx.tree(one, lens, 1)
            hh = m.tree(ids[TT + i:TT + i + 1].view(1, 1), ctx)
            zs.append(m.logits(hh).float())
            ctx.set_accept(torch.zeros(1, dtype=torch.long, device="cuda"))
            m.commit(ctx)
            lens += 1
        zd = torch.cat(zs)
        RR["decode_maxdiff"] = float((zd - zr[TT:TT + ng]).abs().max())
        RR["decode_rel"] = float((zd - zr[TT:TT + ng]).abs().max() / zr[TT:TT + ng].std())
        RR["decode_gap_max"] = float(pref.gaps(zr[TT:TT + ng], zd.argmax(-1)).max())
        m.reset()
        m.prefill(ids[:TT], b=0)
        c5 = chain(5)
        lens = torch.full((1,), TT, dtype=torch.int32, device="cuda")
        ctx = RowCtx.tree(c5, lens, 1)
        hh = m.tree(ids[TT:TT + 5].view(1, 5), ctx)
        RR["chain5_maxdiff"] = float((m.logits(hh).float() - zr[TT:TT + 5]).abs().max())
        ctx.set_accept(torch.tensor([2], device="cuda"))
        m.commit(ctx)
        lens += 3
        ctx = RowCtx.tree(one, lens, 1)
        hh = m.tree(ids[TT + 3:TT + 4].view(1, 1), ctx)
        RR["after_commit3_maxdiff"] = float((m.logits(hh).float() - zr[TT + 3:TT + 4]).abs().max())
        # exact speculative decoding: MTP chain + suffix chain, greedy, then certificate on the fp32 reference
        try:
            m.reset()
            eng = SP.SpecEngine(m, D=2 if m.mtp else 0, C=4, T=0.0)
            eng.capture(use_graph=True)
            out = eng.generate(ids[:TT].tolist(), ng)
            o = torch.tensor(out["out"], device="cuda")
            zr2 = pref.ref_logits(ref, torch.cat([ids[:TT], o]))
            gp = pref.gaps(zr2[TT - 1:TT - 1 + o.numel()], o)
            RR["spec"] = {"tok_per_pass": out["tok_per_pass"], "gap_max": float(gp.max()), "n": int(o.numel()),
                          "mtp": m.mtp is not None}
        except Exception as e:
            import traceback
            RR["spec_err"] = traceback.format_exc()[-1500:]
        R[f"smax{smax}"] = RR
        del m
        torch.cuda.empty_cache()
    R["summary"] = {k: v for k, v in R.items() if k != "unit"}
    return R


def main_tp(rank=0, world=1, repo="tiny-random/glm-5.3", T=200, n_gen=16, seed=0, shards=("ep", "ep_tp")):
    """TP/EP correctness on the multi-GPU box: every rank builds its shard; rank 0 compares with the fp32 HF
    reference (tiny model fits one GPU) and with the single-GPU engine.  Also: SpecEngine + CUDA graph across ranks,
    and token agreement across ranks."""
    import torch.distributed as dist
    import pmodel
    import pref
    import spec as SP
    path = snap(repo)
    g = torch.Generator().manual_seed(seed)
    R = {"world": world}
    ref = None
    if rank == 0:
        ref, _ = hf_fp32(path)
    def log(*a):
        print(f"[r{rank} {time.strftime('%H:%M:%S')}]", *a, flush=True)
    for shard in shards:
        log("build", shard)
        tp = {"rank": rank, "world": world, "group": None}
        m = pmodel.PModel(path, B=1, smax=512, tp=tp, expert_shard=shard, verbose=False)
        V = m.V
        ids = torch.randint(100, V - 100, (T,), generator=torch.Generator().manual_seed(seed)).cuda()
        log("prefill")
        h = m.prefill(ids, b=0)
        z = m.logits(h).float()
        torch.cuda.synchronize()
        log("prefill done; eager spec")
        eng = SP.SpecEngine(m, D=2 if m.mtp else 0, C=4, T=0.0)
        m.reset()
        out0 = eng.generate(ids.tolist(), n_gen)
        torch.cuda.synchronize()
        log("eager spec done", out0["passes"], "; capture")
        m.reset()
        eng.capture(use_graph=True)
        log("captured")
        out = eng.generate(ids.tolist(), n_gen)
        torch.cuda.synchronize()
        log("graph spec done", out["passes"])
        o = torch.tensor(out["out"], device="cuda")
        allo = [torch.zeros_like(o) for _ in range(world)]
        dist.all_gather(allo, o)
        RR = {"ranks_agree": all(bool((a == o).all()) for a in allo), "tok_per_pass": out["tok_per_pass"],
              "graph_eq_eager": out["out"] == out0["out"]}
        if rank == 0:
            zr = pref.ref_logits(ref, ids)
            RR["prefill_maxdiff"] = float((z - zr).abs().max())
            RR["prefill_gap_max"] = float(pref.gaps(zr, z.argmax(-1)).max())
            zr2 = pref.ref_logits(ref, torch.cat([ids, o]))
            RR["spec_gap_max"] = float(pref.gaps(zr2[T - 1:T - 1 + o.numel()], o).max())
        R[shard] = RR
        del m, eng
        torch.cuda.empty_cache()
    return R


def main_dbg(repo="tiny-random/glm-5.3", T=24, seed=0, smax=120):
    """per-layer / per-module comparison of our prefill with the fp32 HF forward."""
    import pmodel
    from blocks import rms
    import pblocks as PB
    from ctx import RowCtx
    path = snap(repo)
    ref, _ = hf_fp32(path)
    ids = torch.randint(100, ref.config.vocab_size - 100, (T,), generator=torch.Generator().manual_seed(seed)).cuda()
    cap = {}

    def hk(name):
        def f(mod, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            cap[name] = (inp[0].detach().float()[0] if isinstance(inp, tuple) and len(inp) and torch.is_tensor(inp[0])
                         else None, o.detach().float()[0] if o.dim() == 3 else o.detach().float())
            if isinstance(out, tuple) and len(out) > 2 and torch.is_tensor(out[2]):
                cap[name + "_topk"] = out[2].detach()[0]
        return f
    for i, L in enumerate(ref.model.layers):
        L.self_attn.register_forward_hook(hk(f"attn{i}"))
        L.mlp.register_forward_hook(hk(f"mlp{i}"))
        L.register_forward_hook(hk(f"layer{i}"))
    with torch.no_grad():
        ref(input_ids=ids[None], use_cache=False)
    m = pmodel.PModel(path, B=1, smax=smax)
    R = {}
    ctx = RowCtx("prefill", b=0, pos0=0)
    x = m.embed[ids]

    def rel(a, b):
        return round(float((a.float() - b).abs().max() / (b.abs().max() + 1e-12)), 5)
    with torch.no_grad():
        for i, L in enumerate(m.layers):
            h = rms(x, L.n1, L.eps, L.off)
            a = L.mix.prefill(h, ctx)
            ai, ao = cap[f"attn{i}"]
            if f"attn{i}_topk" in cap and getattr(ctx, "_topk", None) and "cur" in ctx._topk and T > 128:
                tr, to = cap[f"attn{i}_topk"].long(), ctx._topk["cur"].long()
                Sx = tr.shape[0]
                mr = torch.zeros(Sx, Sx + 1, dtype=torch.bool, device=tr.device).scatter_(1, tr.clamp(max=Sx), True)[:, :Sx]
                mo_ = torch.zeros(Sx, Sx + 1, dtype=torch.bool, device=tr.device).scatter_(1, to.clamp(max=Sx), True)[:, :Sx]
                causal = torch.ones(Sx, Sx, dtype=torch.bool, device=tr.device).tril()
                mr, mo_ = mr & causal, mo_ & causal
                R[f"attn{i}_topk_rows_identical"] = float((mr == mo_).all(-1).float().mean())
                R[f"attn{i}_topk_sym_diff_max"] = int((mr ^ mo_).sum(-1).max())
            R[f"attn{i}_in"] = rel(h, ai) if ai is not None else None
            R[f"attn{i}_out"] = rel(a, ao)
            x = x + a
            h2 = rms(x, L.n2, L.eps, L.off)
            # feed the reference's own mlp input to isolate the MLP
            mi, mo = cap[f"mlp{i}"]
            R[f"mlp{i}_in"] = rel(h2, mi)
            R[f"mlp{i}_out_own_input"] = rel(L.mlp(mi.to(torch.bfloat16)), mo)
            x = x + L.mlp(h2)
            R[f"layer{i}"] = rel(x, cap[f"layer{i}"][1])
    return R


def main_real(rank=0, world=1, model="/vol/hf/hub/models--zai-org--GLM-5.3/snapshots/ba32f8c19c8738e2c57c71798c601d477a7bf844",
              nl=4, T=64, seed=0, shard="ep", fast=False):
    """reduced-depth check on the REAL checkpoint (first nl layers + final norm + head), TP/EP over the ranks, vs
    the HF fp32 model with the same nl layers on rank 0.  Also times weight loading."""
    import torch.distributed as dist
    import pmodel
    import pref
    import pblocks as PB
    PB.FAST = fast
    t0 = time.time()
    m = pmodel.PModel(model, B=1, smax=256, tp={"rank": rank, "world": world, "group": None}, expert_shard=shard,
                      layers=range(nl), load_mtp=False, verbose=(rank == 0))
    R = {"load_s": time.time() - t0, "world": world, "nl": nl, "mem_gb": torch.cuda.memory_allocated() / 1e9,
         "weight_bytes": m.weight_bytes()}
    ids = torch.randint(1000, 100000, (T,), generator=torch.Generator().manual_seed(seed)).cuda()
    with torch.no_grad():
        h = m.prefill(ids, b=0)
        z = m.logits(h).float().cpu()
    del m
    torch.cuda.empty_cache()
    dist.barrier()
    if rank == 0:
        t1 = time.time()
        ref, miss = hf_fp32(model, nl=nl)
        R["ref_missing"] = miss[:10]
        zr = pref.ref_logits(ref, ids).cpu()
        R["ref_s"] = time.time() - t1
        R["rel_maxdiff"] = float((z - zr).abs().max() / zr.std())
        R["argmax_agree"] = float((z.argmax(-1) == zr.argmax(-1)).float().mean())
        R["gap_max"] = float(pref.gaps(zr, z.argmax(-1)).max())
        R["zr_std"] = float(zr.std())
    dist.barrier()
    return R
