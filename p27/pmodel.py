"""Lane P27: parallel decoder for the one engine.  Spec inference (adapter extension), residual wiring schemes,
tensor / expert parallel loading, vocab-sharded head.  Exposes the same interface as gpu/engine/model.Model
(prefill / tree / commit / logits / final / reset / blocks / mtp), so the core SpecEngine, the record sampler and
batched decoding run on it unchanged.  Nothing here branches on a model name: the layer types are inferred from the
weight names and config keys (generic rules), facts not in the config come from adapter.FAMILY-style data.

Residual schemes (declared from config):
  standard   x += mix(norm1(x)); x += mlp(norm2(x))
  attn_res   block attention residuals (config attn_res_block_size): every layer reads a softmax-weighted mix of the
             block snapshots taken every `block` layers and the running in-block sum (Kimi AttnRes); see _ares().
"""
import json
import os
import re

import torch
import torch.nn.functional as F

import blocks as Bk
from adapter import WeightIndex
from blocks import rms, LINEAR
from ctx import RowCtx
import pblocks as PB

BF = torch.bfloat16


# ------------------------------------------------------------------------------------------- spec inference
def _act(tc):
    a = tc.get("hidden_act", "silu")
    if a == "situ":
        return ["situ", float(tc.get("activation_situ_beta") or 1.0), tc.get("activation_situ_linear_beta")]
    assert a == "silu", a
    return ["silu"]


def _qfmt(W, key_base):
    if W.has(key_base + ".weight_packed"):
        return "mxfp4"
    if W.has(key_base + ".weight_scale_inv"):
        return "fp8blk"
    return "bf16"


def build_spec_ext(path):
    cfg = json.load(open(os.path.join(path, "config.json")))
    tc = cfg.get("text_config", cfg)
    W = WeightIndex(path)
    _get = W.get

    def get_here(name, device=None, shard=None):  # safetensors "cuda" means cuda:0; load onto this rank's device
        return _get(name, device=device or f"cuda:{torch.cuda.current_device()}", shard=shard)
    W.get = get_here
    pre = None
    for k in W.map:
        m = re.match(r"(.*?)layers\.0\.", k)
        if m and "mtp" not in k and "vision" not in k and "visual" not in k:
            if pre is None or len(m.group(1)) < len(pre):
                pre = m.group(1)
    nl = tc["num_hidden_layers"]
    d = tc["hidden_size"]
    eps = tc["rms_norm_eps"]
    act = _act(tc)
    lac = tc.get("linear_attn_config") or {}
    layers = []
    for i in range(nl):
        lp = f"{pre}layers.{i}."
        L = {"prefix": lp, "norm1": lp + "input_layernorm.weight", "norm2": lp + "post_attention_layernorm.weight"}
        a = lp + "self_attn."
        L["mixer"] = _mixer_spec(tc, W, a, eps, lac, i)
        L["mlp"] = _mlp_spec(tc, W, lp, act, eps, i)
        if W.has(lp + "self_attention_res_proj.weight"):
            L["ares"] = {"n1": lp + "self_attention_res_norm.weight", "p1": lp + "self_attention_res_proj.weight",
                         "n2": lp + "mlp_res_norm.weight", "p2": lp + "mlp_res_proj.weight"}
        layers.append(L)
    nm = tc.get("num_nextn_predict_layers") or 0
    mtp = None
    if nm and W.has(f"{pre}layers.{nl}.eh_proj.weight"):
        lp = f"{pre}layers.{nl}."  # DeepSeek-style MTP layer appended after the decoder stack
        mtp = {"fc": lp + "eh_proj.weight", "norm_emb": lp + "enorm.weight", "norm_hid": lp + "hnorm.weight",
               "norm": lp + "shared_head.norm.weight",
               "layers": [{"prefix": lp, "norm1": lp + "input_layernorm.weight",
                           "norm2": lp + "post_attention_layernorm.weight",
                           "mixer": _mixer_spec(tc, W, lp + "self_attn.", eps, lac, nl),
                           "mlp": _mlp_spec(tc, W, lp, act, eps, nl)}]}
    head = [k for k in W.map if k.endswith("lm_head.weight")]
    spec = {"d": d, "vocab": tc["vocab_size"], "eps": eps, "norm_offset": 0.0, "prefix": pre, "layers": layers,
            "embed": pre + "embed_tokens.weight", "final_norm": pre + "norm.weight",
            "head": head[0] if head else pre + "embed_tokens.weight", "model_type": tc.get("model_type"),
            "residual": "standard", "qblock": (cfg.get("quantization_config") or tc.get("quantization_config") or
                                                {}).get("weight_block_size")}
    if mtp:
        spec["mtp"] = mtp
    if tc.get("attn_res_block_size"):
        spec["residual"] = "attn_res"
        spec["ares_block"] = tc["attn_res_block_size"]
        spec["ares_out"] = {"n": pre + "output_attn_res_norm.weight", "p": pre + "output_attn_res_proj.weight"}
    return spec, W, cfg


def _rope_of(tc):
    rp = tc.get("rope_parameters") or {}
    theta = rp.get("rope_theta", tc.get("rope_theta", 10000.0))
    rt = rp.get("rope_type", "default")
    rs = tc.get("rope_scaling")
    scaling = None
    if rt not in ("default", None) or (rs and rs.get("rope_type", rs.get("type")) not in ("default", None)):
        scaling = rs or rp
    style = "interleave" if tc.get("rope_interleave", True) else "half"
    return {"theta": float(theta), "style": style, "scaling": scaling}


def _mixer_spec(tc, W, a, eps, lac, i):
    if W.has(a + "f_a_proj.weight") and W.has(a + "A_log"):
        if not lac.get("num_heads"):  # Kimi-Linear configs: flat linear_* keys instead of linear_attn_config
            lac = {"num_heads": tc["linear_num_heads"], "head_dim": tc["linear_head_dim"],
                   "short_conv_kernel_size": tc.get("linear_conv_kernel_dim", 4)}
        return {"type": "kda", "prefix": a, "heads": lac["num_heads"], "head_dim": lac["head_dim"],
                "conv": lac.get("short_conv_kernel_size", 4), "lower_bound": lac.get("gate_lower_bound"), "eps": eps}
    if W.has(a + "kv_a_proj_with_mqa.weight"):
        # Kimi-Linear's MLA layers are NoPE (the HF reference never rotates k_rot); others opt in via mla_use_nope
        rope = None if tc.get("mla_use_nope", tc.get("model_type") == "kimi_linear") else _rope_of(tc)
        dq = tc["qk_nope_head_dim"] + tc["qk_rope_head_dim"]
        scale = dq ** -0.5
        if rope and rope["scaling"] and rope["scaling"].get("mscale_all_dim"):
            import math
            f = rope["scaling"]["factor"]
            ms = 0.1 * rope["scaling"]["mscale_all_dim"] * math.log(f) + 1.0 if f > 1 else 1.0
            scale = scale * ms * ms
        ix = None
        if tc.get("index_topk"):
            own = W.has(a + "indexer.wk.weight")
            ix = {"own": own, "topk": tc["index_topk"], "heads": tc.get("index_n_heads"),
                  "dim": tc.get("index_head_dim")}
        return {"type": "mla", "prefix": a, "heads": tc["num_attention_heads"], "qk_nope": tc["qk_nope_head_dim"],
                "qk_rope": tc["qk_rope_head_dim"], "v_head": tc["v_head_dim"], "kv_lora": tc["kv_lora_rank"],
                "q_lora": tc.get("q_lora_rank"), "gate": W.has(a + "g_proj.weight"), "rope": rope, "eps": eps,
                "scale": scale, "indexer": ix}
    raise NotImplementedError(f"layer {i}: unknown mixer at {a}")


def _mlp_spec(tc, W, lp, act, eps, i):
    for mp in ("block_sparse_moe.", "mlp.", "feed_forward."):
        mo = lp + mp
        rn = "gate" if W.has(mo + "gate.weight") else "router"  # router module name (Jamba: router)
        if W.has(mo + rn + ".weight") and (W.has(mo + "experts.0.w1.weight_packed") or
                                          W.has(mo + "experts.0.gate_proj.weight") or W.has(mo + "experts.0.w1.weight")):
            E = tc.get("num_experts") or tc.get("n_routed_experts") or tc.get("num_local_experts")
            # correction bias lives on the router (DeepSeek) or beside it (MiniMax-M2)
            rb = next((n for n in (rn + ".e_score_correction_bias", "e_score_correction_bias") if W.has(mo + n)), None)
            ek = "experts"
            names = (["w1", "w3", "w2"] if (W.has(mo + "experts.0.w1.weight") or W.has(mo + "experts.0.w1.weight_packed"))
                     else ["gate_proj", "up_proj", "down_proj"])
            m = {"type": "moe", "prefix": mo, "n_experts": E,
                 "top_k": tc.get("num_experts_per_token") or tc.get("num_experts_per_tok"),
                 "score": (tc.get("moe_router_activation_func") or tc.get("scoring_func") or
                           ("sigmoid" if rb else "softmax")),
                 "renorm": bool(tc.get("moe_renormalize", tc.get("norm_topk_prob", tc.get("model_type") != "jamba"))),
                 "routed_scale": float(tc.get("routed_scaling_factor") or 1.0), "router": rn,
                 "router_bias": rb is not None, "router_bias_name": rb,
                 "n_group": tc.get("num_expert_group") or tc.get("n_group") or 1, "topk_group": tc.get("topk_group", 1),
                 "experts_key": ek, "expert_names": names, "expert_format": _qfmt(W, f"{mo}{ek}.0.{names[0]}"),
                 "act": act, "eps": eps}
            if W.has(mo + "routed_expert_down_proj.weight"):
                m["latent"] = {"down": "routed_expert_down_proj.weight", "up": "routed_expert_up_proj.weight",
                               "norm": "routed_expert_norm.weight" if W.has(mo + "routed_expert_norm.weight") else None}
            for sp in ("shared_experts.", "shared_expert."):
                if W.has(mo + sp + "gate_proj.weight"):
                    m["shared"] = {"prefix": sp, "gate": "gate_proj.weight", "up": "up_proj.weight",
                                   "down": "down_proj.weight"}
                    if W.has(mo + "shared_expert_gate.weight"):
                        m["shared"]["gate_w"] = "shared_expert_gate.weight"
            m["names"] = sorted(k for k in W.map if k.startswith(mo) and not k.endswith("inv_freq"))
            return m
    if W.has(lp + "mlp.gate_proj.weight"):
        return {"type": "dense_glu_act", "prefix": lp + "mlp.", "gate": "gate_proj.weight", "up": "up_proj.weight",
                "down": "down_proj.weight", "act": act}
    raise NotImplementedError(f"layer {i}: unknown MLP at {lp}")


def _first(W, base):
    for suf in (".weight", ".weight_packed"):
        if W.has(base + suf):
            return base + suf
    return base + ".weight"


# ------------------------------------------------------------------------------------------- model
class PLayer:
    def __init__(self, L, W, g, idx):
        self.idx = idx
        self.n1 = PB.full_w(W, L["norm1"])
        self.n2 = PB.full_w(W, L["norm2"])
        self.mix = Bk.make(L["mixer"], W, g)
        self.mlp = Bk.make(L["mlp"], W, g)
        self.g = g
        self.eps, self.off = g["eps"], g["norm_offset"]
        self.ares = None
        if "ares" in L:
            a = L["ares"]
            # score weight = norm.weight * proj.weight (fp32), exactly as the reference forms it
            self.ares = ((W.get(a["n1"]).float() * W.get(a["p1"]).float().reshape(-1)),
                         (W.get(a["n2"]).float() * W.get(a["p2"]).float().reshape(-1)))


def _ares(prefix, blocks_, sw, eps):
    """attention residual over depth: v = [blocks..., prefix] (R, nb+1, d); softmax over rmsnorm(v) . sw."""
    v = torch.stack(blocks_ + [prefix], 1).float()
    k = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps)
    p = (k * sw).sum(-1).softmax(-1)
    return torch.matmul(p[:, None], v)[:, 0].to(prefix.dtype)


LAYER_THREADS = 4


class _GatherHead:
    def __init__(self, w, g):
        self.w, self.g = w, g

    def lin(self, x):
        return PB.all_gather_last(F.linear(x, self.w), self.g)

    def nbytes(self):
        return self.w.numel() * self.w.element_size()


class PModel:
    def __init__(self, path, B=1, smax=4096, tp=None, expert_shard="ep", layers=None, verbose=True, load_mtp=True):
        import time
        t0 = time.time()
        spec, W, cfg = build_spec_ext(path)
        self.spec, self.path, self.cfg = spec, path, cfg
        self.Widx, self.head_name = W, spec["head"]
        self._draft_heads = {}
        self.tp = tp or {"rank": 0, "world": 1, "group": None}
        if spec.get("qblock"):
            PB.QBLOCK.update(qn=spec["qblock"][0], qk=spec["qblock"][1])
        Bk.ALLREDUCE = PB.all_reduce  # core hook: core Layer (MTP head) all-reduces partial outputs
        self.g = {"eps": spec["eps"], "norm_offset": spec["norm_offset"], "tp": self.tp}
        for L in spec["layers"] + (spec["mtp"]["layers"] if spec.get("mtp") else []):
            if L["mlp"]["type"] == "moe":
                L["mlp"]["shard"] = expert_shard
        self.embed = W.get(spec["embed"])
        r, w = self.tp["rank"], self.tp["world"]
        self.head_shard = W.get(spec["head"], shard=(0, r, w)) if w > 1 else W.get(spec["head"])
        # `head` is what the core's proposers multiply by (blocks.LINEAR(h, m.head)): a vocab-sharded head that
        # all-gathers, so every rank sees the same full-vocabulary logits (identical drafts on every rank)
        self.head = _GatherHead(self.head_shard, self.g) if w > 1 else self.head_shard
        self.fnorm = W.get(spec["final_norm"])
        rng = range(len(spec["layers"])) if layers is None else layers
        # layers are read concurrently (I/O bound; each expert set uses its own reader threads); collectives
        # (EP -> TP expert re-layout) run afterwards in layer order on every rank
        from concurrent.futures import ThreadPoolExecutor
        dev = torch.cuda.current_device()
        done = [0]

        def build(i):
            torch.cuda.set_device(dev)
            Ly = PLayer(spec["layers"][i], W, self.g, i)
            done[0] += 1
            if verbose and self.tp["rank"] == 0 and done[0] % 8 == 0:
                print(f"  {done[0]} layers loaded {time.time() - t0:.0f}s  mem {torch.cuda.memory_allocated() / 1e9:.1f} GB",
                      flush=True)
            return Ly
        with ThreadPoolExecutor(LAYER_THREADS) as ex:
            self.layers = list(ex.map(build, list(rng)))
        self.read_s = time.time() - t0
        for Ly in self.layers:
            if getattr(Ly.mlp, "_pending_tp", None):
                Ly.mlp.ex.ep_to_tp(Ly.mlp._pending_tp)
                Ly.mlp._pending_tp = None
        torch.cuda.empty_cache()
        self.residual = spec["residual"]
        if self.residual == "attn_res":
            self.ablock = spec["ares_block"]
            ao = spec["ares_out"]
            self.ares_out = W.get(ao["n"]).float() * W.get(ao["p"]).float().reshape(-1)
        self.mtp = None
        if load_mtp and spec.get("mtp"):
            from model import MTPHead
            self.mtp = MTPHead(spec["mtp"], W, self)
            for Ly in self.mtp.layers:
                if getattr(Ly.mlp, "_pending_tp", None):
                    Ly.mlp.ex.ep_to_tp(Ly.mlp._pending_tp)
                    Ly.mlp._pending_tp = None
        W.close()
        torch.cuda.empty_cache()
        self.d, self.V = spec["d"], spec["vocab"]
        self.load_s = time.time() - t0
        self.alloc(B, smax)

    # ---- state
    def alloc(self, B, smax):
        self.B, self.smax = B, smax
        for L in self.layers:
            L.mix.alloc(B, smax)
        if self.mtp:
            self.mtp.alloc(B, smax)

    def reset(self, b=None):
        for L in self.layers:
            L.mix.reset(b)
        if self.mtp:
            for L in self.mtp.layers:
                L.mix.reset(b)

    def blocks(self):
        return [L.mix for L in self.layers]

    def fork(self, src, dst, L):
        """copy user src's committed state (positions < L) into users dst: one prefill, many worlds."""
        for Ly in self.layers:
            m = Ly.mix
            if hasattr(m, "cache"):
                m.fork(src, dst, L)
            else:
                m.fork(src, dst)

    def weight_bytes(self):
        n = 0
        for L in self.layers:
            for blk in (L.mix, L.mlp):
                for v in blk.weights().values():
                    n += v.numel() * v.element_size() if isinstance(v, torch.Tensor) else v.nbytes()
            if hasattr(L.mlp, "ex"):
                n += L.mlp.ex.nbytes()
        return n

    def state_bytes(self):
        return sum(L.mix.state_bytes() for L in self.layers)

    # ---- forward
    def _stack(self, x, ctx, fn):
        AR = PB.all_reduce
        if self.residual == "standard":
            if PB.FAST and x.dtype == BF:
                from kernels import rms_fused  # residual add + RMSNorm in one kernel (x updated in place)
                x = x.contiguous().clone()
                pend = None
                for L in self.layers:
                    h = rms_fused(x, L.n1, L.eps, L.off, y=pend)
                    a = AR(getattr(L.mix, fn)(h, ctx), self.g)
                    h2 = rms_fused(x, L.n2, L.eps, L.off, y=a)
                    pend = AR(L.mlp(h2), self.g)
                return x + pend
            for L in self.layers:
                x = x + AR(getattr(L.mix, fn)(rms(x, L.n1, L.eps, L.off), ctx), self.g)
                x = x + AR(L.mlp(rms(x, L.n2, L.eps, L.off)), self.g)
            return x
        # attn_res (reference: KimiDecoderLayer._forward_attn_residual)
        blocks_ = []
        prefix = x
        for L in self.layers:
            h = _ares(prefix, blocks_, L.ares[0], L.eps) if blocks_ else prefix
            if L.idx % self.ablock == 0:
                blocks_.append(prefix)
                prefix = None
            a = AR(getattr(L.mix, fn)(rms(h, L.n1, L.eps, L.off), ctx), self.g)
            prefix = a if prefix is None else prefix + a
            h = _ares(prefix, blocks_, L.ares[1], L.eps)
            m = AR(L.mlp(rms(h, L.n2, L.eps, L.off)), self.g)
            prefix = prefix + m
        return _ares(prefix, blocks_, self.ares_out, self.g["eps"])

    def final(self, x):
        return PB.rmsn(x, self.fnorm, self.g["eps"], self.g["norm_offset"])

    def logits(self, h):
        return PB.all_gather_last(F.linear(h, self.head_shard), self.g)

    def draft_head(self, n):
        """vocab-truncated proposer head: only the first n token ids are draftable; verification still uses logits()."""
        if not n or n >= self.V:
            return self.head
        w = self.tp["world"]
        assert n % w == 0, (n, w)
        if n not in self._draft_heads:
            c = n // w
            a = self.tp["rank"] * c
            sub = self.Widx.get_row_range(self.head_name, a, a + c)
            self._draft_heads[n] = _GatherHead(sub, self.g) if w > 1 else sub
        return self._draft_heads[n]

    @torch.no_grad()
    def prefill(self, toks, b=0, pos0=0, chunk=8192, keep_hidden=True):
        outs = []
        T = toks.shape[0]
        for s in range(0, T, chunk):
            t = toks[s:s + chunk]
            ctx = RowCtx("prefill", b=b, pos0=pos0 + s)
            h = self.final(self._stack(self.embed[t], ctx, "prefill"))
            outs.append(h if keep_hidden else h[-1:])
        return torch.cat(outs, 0)

    def tree(self, tok, ctx):
        h = self.final(self._stack(self.embed[tok.reshape(-1)], ctx, "tree"))
        return h

    def commit(self, ctx):
        for L in self.layers:
            L.mix.commit(ctx)
