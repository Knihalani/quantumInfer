"""Generic blocks + registry.  A block is one reusable layer type; the adapter (adapter.py) maps every layer of a
model onto registered blocks.  See API.txt for the contract.

Every mixer block implements three entry points over a RowCtx (ctx.py):
  prefill(x, ctx)   T contiguous rows of ONE user (ctx.b), positions ctx.pos0.. ; updates committed state.
  tree(x, ctx)      B*N tree rows (parents ctx.par); must NOT change committed state (may stash scratch on self).
  commit(ctx)       commit the accepted path ctx.acc_path (B, MAXL) / ctx.acc_len (B,) of the last tree() call.
State is allocated by alloc(B, Smax) and is fully owned by the block; state_bytes() reports it.
"""
import math

import torch
import torch.nn.functional as F

from dev import DEV, CUDA, sync  # noqa: F401
from kernels import (gdn_paths, tree_attn_merge, conv_tree, gdn_gate, gated_rms, qk_norm_rope, mm_f32out, split_hilo,
                     attn32_cache_partials, attnhl_cache_partials)

BF = torch.bfloat16
REGISTRY = {}
ACT = torch.bfloat16  # activation dtype: bf16 (as published engines) or fp32 ("f32a": fp32-faithful mode)
PREFILL_GDN = "fla" if CUDA else "recurrent"  # "fla": chunked WY kernels (bf16 tensor-core products); "recurrent": fp32 sequential walk
KV_HILO = False  # f32a: store the fp32 K/V cache as exact bf16 hi+lo pairs and attend with bf16 tensor cores
FUSED_GLUE = CUDA  # Triton glue kernels for tree rows (conv window, gates, gated norm); False = torch reference ops


def register(name):
    def deco(cls):
        REGISTRY[name] = cls
        cls.kind = name
        return cls
    return deco


def ALLREDUCE(y, g):
    """Tensor-parallel hook: sharded blocks return partial sums; P27 replaces this (identity on one GPU)."""
    return y


def set_precision(p):
    """"bf16": bf16 activations (fast; what vLLM/SGLang compute).  "f32a": fp32 activations everywhere (residual
    stream, norms, RoPE, KV cache, conv state, attention, recurrence), the published bf16 weights unchanged; every GEMM
    is x = hi + lo (two bf16 rows, |x - hi - lo| <= 2^-16 |x|) times the bf16 weight with fp32 accumulation and fp32
    output -> the fp32 reference computation up to ~2^-16 relative activation splitting and accumulation order.  At
    decode the GEMMs are weight-bandwidth bound, so the doubled rows are nearly free.  Call before Model()."""
    global ACT, PREFILL_GDN
    ACT = torch.float32 if p == "f32a" else torch.bfloat16
    PREFILL_GDN = "recurrent" if (p == "f32a" or not CUDA) else "fla"


_MM_OUT = None


def _mm_f32(a, w):
    global _MM_OUT
    if _MM_OUT is None:
        try:
            torch.mm(a[:1], w[:8].t(), out_dtype=torch.float32)
            _MM_OUT = True
        except Exception:  # noqa  (torch < 2.8: no fp32-output bf16 GEMM in torch -> Triton kernel)
            _MM_OUT = False
    if _MM_OUT:
        return torch.mm(a, w.t(), out_dtype=torch.float32)
    if a.shape[0] <= 128:
        return mm_f32out(a, w)
    return torch.cat([mm_f32out(a[i:i + 128], w) for i in range(0, a.shape[0], 128)], 0)


def lin_f32(x, w):
    """fp32 x times bf16 w -> fp32 (hi/lo split of x, fp32 accumulation and output)."""
    R = x.shape[0]
    if not x.is_cuda or w.dtype == torch.float32:  # CPU, or fp32 (multiplier-folded) weight: plain fp32 GEMM
        return F.linear(x, w.float())
    if R > 64:
        _mm_f32(x[:1].to(torch.bfloat16), w[:8])  # resolves _MM_OUT
        if not _MM_OUT:  # no fp32-output bf16 GEMM in this torch: fp32 GEMM (TF32 off), CUDA cores
            return F.linear(x, w.float())
    if x.stride(-1) != 1:
        x = x.contiguous()
    y = _mm_f32(split_hilo(x), w)  # one kernel writes [hi; lo]
    return y[:R] + y[R:]


def CAT_ROWS(ws):
    """Row-concatenate weights for a fused projection (P27 R3).  Plain tensors -> torch.cat; coded weights (objects
    with .lin) must provide a classmethod/staticmethod cat_rows(list) returning one object with .lin (e.g. a
    multi-segment QWeight).  Pluggable: a plug-in may replace blocks.CAT_ROWS."""
    if all(isinstance(w, torch.Tensor) for w in ws):
        return torch.cat(ws, 0).contiguous()
    f = getattr(type(next(w for w in ws if not isinstance(w, torch.Tensor))), "cat_rows", None)
    if f is None:
        raise NotImplementedError("fused projection over coded weights without a cat_rows(): " + repr(type(ws[0])))
    return f(ws)


def LINEAR(x, w):
    """Weight-coding hook: every block GEMM goes through here.  w is a bf16 tensor, or an object with .lin(x)
    (a coded weight, e.g. wcode.C12Weight) -- the code decides how to multiply.  fp32 x -> fp32-faithful GEMM."""
    if x.dtype == torch.float32:
        if not isinstance(w, torch.Tensor):
            raise NotImplementedError("f32a precision with coded weights (decode them first)")
        return lin_f32(x, w)
    if isinstance(w, torch.Tensor):
        return F.linear(x, w)
    return w.lin(x)


def make(spec, W, gspec):
    return REGISTRY[spec["type"]](spec, W, gspec)


def layer_norm(x, w, b, eps):
    """LayerNorm in fp32 (mean-subtracting; Cohere / Starcoder 2), output in the input dtype."""
    return F.layer_norm(x.float(), (x.shape[-1],), w.float(), None if b is None else b.float(), eps).to(x.dtype)


def rms(x, w, eps, offset):
    """offset 1.0: (x_n * (1 + w)).to(dtype) (Qwen3.5 / Gemma style); 0.0: w * x_n.to(dtype) (Llama style)."""
    xf = x.float()
    xn = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if offset:
        return (xn * (offset + w.float())).to(x.dtype)
    return w * xn.to(x.dtype)


MOE_GROUPED = True  # bf16 fused experts on CUDA: grouped Triton GEMM (kernels.moe_bf16_gemm)
MOE_FUSED_EPI = True  # grouped path: silu*up fused into the gate_up GEMM epilogue + one-kernel weighted combine
MOE_ROUTER_FUSED = True  # grouped path: softmax/sigmoid + bias + top-k + renorm in one kernel (kernels.moe_router)

class Rope:
    """Non-interleaved (rotate_half) RoPE on the first `rot` dims of each head; text-only mRoPE (t = h = w
    positions) reduces exactly to this."""
    _cache = {}

    def __init__(self, rope, smax, device=DEV):
        key = (rope["theta"], rope["rot"], smax, rope.get("type"), tuple(rope.get("inv_freq", ())))
        if key not in Rope._cache:
            if "inv_freq" in rope:  # HF RoPE variant (llama3 / yarn / linear ...), computed by transformers itself
                inv = torch.tensor(rope["inv_freq"], dtype=torch.float)
            else:
                inv = 1.0 / (rope["theta"] ** (torch.arange(0, rope["rot"], 2, dtype=torch.float) / rope["rot"]))
            sc = rope.get("attn_scale", 1.0)
            fr = torch.arange(smax, dtype=torch.float)[:, None] * inv[None]
            emb = torch.cat([fr, fr], -1)
            cos, sin = emb.cos() * sc, emb.sin() * sc
            Rope._cache[key] = (cos.to(BF).to(device), sin.to(BF).to(device), cos.to(device), sin.to(device))
        self.cos, self.sin, self.cos32, self.sin32 = Rope._cache[key]
        self.rot = rope["rot"]
        self.inter = bool(rope.get("interleave"))  # GLM: pairs (2j, 2j+1) rotate with frequency j

    def __call__(self, x, pos):
        """x (R, H, hd) bf16 or fp32, pos (R,) long."""
        f32 = x.dtype == torch.float32
        c = (self.cos32 if f32 else self.cos)[pos][:, None]
        s = (self.sin32 if f32 else self.sin)[pos][:, None]
        r = self.rot
        xr, xp = x[..., :r], x[..., r:]
        h = r // 2
        if self.inter:
            c, s = c[..., :h].repeat_interleave(2, -1), s[..., :h].repeat_interleave(2, -1)
            rh = torch.stack((-xr[..., 1::2], xr[..., 0::2]), -1).flatten(-2)
        else:
            rh = torch.cat([-xr[..., h:], xr[..., :h]], -1)
        y = xr * c + rh * s
        return torch.cat([y, xp], -1) if xp.shape[-1] else y


@register("dense_glu")
class DenseGLU:
    def __init__(self, s, W, g):
        p = s["prefix"]
        if W.has(p + "gate_up_proj.weight"):  # fused [gate; up] rows (Phi-3, GLM-4)
            if g["tp"]["world"] > 1:
                raise NotImplementedError("fused gate_up_proj under tensor parallelism")
            self.wgu = W.get(p + "gate_up_proj.weight")
        else:
            self.wgu = CAT_ROWS([W.get(p + "gate_proj.weight"), W.get(p + "up_proj.weight")])
        self.wd = W.get(p + "down_proj.weight")
        self.inter = self.wd.shape[1]
        self.clamp = s.get("clamp")
        a = s.get("act", "silu")
        self.act = {"silu": F.silu, "gelu": F.gelu,
                    "gelu_pytorch_tanh": lambda t: F.gelu(t, approximate="tanh")}[a]

    def __call__(self, x):
        gu = LINEAR(x, self.wgu)
        if self.clamp:
            al, lim = self.clamp
            g, u = gu[:, :self.inter].clamp(max=lim), gu[:, self.inter:].clamp(-lim, lim)
            return LINEAR((u + 1) * (g * torch.sigmoid(g * al)), self.wd)
        return LINEAR(self.act(gu[:, :self.inter]) * gu[:, self.inter:], self.wd)

    def weights(self):
        return {"wgu": self.wgu, "wd": self.wd}


FP4_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def mxfp4_dequant(blocks, scales, dtype=torch.bfloat16, lut=None):
    """OCP MXFP4 (gpt-oss checkpoint layout): blocks (E, out, G, 16) uint8 = two e2m1 codes per byte (low nibble
    first), scales (E, out, G) uint8 = shared exponent + 127 per 32 values.  Returns (E, in=G*32, out)."""
    if lut is None:  # callers inside a CUDA graph pass a resident LUT (no host->device copy during capture)
        lut = torch.tensor(FP4_E2M1, dtype=dtype, device=blocks.device)
    b = blocks.to(torch.uint8)
    v = torch.stack([lut[(b & 0x0F).long()], lut[(b >> 4).long()]], -1).flatten(-2)  # (E, out, G, 32)
    v = torch.ldexp(v, (scales.to(torch.int32) - 127)[..., None].to(v.device)).to(dtype)
    return v.flatten(-2).transpose(1, 2).contiguous()


class MXFP4Experts:
    """packed MXFP4 expert stack (resident at ~4.25 bits/weight); item e = dense (in, out) bf16, exact."""

    def __init__(self, blocks, scales):
        self.blocks, self.scales = blocks, scales
        self.shape = (blocks.shape[0], blocks.shape[2] * 32, blocks.shape[1])
        self.lut = torch.tensor(FP4_E2M1, dtype=torch.bfloat16, device=blocks.device)

    def __getitem__(self, e):
        return mxfp4_dequant(self.blocks[e:e + 1], self.scales[e:e + 1], lut=self.lut)[0]

    def parts(self, n):
        return {n + "_blocks": self.blocks, n + "_scales": self.scales}


@register("moe_oss")
class MoEOss:
    """fused-expert MoE (gpt-oss): router with bias, softmax over the top-k logits, experts (E, d, 2I) with
    interleaved [gate, up] columns + biases, clamped SwiGLU (gate <= limit, |up| <= limit, (up+1)*gate*sigmoid(alpha*gate))."""

    def __init__(self, s, W, g):
        p = s["prefix"]
        if g["tp"]["world"] > 1:
            raise NotImplementedError("moe_oss under tensor parallelism")
        self.rw = W.get(p + "router.weight")
        self.rb = W.get(p + "router.bias") if W.has(p + "router.bias") else None

        def experts(n):  # dense (E, in, out), or MXFP4 kept packed and dequantised one expert at a time on use
            if W.has(n + "_blocks"):
                return MXFP4Experts(W.get(n + "_blocks"), W.get(n + "_scales"))
            return W.get(n)
        self.gu, self.gub = experts(p + "experts.gate_up_proj"), W.get(p + "experts.gate_up_proj_bias")
        self.dn, self.dnb = experts(p + "experts.down_proj"), W.get(p + "experts.down_proj_bias")
        self.k, self.alpha, self.limit = s["top_k"], s["alpha"], s["limit"]

    def __call__(self, x):
        lg = F.linear(x, self.rw.to(x.dtype), None if self.rb is None else self.rb.to(x.dtype))
        tv, ti = torch.topk(lg, self.k, dim=-1)
        w = torch.softmax(tv, dim=1, dtype=tv.dtype)
        out = torch.zeros_like(x)
        if x.is_cuda:  # graph-capturable: all experts, unrouted rows weighted 0 (no host sync)
            for e in range(self.gu.shape[0]):
                we = (w * (ti == e)).sum(1)
                h = x @ self.gu[e].to(x.dtype) + self.gub[e].to(x.dtype)
                gt, up = h[..., ::2].clamp(max=self.limit), h[..., 1::2].clamp(-self.limit, self.limit)
                y = ((up + 1) * (gt * torch.sigmoid(gt * self.alpha))) @ self.dn[e].to(x.dtype) + self.dnb[e].to(x.dtype)
                out += (y * we[:, None]).to(x.dtype)
            return out
        for e in torch.unique(ti).tolist():
            rows, kk = torch.nonzero(ti == e, as_tuple=True)
            h = x[rows] @ self.gu[e].to(x.dtype) + self.gub[e].to(x.dtype)
            gt, up = h[..., ::2].clamp(max=self.limit), h[..., 1::2].clamp(-self.limit, self.limit)
            y = ((up + 1) * (gt * torch.sigmoid(gt * self.alpha))) @ self.dn[e].to(x.dtype) + self.dnb[e].to(x.dtype)
            out.index_add_(0, rows, (y * w[rows, kk, None]).to(x.dtype))
        return out

    def weights(self):
        return {k: t for n, w in (("gu", self.gu), ("dn", self.dn))
                for k, t in (w.parts(n) if isinstance(w, MXFP4Experts) else {n: w}).items()}


@register("dense_mlp")
class DenseMLP:
    """non-gated MLP with optional biases: c_proj(act(c_fc(x)))  (Starcoder 2)."""

    def __init__(self, s, W, g):
        p = s["prefix"]
        if g["tp"]["world"] > 1:
            raise NotImplementedError("dense_mlp under tensor parallelism")
        self.w1, self.w2 = W.get(p + "c_fc.weight"), W.get(p + "c_proj.weight")
        self.b1 = W.get(p + "c_fc.bias") if W.has(p + "c_fc.bias") else None
        self.b2 = W.get(p + "c_proj.bias") if W.has(p + "c_proj.bias") else None
        a = s.get("act", "gelu_pytorch_tanh")
        self.act = {"silu": F.silu, "gelu": F.gelu,
                    "gelu_pytorch_tanh": lambda t: F.gelu(t, approximate="tanh")}[a]

    def __call__(self, x):
        h = LINEAR(x, self.w1)
        if self.b1 is not None:
            h = h + self.b1.to(h.dtype)
        y = LINEAR(self.act(h), self.w2)
        return y + self.b2.to(y.dtype) if self.b2 is not None else y

    def weights(self):
        return {"w1": self.w1, "w2": self.w2}


def _fa():
    from flash_attn import flash_attn_func, flash_attn_with_kvcache
    return flash_attn_func, flash_attn_with_kvcache


@register("attn")
class Attention:
    """Full / GQA attention with optional output gate (sigmoid), QK RMSNorm, partial RoPE.  KV cache (B, Smax, nkv, hd)
    bf16.  Sliding window: prefill honours it; tree verify asserts context <= window.  Sinks: not implemented."""

    def __init__(self, s, W, g):
        p = s["prefix"]
        self.nh, self.nkv, self.hd, self.gate = s["nh"], s["nkv"], s["hd"], s["gate"]
        self.sink = W.get(p + "sinks").float() if s.get("sinks") else None  # per-head sink logit (gpt-oss)
        self.window = s.get("window")
        self.eps, self.off = g["eps"], g["norm_offset"]
        if W.has(p + "qkv_proj.weight"):  # fused [q; k; v] rows (Phi-3): the layout CAT_ROWS builds
            if g["tp"]["world"] > 1:
                raise NotImplementedError("fused qkv_proj under tensor parallelism")
            self.wqkv = W.get(p + "qkv_proj.weight")
        else:
            self.wqkv = CAT_ROWS([W.get(p + "q_proj.weight"), W.get(p + "k_proj.weight"),
                                  W.get(p + "v_proj.weight")])
        self.wo = W.get(p + "o_proj.weight")
        self.bqkv = (torch.cat([W.get(p + n + ".bias") for n in ("q_proj", "k_proj", "v_proj")], 0)
                     if W.has(p + "q_proj.bias") else None)
        self.bo = W.get(p + "o_proj.bias") if W.has(p + "o_proj.bias") else None
        self.qn = W.get(p + "q_norm.weight") if s["qk_norm"] else None
        self.kn = W.get(p + "k_norm.weight") if s["qk_norm"] else None
        self.nq = self.nh * self.hd * (2 if self.gate else 1)
        self.nk = self.nkv * self.hd
        self.rope_spec = s["rope"]
        self.scale = s.get("scale") or self.hd ** -0.5
        self.softcap = s.get("softcap")  # tanh logit softcap (Gemma 2): torch attention paths only
        self.qflat = self.qn is not None and self.qn.numel() != self.hd  # QK norm over all heads (OLMo 2)
        self.idx = s.get("indexer")  # lightning-indexer block selection (MiniMax-M3): masked torch paths
        if self.idx:
            if self.softcap or self.sink is not None or self.window or self.idx["nh"] != self.nkv:
                raise NotImplementedError("indexer attention with softcap / sinks / window / index heads != kv heads")
            ip = p + "indexer."
            self.iwq, self.iwk = W.get(ip + "q_proj.weight"), W.get(ip + "k_proj.weight")
            self.iqn, self.ikn = W.get(ip + "q_norm.weight"), W.get(ip + "k_norm.weight")

    def weights(self):
        return {"wqkv": self.wqkv, "wo": self.wo}

    def alloc(self, B, smax):
        self.f32 = ACT == torch.float32 or not CUDA or bool(self.softcap) or self.sink is not None or bool(self.idx)  # head-major cache + torch/fp32 attention (also the CPU path)
        self.hilo = self.f32 and KV_HILO and CUDA and ACT == torch.float32 and not self.idx
        if self.hilo:  # exact bf16 pairs: same bytes as fp32, read by bf16 tensor cores
            z = lambda: torch.zeros(B, self.nkv, smax, self.hd, dtype=BF, device=DEV)  # noqa: E731
            self.kh, self.kl, self.vh, self.vl = z(), z(), z(), z()
            self.kc = self.kh  # shape/smax queries only
            self.vc = self.vh
        elif self.f32:  # head-major fp32 cache for the fp32 attention path
            self.kc = torch.zeros(B, self.nkv, smax, self.hd, dtype=ACT, device=DEV)
            self.vc = torch.zeros_like(self.kc)
        else:
            self.kc = torch.zeros(B, smax, self.nkv, self.hd, dtype=BF, device=DEV)
            self.vc = torch.zeros_like(self.kc)
        self.rope = Rope(self.rope_spec, smax)
        self.smax = smax
        if self.idx:
            self.ik = torch.zeros(B, smax, self.idx["hd"], dtype=torch.float32, device=DEV)

    def state_bytes(self):
        if getattr(self, "hilo", False):
            return 4 * self.kh.numel() * 2
        return 2 * self.kc.numel() * self.kc.element_size()

    def _put(self, b, sl, k, v):
        """write rows into the cache at [b, :, sl] (head-major layouts) from (T, nkv, hd) k/v."""
        kt, vt = k.transpose(0, 1), v.transpose(0, 1)
        if self.hilo:
            kh = kt.to(BF)
            vh = vt.to(BF)
            self.kh[b, :, sl] = kh
            self.kl[b, :, sl] = (kt - kh.float()).to(BF)
            self.vh[b, :, sl] = vh
            self.vl[b, :, sl] = (vt - vh.float()).to(BF)
        else:
            self.kc[b, :, sl] = kt
            self.vc[b, :, sl] = vt

    def _kv32(self, b, end):
        if self.hilo:
            return (self.kh[b, :, :end].float() + self.kl[b, :, :end].float(),
                    self.vh[b, :, :end].float() + self.vl[b, :, :end].float())
        return self.kc[b, :, :end].float(), self.vc[b, :, :end].float()

    def reset(self, b=None):
        pass  # committed length is owned by the caller (lens); stale KV beyond it is never read

    def copy_rows(self, src, dst, n=None):
        """user/world fork: KV of users src -> dst (first n positions, default all)."""
        n = n or self.smax
        if self.idx:
            self.ik[dst, :n] = self.ik[src, :n]
        if getattr(self, "hilo", False):
            for t in (self.kh, self.kl, self.vh, self.vl):
                t[dst, :, :n] = t[src, :, :n]
            return
        if self.f32:
            self.kc[dst, :, :n] = self.kc[src, :, :n]
            self.vc[dst, :, :n] = self.vc[src, :, :n]
            return
        self.kc[dst, :n] = self.kc[src, :n]
        self.vc[dst, :n] = self.vc[src, :n]

    def reset_rows(self, rows):
        pass

    def fixed_bytes(self):
        return 0

    def kv_bytes_per_token(self):
        return 2 * self.nkv * self.hd * self.kc.element_size() * (2 if getattr(self, "hilo", False) else 1)

    def _qkv(self, x, pos):
        R = x.shape[0]
        y = LINEAR(x, self.wqkv)
        if self.bqkv is not None:
            y = y + self.bqkv.to(y.dtype)
        if FUSED_GLUE and self.hd <= 256 and not self.qflat and not self.rope_spec.get("interleave"):
            f32 = y.dtype == torch.float32
            q, k = qk_norm_rope(y, self.qn, self.kn, self.rope.cos32 if f32 else self.rope.cos,
                                self.rope.sin32 if f32 else self.rope.sin, pos, self.nh, self.nkv, self.hd,
                                self.hd * (2 if self.gate else 1), self.nq, self.rope.rot, self.eps, self.off)
            v = y[:, self.nq + self.nk:].view(R, self.nkv, self.hd)
            gt = y[:, :self.nq].view(R, self.nh, 2 * self.hd)[..., self.hd:].reshape(R, -1) if self.gate else None
            return q, k, v.contiguous(), gt
        if self.gate:
            qg = y[:, :self.nq].view(R, self.nh, 2 * self.hd)
            q, gt = qg[..., :self.hd], qg[..., self.hd:].reshape(R, self.nh * self.hd)
        else:
            q, gt = y[:, :self.nq].view(R, self.nh, self.hd), None
        k = y[:, self.nq:self.nq + self.nk].view(R, self.nkv, self.hd)
        v = y[:, self.nq + self.nk:].view(R, self.nkv, self.hd)
        if self.qflat:
            q = rms(q.reshape(R, -1), self.qn, self.eps, self.off).view(R, self.nh, self.hd)
            k = rms(k.reshape(R, -1), self.kn, self.eps, self.off).view(R, self.nkv, self.hd)
        elif self.qn is not None:
            q = rms(q, self.qn, self.eps, self.off)
            k = rms(k, self.kn, self.eps, self.off)
        q = self.rope(q, pos)
        k = self.rope(k, pos)
        return q.contiguous(), k.contiguous(), v.contiguous(), gt

    def _out(self, o, gt):
        if gt is not None:
            o = o * torch.sigmoid(gt)
        y = LINEAR(o, self.wo)
        return y if self.bo is None else y + self.bo.to(y.dtype)

    def _ixf(self, x, pos):
        """indexer features: per-head normed + RoPE'd queries (R, H_idx, d) and the shared key (R, d), fp32."""
        R, d = x.shape[0], self.idx["hd"]
        iq = rms(LINEAR(x, self.iwq).view(R, -1, d), self.iqn, self.eps, self.off)
        ik = rms(LINEAR(x, self.iwk).view(R, 1, d), self.ikn, self.eps, self.off)
        return self.rope(iq, pos).float(), self.rope(ik, pos).float()[:, 0]

    def _isel(self, si, qpos):
        """si (..., Q, S) index scores (-inf = invisible key), qpos (..., Q) -> key keep mask (..., Q, S): keys in
        the top-k blocks by max score, the `local` blocks ending at the query's own block always kept."""
        bs, S = self.idx["block"], si.shape[-1]
        nb = -(-S // bs)
        if nb * bs != S:
            si = F.pad(si, (0, nb * bs - S), value=float("-inf"))
        blk = si.view(*si.shape[:-1], nb, bs).amax(-1)
        qb = qpos.long() // bs
        for j in range(self.idx["local"]):
            blk = blk.scatter(-1, (qb - j).clamp(min=0)[..., None], float("inf"))
        ts, ti = blk.topk(min(self.idx["topk"], nb), -1)
        keep = torch.zeros_like(blk, dtype=torch.bool).scatter(-1, ti, ts > float("-inf"))
        return keep.repeat_interleave(bs, -1)[..., :S]

    def _tree_isel(self, sc, st, iq, ctx, B, N, rep):
        """mask tree scores sc (B, nkv, rep*N, smax) / st (B, nkv, rep*N, N) to each row's indexer selection over
        committed keys plus its own root path."""
        S = self.smax
        iq = iq.view(B, N, self.nkv, -1)
        kp = torch.arange(S, device=iq.device)
        si = torch.einsum("bnhd,bsd->bhns", iq, self.ik[:B])
        si = si.masked_fill(kp[None, None, None] >= ctx.lens.long()[:, None, None, None], float("-inf"))
        stt = torch.einsum("bnhd,bmd->bhnm", iq, self._tik).masked_fill(~ctx.shape.anc[None, None], float("-inf"))
        tpos = ctx.pos.long().view(B, N)
        ix = tpos.clamp(max=S - 1)[:, None, None, :].expand(B, self.nkv, N, N)
        si = si.scatter_reduce(-1, ix, stt, "amax")  # ancestors sit at distinct positions >= lens
        keep = self._isel(si, tpos[:, None, :].expand(B, self.nkv, N))
        sc = sc.masked_fill(~keep.repeat(1, 1, rep, 1), float("-inf"))
        st = st.masked_fill(~keep.gather(-1, ix).repeat(1, 1, rep, 1), float("-inf"))
        return sc, st

    def _prefill32(self, x, ctx, chunk=1024):
        T = x.shape[0]
        b, p0 = ctx.b, ctx.pos0
        pos = torch.arange(p0, p0 + T, device=x.device)
        q, k, v, gt = self._qkv(x, pos)
        self._put(b, slice(p0, p0 + T), k, v)
        if self.idx:
            iq, ikk = self._ixf(x, pos)
            self.ik[b, p0:p0 + T] = ikk
        rep = self.nh // self.nkv
        out = torch.empty(T, self.nh, self.hd, dtype=torch.float32, device=x.device)
        q = q.float()
        for s0 in range(0, T, chunk):
            s1 = min(T, s0 + chunk)
            n = s1 - s0
            end = p0 + s1
            qh = q[s0:s1].view(n, self.nkv, rep, self.hd).permute(1, 2, 0, 3).reshape(self.nkv, rep * n, self.hd)
            K32, V32 = self._kv32(b, end)
            sc = torch.matmul(qh, K32.transpose(1, 2)) * self.scale  # (nkv, rep*n, end)
            if self.softcap:
                sc = torch.tanh(sc / self.softcap) * self.softcap
            qp = (p0 + s0 + torch.arange(n, device=x.device)).repeat(rep)  # query positions, (rep*n,)
            kp = torch.arange(end, device=x.device)
            bad = kp[None, :] > qp[:, None]
            if self.window:
                bad |= kp[None, :] <= qp[:, None] - self.window
            bad = bad[None]
            if self.idx:
                qpos = p0 + s0 + torch.arange(n, device=x.device)
                si = torch.einsum("nhd,sd->hns", iq[s0:s1], self.ik[b, :end])
                si = si.masked_fill(kp[None, None, :] > qpos[None, :, None], float("-inf"))
                bad = bad | ~self._isel(si, qpos[None].expand(self.nkv, n)).repeat(1, rep, 1)
            sc = sc.masked_fill(bad, float("-inf"))
            if self.sink is not None:  # extra softmax column per head, dropped after normalising
                sk = self.sink.view(self.nkv, rep, 1).repeat_interleave(n, 1)  # rows ordered (rep, n)
                o = torch.matmul(torch.softmax(torch.cat([sc, sk], -1), -1)[..., :-1], V32)
            else:
                o = torch.matmul(torch.softmax(sc, -1), V32)  # (nkv, rep*n, hd)
            out[s0:s1] = o.view(self.nkv, rep, n, self.hd).permute(2, 0, 1, 3).reshape(n, self.nh, self.hd)
        return self._out(out.reshape(T, -1).to(x.dtype), gt)

    def _tree32(self, x, ctx):
        B, N = ctx.B, ctx.N
        q, k, v, gt = self._qkv(x, ctx.pos.reshape(-1))
        self._tk, self._tv = k.view(B, N, self.nkv, self.hd), v.view(B, N, self.nkv, self.hd)
        if self.idx:
            iq, ikk = self._ixf(x, ctx.pos.reshape(-1))
            self._tik = ikk.view(B, N, -1)
        rep = self.nh // self.nkv
        f = torch.float32
        if self.f32 and not self.window and q.is_cuda and not self.softcap and self.sink is None and not self.idx:
            # fp32 flash-decoding over [0, lens) only (cost follows the live context, not smax), then an exact
            # merge of the key chunks with the ancestor-masked tree block (torch, fp32)
            if self.hilo:
                M, Ls, A = attnhl_cache_partials(q.reshape(B * N, -1), self.kh, self.kl, self.vh, self.vl, ctx.lens,
                                                 B, N, self.nh, self.nkv, self.hd, self.scale)
            else:
                M, Ls, A = attn32_cache_partials(q.reshape(B * N, -1), self.kc, self.vc, ctx.lens, B, N, self.nh,
                                                 self.nkv, self.hd, self.scale)
            M, Ls, A = M[..., :N], Ls[..., :N], A[..., :N, :]  # (B, nh, S, N[, hd])
            qq = q.view(B, N, self.nh, self.hd).permute(0, 2, 1, 3).float()  # (B, nh, N, hd)
            kt = self._tk.float().repeat_interleave(rep, 2).permute(0, 2, 1, 3)  # (B, nh, N, hd)
            vt = self._tv.float().repeat_interleave(rep, 2).permute(0, 2, 1, 3)
            st = torch.matmul(qq, kt.transpose(2, 3)) * self.scale  # (B, nh, N, N)
            if self.softcap:
                st = torch.tanh(st / self.softcap) * self.softcap
            st = st.masked_fill(~ctx.shape.anc[None, None], float("-inf"))
            mt = st.amax(-1)  # (B, nh, N)
            mx = torch.maximum(M.amax(2), mt)  # (B, nh, N)
            wc = torch.exp(M - mx[:, :, None]).nan_to_num(0.0)  # (B, nh, S, N)  (-inf chunks -> 0)
            pt = torch.exp(st - mx[..., None])  # (B, nh, N, N)
            den = (Ls * wc).sum(2) + pt.sum(-1)  # (B, nh, N)
            num = (A * wc[..., None]).sum(2) + torch.matmul(pt, vt)  # (B, nh, N, hd)
            o = (num / den[..., None]).permute(0, 2, 1, 3).reshape(B * N, self.nh * self.hd).to(q.dtype)
            return self._out(o, gt)
        rep = self.nh // self.nkv
        f = torch.float32
        qh = q.view(B, N, self.nkv, rep, self.hd).permute(0, 2, 3, 1, 4).reshape(B, self.nkv, rep * N, self.hd).to(f)
        kc = (self.kc if self.f32 else self.kc.permute(0, 2, 1, 3)).to(f)  # (B, nkv, smax, hd)
        vc = (self.vc if self.f32 else self.vc.permute(0, 2, 1, 3)).to(f)
        sc = torch.matmul(qh, kc.transpose(2, 3)) * self.scale  # (B, nkv, rep*N, smax)
        if self.softcap:
            sc = torch.tanh(sc / self.softcap) * self.softcap
        kp = torch.arange(self.smax, device=x.device)
        valid = (kp[None, None, :] < ctx.lens.long()[:, None, None]).expand(B, N, self.smax)  # (B, N, smax)
        if self.window:  # sliding window relative to each row's own position
            valid = valid & (kp[None, None, :] > ctx.pos[:, :, None] - self.window)
        valid = valid.repeat(1, rep, 1)  # rows ordered (rep, N)
        sc = sc.masked_fill(~valid[:, None], float("-inf"))
        kt = self._tk.permute(0, 2, 1, 3).to(f)  # (B, nkv, N, hd)
        vt = self._tv.permute(0, 2, 1, 3).to(f)
        st = torch.matmul(qh, kt.transpose(2, 3)) * self.scale  # (B, nkv, rep*N, N)
        if self.softcap:
            st = torch.tanh(st / self.softcap) * self.softcap
        anc = ctx.shape.anc  # (N, N) bool: m is on n's root path
        st = st.masked_fill(~anc.repeat(rep, 1)[None, None], float("-inf"))
        if self.idx:
            sc, st = self._tree_isel(sc, st, iq, ctx, B, N, rep)
        if self.sink is not None:
            sk = self.sink.view(1, self.nkv, rep, 1).repeat_interleave(N, 2).expand(B, -1, -1, -1)
            p = torch.softmax(torch.cat([sc, st, sk], -1), -1)[..., :-1]
        else:
            p = torch.softmax(torch.cat([sc, st], -1), -1)
        o = torch.matmul(p[..., :self.smax], vc) + torch.matmul(p[..., self.smax:], vt)
        o = o.to(q.dtype)
        o = o.view(B, self.nkv, rep, N, self.hd).permute(0, 3, 1, 2, 4).reshape(B * N, self.nh * self.hd)
        return self._out(o, gt)

    def prefill(self, x, ctx):
        if self.f32:
            return self._prefill32(x, ctx)
        ffa, _ = _fa()
        T = x.shape[0]
        b, p0 = ctx.b, ctx.pos0
        pos = torch.arange(p0, p0 + T, device=x.device)
        q, k, v, gt = self._qkv(x, pos)
        self.kc[b, p0:p0 + T] = k
        self.vc[b, p0:p0 + T] = v
        ws = (self.window - 1, 0) if self.window else (-1, -1)
        o = ffa(q[None], self.kc[b:b + 1, :p0 + T], self.vc[b:b + 1, :p0 + T], causal=True, window_size=ws,
                softmax_scale=self.scale)[0]
        return self._out(o.reshape(T, -1), gt)

    def tree(self, x, ctx):
        if self.f32 or self.window:  # fp32 mode, or sliding window (masked torch path, correct at any length)
            return self._tree32(x, ctx)
        _, fkv = _fa()
        B, N = ctx.B, ctx.N
        q, k, v, gt = self._qkv(x, ctx.pos.reshape(-1))
        self._tk, self._tv = k.view(B, N, self.nkv, self.hd), v.view(B, N, self.nkv, self.hd)
        oc, lc = fkv(q.view(B, N, self.nh, self.hd), self.kc, self.vc, cache_seqlens=ctx.lens, causal=False,
                     softmax_scale=self.scale, return_softmax_lse=True)
        o = tree_attn_merge(q.view(B * N, -1), k.view(B * N, -1), v.view(B * N, -1), ctx.par, oc.reshape(B * N, -1),
                            lc.contiguous(), B, N, ctx.maxd, self.nh, self.nkv, self.hd, self.scale)
        return self._out(o, gt)

    def commit(self, ctx):
        # write accepted rows (and MAXL-acc_len don't-care rows beyond the committed length) at lens + j
        B, ML = ctx.acc_path.shape
        bi = torch.arange(B, device=DEV)[:, None].expand(B, ML)
        dst = (ctx.lens.long()[:, None] + torch.arange(ML, device=DEV)[None]).clamp_(max=self.smax - 1)
        src = ctx.acc_path.long()
        if self.idx:
            self.ik[bi, dst] = self._tik[bi, src]
        if self.f32:
            k, v = self._tk[bi, src], self._tv[bi, src]  # (B, ML, nkv, hd)
            if self.hilo:
                kh, vh = k.to(BF), v.to(BF)
                self.kh[bi, :, dst] = kh
                self.kl[bi, :, dst] = (k - kh.float()).to(BF)
                self.vh[bi, :, dst] = vh
                self.vl[bi, :, dst] = (v - vh.float()).to(BF)
                return
            self.kc[bi, :, dst] = k
            self.vc[bi, :, dst] = v
            return
        self.kc[bi, dst] = self._tk[bi, src]
        self.vc[bi, dst] = self._tv[bi, src]


@register("gdn")
class GatedDeltaNet:
    """Gated DeltaNet (Qwen3-Next / Qwen3.5): causal depthwise conv (width K) + SiLU over [q|k|v], l2-normed q/k,
    decay g = -exp(A_log) softplus(a + dt_bias), beta = sigmoid(b), fp32 recurrent state (B, HV, DK, DV),
    gated RMSNorm (norm(o) * silu(z)), out_proj.  Prefill: fla chunk kernel.  Tree: kernels.gdn_paths walks every
    node's root path from the committed state (state forking in registers, no copies); commit re-walks the
    accepted path with STORE."""

    def __init__(self, s, W, g):
        p = s["prefix"]
        self.hk, self.hv, self.dk, self.dv, self.K = s["hk"], s["hv"], s["dk"], s["dv"], s["conv"]
        self.eps = s["eps"]
        self.kd = self.hk * self.dk
        self.vd = self.hv * self.dv
        self.cd = 2 * self.kd + self.vd
        if W.has(p + "in_proj_qkvz.weight"):  # Qwen3-Next: rows grouped per key head [q|k|v_g|z_g], [b_g|a_g]
            if g["tp"]["world"] > 1:
                raise NotImplementedError("fused in_proj_qkvz under tensor parallelism")
            hk, r = self.hk, self.hv // self.hk
            wz = W.get(p + "in_proj_qkvz.weight").view(hk, 2 * self.dk + 2 * r * self.dv, -1)
            q, k, v, z = torch.split(wz, [self.dk, self.dk, r * self.dv, r * self.dv], 1)
            bb, aa = torch.split(W.get(p + "in_proj_ba.weight").view(hk, 2 * r, -1), [r, r], 1)
            self.w = torch.cat([t.reshape(-1, t.shape[-1]) for t in (q, k, v, z, bb, aa)], 0).contiguous()
        else:
            self.w = CAT_ROWS([W.get(p + "in_proj_qkv.weight"), W.get(p + "in_proj_z.weight"),
                               W.get(p + "in_proj_b.weight"), W.get(p + "in_proj_a.weight")])
        self.convw = W.get(p + "conv1d.weight").reshape(self.cd, self.K).contiguous()  # (C, K)
        self.A = -W.get(p + "A_log").float().exp()
        self.dtb = W.get(p + "dt_bias").float()
        self.nw = W.get(p + "norm.weight")
        self.wo = W.get(p + "out_proj.weight")

    def weights(self):
        return {"w": self.w, "wo": self.wo}

    def alloc(self, B, smax):
        self.S = torch.zeros(B, self.hv, self.dk, self.dv, dtype=torch.float32, device=DEV)
        self.cs = torch.zeros(B, self.K - 1, self.cd, dtype=ACT, device=DEV)

    def state_bytes(self):
        return self.S.numel() * 4 + self.cs.numel() * self.cs.element_size()

    def reset(self, b=None):
        (self.S if b is None else self.S[b]).zero_()
        (self.cs if b is None else self.cs[b]).zero_()

    def copy_rows(self, src, dst, n=None):
        self.S[dst] = self.S[src]
        self.cs[dst] = self.cs[src]

    def reset_rows(self, rows):
        self.S[rows] = 0
        self.cs[rows] = 0

    def fixed_bytes(self):
        return self.hv * self.dk * self.dv * 4 + (self.K - 1) * self.cd * self.cs.element_size()

    def kv_bytes_per_token(self):
        return 0

    def _proj(self, x):
        y = LINEAR(x, self.w)
        c = self.cd
        xc = y[:, :c]
        z = y[:, c:c + self.vd]
        bb = y[:, c + self.vd:c + self.vd + self.hv]
        a = y[:, c + self.vd + self.hv:]
        beta = torch.sigmoid(bb.float())
        g = self.A * F.softplus(a.float() + self.dtb)
        return xc, z, beta.contiguous(), g.contiguous()

    def _post(self, o, z):
        R = o.shape[0]
        of = o.view(R, self.hv, self.dv).float()
        of = of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + self.eps)
        dt = z.dtype  # activation dtype (bf16, or fp32 in f32a)
        of = self.nw * of.to(dt) if dt == BF else self.nw.float() * of
        of = of.float() * F.silu(z.view(R, self.hv, self.dv).float())
        return LINEAR(of.to(dt).reshape(R, -1), self.wo)

    def prefill(self, x, ctx):
        b = ctx.b
        T = x.shape[0]
        xc, z, beta, g = self._proj(x)
        cat = torch.cat([self.cs[b], xc], 0)  # (K-1+T, C)
        cw = self.convw if cat.dtype == BF else self.convw.float()
        conv = F.conv1d(cat.t()[None], cw[:, None, :], groups=self.cd)[0].t()  # (T, C)
        conv = F.silu(conv.float()).to(cat.dtype)
        self.cs[b] = cat[-(self.K - 1):]
        q = conv[:, :self.kd].reshape(1, T, self.hk, self.dk).contiguous()
        k = conv[:, self.kd:2 * self.kd].reshape(1, T, self.hk, self.dk).contiguous()
        v = conv[:, 2 * self.kd:].reshape(1, T, self.hv, self.dv).contiguous()
        if PREFILL_GDN == "recurrent" or conv.dtype == torch.float32:
            o = torch.empty(T, self.vd, dtype=conv.dtype, device=DEV)
            path = torch.arange(T, dtype=torch.int32, device=DEV).view(1, 1, T)
            plen = torch.full((1, 1), T, dtype=torch.int32, device=DEV)
            Sb = self.S[b:b + 1]
            gdn_paths(q.view(T, -1), k.view(T, -1), v.view(T, -1), g, beta, Sb, path, plen, plen, o, T, self.hk,
                      self.hv, self.dk, self.dv, store=True, out=False, emit=True)
            return LINEAR(gated_rms(o, z, self.nw, self.hv, self.dv, self.eps), self.wo)
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        o, st = chunk_gated_delta_rule(q, k, v, g[None], beta[None], initial_state=self.S[b:b + 1].clone(),
                                       output_final_state=True, use_qk_l2norm_in_kernel=True)
        self.S[b] = st[0].float()
        return self._post(o[0].reshape(T, -1), z)

    def tree(self, x, ctx):
        B, N = ctx.B, ctx.N
        if not FUSED_GLUE:
            return self._tree_ref(x, ctx)
        y = LINEAR(x, self.w)
        c = self.cd
        conv = conv_tree(y, self.cs, ctx.cidx_for(self.K), self.convw, B, N, c, self.K)
        g, beta = gdn_gate(y, c + self.vd, c + self.vd + self.hv, self.A, self.dtb, self.hv)
        q = conv[:, :self.kd]
        k = conv[:, self.kd:2 * self.kd]
        v = conv[:, 2 * self.kd:]
        o = torch.empty(B * N, self.vd, dtype=y.dtype, device=DEV)
        # one program per root->leaf branch, emitting every node on the way (work = sum of leaf depths)
        gdn_paths(q, k, v, g, beta, self.S, ctx.lpaths, ctx.lplen, ctx.lplen, o, N, self.hk, self.hv, self.dk,
                  self.dv, store=False, out=False, emit=True)
        self._y, self._k, self._v, self._g, self._beta, self._q = y, k, v, g, beta, q
        z = y[:, c:c + self.vd]
        return LINEAR(gated_rms(o, z, self.nw, self.hv, self.dv, self.eps), self.wo)

    def _tree_ref(self, x, ctx):
        B, N = ctx.B, ctx.N
        xc, z, beta, g = self._proj(x)
        X = torch.cat([self.cs, xc.view(B, N, self.cd)], 1)  # (B, K-1+N, C)
        win = X[:, ctx.cidx_for(self.K)]  # (B, N, K, C)
        conv = (win.float() * self.convw.t()[None, None].float()).sum(2)
        if X.dtype == BF:
            conv = conv.to(BF).float()  # bf16 conv output as F.conv1d in bf16, then SiLU (HF rounding)
        conv = F.silu(conv).to(X.dtype).reshape(B * N, self.cd)
        q = conv[:, :self.kd]
        k = conv[:, self.kd:2 * self.kd]
        v = conv[:, 2 * self.kd:]
        o = torch.empty(B * N, self.vd, dtype=BF, device=DEV)
        gdn_paths(q, k, v, g, beta, self.S, ctx.paths, ctx.plen, ctx.orow, o, N, self.hk, self.hv, self.dk, self.dv,
                  store=False, out=True)
        self._X, self._k, self._v, self._g, self._beta, self._q = X, k, v, g, beta, q
        return self._post(o, z)

    def commit(self, ctx):
        B, N = ctx.B, ctx.N
        gdn_paths(self._q, self._k, self._v, self._g, self._beta, self.S, ctx.acc_path[:, None],
                  ctx.acc_len[:, None], ctx.acc_len[:, None], None, N, self.hk, self.hv, self.dk, self.dv,
                  store=True, out=False)
        leaf = ctx.leaf  # (B,) local row
        idx = ctx.cidx_for(self.K)[leaf][:, 1:]  # (B, K-1) indices into [cs | tree rows]
        bi = torch.arange(B, device=DEV)[:, None]
        if FUSED_GLUE:
            X = torch.cat([self.cs, self._y[:, :self.cd].reshape(B, N, self.cd)], 1)
        else:
            X = self._X
        self.cs.copy_(X[bi, idx])


@register("none")
class NoMLP:
    """layer without a channel mixer (Mamba blocks): contributes zero."""

    def __init__(self, s, W, g):
        pass

    def __call__(self, x):
        return torch.zeros_like(x)

    def weights(self):
        return {}


@register("ssm")
class MambaSSM:
    """Mamba selective SSM.  v1: conv+SiLU over x, x_proj -> [dt_rank | B | C], per-channel dt = softplus(dt_proj),
    state (d_inner, N), y = h.C + D x, y * silu(z).  v2: in_proj -> [z | xBC | dt], per-head scalar decay
    exp(dt A), grouped B/C, state (H, P, N), gated RMSNorm(y * silu(z)).  fp32 state; conv state as GDN.  Prefill:
    sequential fp32 scan.  Tree: every node walks its root path from the committed state (decode math, exact);
    commit re-walks the accepted path."""

    def __init__(self, s, W, g):
        p = s["prefix"]
        if g["tp"]["world"] > 1:
            raise NotImplementedError("mamba ssm under tensor parallelism")
        self.v, self.di, self.N, self.K = s["version"], s["d_inner"], s["state"], s["conv"]
        self.win = W.get(p + "in_proj.weight")
        self.wo = W.get(p + "out_proj.weight")
        self.convw = W.get(p + "conv1d.weight").reshape(-1, self.K).contiguous()
        self.cd = self.convw.shape[0]
        self.convb = W.get(p + "conv1d.bias") if W.has(p + "conv1d.bias") else None
        self.A = -W.get(p + "A_log").float().exp()
        self.D = W.get(p + "D").float()
        if self.v == 1:
            self.R = s["dt_rank"]
            self.wx = W.get(p + "x_proj.weight")
            self.wdt = W.get(p + "dt_proj.weight")
            self.bdt = W.get(p + "dt_proj.bias").float()
            self.sshape = (self.di, self.N)
            self.nrm = {k: W.get(p + k + "_layernorm.weight") for k in ("dt", "b", "c") if W.has(p + k + "_layernorm.weight")}
            self.eps = s["eps"]
        else:
            self.H, self.G = s["heads"], s["groups"]
            self.P = self.di // self.H
            self.dtb = W.get(p + "dt_bias").float()
            self.gmode = s.get("gate", "gate_norm")
            self.ng = s.get("norm_groups", 1)
            self.nw = W.get(p + "norm.weight") if self.gmode != "gate" else None
            self.eps = s["eps"]
            self.lim = s["dt_limit"]
            self.sshape = (self.H, self.P, self.N)

    def weights(self):
        return {"win": self.win, "wo": self.wo}

    def alloc(self, B, smax):
        self.S = torch.zeros(B, *self.sshape, dtype=torch.float32, device=DEV)
        self.cs = torch.zeros(B, self.K - 1, self.cd, dtype=ACT, device=DEV)

    def state_bytes(self):
        return self.S.numel() * 4 + self.cs.numel() * self.cs.element_size()

    def reset(self, b=None):
        (self.S if b is None else self.S[b]).zero_()
        (self.cs if b is None else self.cs[b]).zero_()

    def copy_rows(self, src, dst, n=None):
        self.S[dst] = self.S[src]
        self.cs[dst] = self.cs[src]

    def reset_rows(self, rows):
        self.S[rows] = 0
        self.cs[rows] = 0

    def fixed_bytes(self):
        n = 1
        for t in self.sshape:
            n *= t
        return n * 4 + (self.K - 1) * self.cd * self.cs.element_size()

    def kv_bytes_per_token(self):
        return 0

    def _split(self, y):
        if self.v == 1:
            return y[:, :self.di], y[:, self.di:], None
        return y[:, self.di:self.di + self.cd], y[:, :self.di], y[:, self.di + self.cd:]

    def _feat(self, u, dtr):
        """u (rows, cd) conv+SiLU output (activation dtype) -> fp32 per-row scan inputs x, dt, B, C."""
        if self.v == 1:
            dbc = LINEAR(u, self.wx)
            ts, Bm, Cm = torch.split(dbc, [self.R, self.N, self.N], -1)
            if self.nrm:  # Jamba: RMSNorm on dt / B / C after x_proj
                ts, Bm, Cm = (rms(t, self.nrm[k], self.eps, 0.0) for t, k in ((ts, "dt"), (Bm, "b"), (Cm, "c")))
            dt = F.softplus(LINEAR(ts, self.wdt).float() + self.bdt)
            return u.float(), dt, Bm.float(), Cm.float()
        gn = self.G * self.N
        x, Bm, Cm = u[:, :self.di], u[:, self.di:self.di + gn], u[:, self.di + gn:]
        dt = F.softplus(dtr.float() + self.dtb).clamp(self.lim[0], self.lim[1])
        return x.float(), dt, Bm.float(), Cm.float()

    def _step(self, S, f, r):
        """one selective-scan step for M independent states: S (M, *state), r (M,) feature rows -> (S', y (M, di))."""
        x, dt, Bm, Cm = f
        d, xr = dt[r], x[r]
        if self.v == 1:
            S = torch.exp(self.A[None] * d[:, :, None]) * S + (d * xr)[:, :, None] * Bm[r][:, None, :]
            return S, (S * Cm[r][:, None, :]).sum(-1) + self.D * xr
        M, rep = r.shape[0], self.H // self.G
        Bh = Bm[r].view(M, self.G, self.N).repeat_interleave(rep, 1)
        Ch = Cm[r].view(M, self.G, self.N).repeat_interleave(rep, 1)
        xh = xr.view(M, self.H, self.P)
        S = torch.exp(d * self.A)[:, :, None, None] * S + (d[:, :, None] * xh)[..., None] * Bh[:, :, None, :]
        return S, ((S * Ch[:, :, None, :]).sum(-1) + self.D[None, :, None] * xh).reshape(M, -1)

    def _walk(self, S, f, rows, n):
        """advance states S (M, *state) along rows (M, L) for n (M,) steps each; static L, no host reads (graphs)."""
        y = torch.zeros(S.shape[0], self.di, dtype=torch.float32, device=S.device)
        for j in range(rows.shape[1]):
            Sn, yn = self._step(S, f, rows[:, j])
            on = j < n
            S = torch.where(on.view(-1, *([1] * len(self.sshape))), Sn, S)
            y = torch.where(on[:, None], yn, y)
        return S, y

    def _post(self, y, z):
        dt = z.dtype
        if self.v == 1:
            return LINEAR((y * F.silu(z.float())).to(dt), self.wo)
        if self.gmode == "gate":
            return LINEAR((y * F.silu(z.float())).to(dt), self.wo)
        h = y * F.silu(z.float()) if self.gmode == "gate_norm" else y
        R = h.shape[0]
        hg = h.view(R, self.ng, -1)
        h = (hg * torch.rsqrt(hg.pow(2).mean(-1, keepdim=True) + self.eps)).view(R, -1)
        if self.gmode == "norm_gate":
            h = self.nw.float() * h * F.silu(z.float())
        else:
            h = self.nw * h.to(dt) if dt == BF else self.nw.float() * h
        return LINEAR(h.to(dt), self.wo)

    def _act(self, conv, dt):
        if dt == BF:
            conv = conv.to(BF)
        return F.silu(conv.float()).to(dt)

    def prefill(self, x, ctx):
        b = ctx.b
        T = x.shape[0]
        xc, z, dtr = self._split(LINEAR(x, self.win))
        cat = torch.cat([self.cs[b], xc], 0)
        conv = (cat.float().t()[None] if cat.dtype == BF else cat.t()[None])
        conv = F.conv1d(conv, self.convw.float()[:, None, :], None if self.convb is None else self.convb.float(),
                        groups=self.cd)[0].t()
        self.cs[b] = cat[-(self.K - 1):]
        f = self._feat(self._act(conv, cat.dtype), dtr)
        S = self.S[b:b + 1].clone()
        ar = torch.arange(T, device=x.device)
        ys = []
        for t in range(T):
            S, yt = self._step(S, f, ar[t:t + 1])
            ys.append(yt[0])
        self.S[b] = S[0]
        return self._post(torch.stack(ys), z)

    def tree(self, x, ctx):
        B, N = ctx.B, ctx.N
        xc, z, dtr = self._split(LINEAR(x, self.win))
        X = torch.cat([self.cs, xc.reshape(B, N, self.cd)], 1)
        win = X[:, ctx.cidx_for(self.K)]  # (B, N, K, C)
        conv = (win.float() * self.convw.t()[None, None].float()).sum(2)
        if self.convb is not None:
            conv = conv + self.convb.float()
        f = self._feat(self._act(conv, X.dtype).reshape(B * N, self.cd), dtr)
        P = ctx.paths.shape[1]
        bN = torch.arange(B, device=x.device)[:, None] * N
        S0 = self.S[:B, None].expand(B, P, *self.sshape).reshape(B * P, *self.sshape)
        rows = (bN[:, :, None] + ctx.paths.long().clamp(min=0)).reshape(B * P, -1)
        n = ctx.plen.long().reshape(-1)
        _, yl = self._walk(S0, f, rows, n)
        orow = torch.where(n > 0, (bN + ctx.orow.long()).reshape(-1), torch.full_like(n, B * N))  # empty -> dummy
        ys = torch.zeros(B * N + 1, self.di, dtype=torch.float32, device=x.device)
        ys[orow] = yl
        ys = ys[:B * N]
        self._X, self._f = X, f
        return self._post(ys, z)

    def commit(self, ctx):
        B, N = ctx.B, ctx.N
        bN = torch.arange(B, device=DEV)[:, None] * N
        S, _ = self._walk(self.S[:B].clone(), self._f, bN + ctx.acc_path.long().clamp(min=0), ctx.acc_len.long())
        self.S[:B] = S
        idx = ctx.cidx_for(self.K)[ctx.leaf][:, 1:]
        bi = torch.arange(B, device=DEV)[:, None]
        self.cs.copy_(self._X[bi, idx])


@register("par_mix")
class ParallelMix:
    """sum of token mixers fed the same normed input (Falcon-H1: attention + SSM); state / cache ops fan out."""

    def __init__(self, s, W, g):
        self.parts = [make(p, W, g) for p in s["parts"]]

    def weights(self):
        return {f"{i}.{k}": v for i, b in enumerate(self.parts) for k, v in b.weights().items()}

    def alloc(self, B, smax):
        for b in self.parts:
            b.alloc(B, smax)
        self.smax = getattr(self.parts[0], "smax", smax)

    def state_bytes(self):
        return sum(b.state_bytes() for b in self.parts)

    def reset(self, b=None):
        for p in self.parts:
            p.reset(b)

    def copy_rows(self, src, dst, n=None):
        for p in self.parts:
            p.copy_rows(src, dst, n)

    def reset_rows(self, rows):
        for p in self.parts:
            p.reset_rows(rows)

    def fixed_bytes(self):
        return sum(b.fixed_bytes() for b in self.parts)

    def kv_bytes_per_token(self):
        return sum(b.kv_bytes_per_token() for b in self.parts)

    def prefill(self, x, ctx):
        return sum(b.prefill(x, ctx) for b in self.parts)

    def tree(self, x, ctx):
        return sum(b.tree(x, ctx) for b in self.parts)

    def commit(self, ctx):
        for b in self.parts:
            b.commit(ctx)


@register("moe_fused")
class MoEFused:
    """MoE with fused 3-D experts gate_up_proj (E, 2I, d) = [gate | up] rows, down_proj (E, d, I); router softmax or
    sigmoid + e_score_correction_bias (choice only), optional top-k renorm, routed scale, optional shared expert,
    optional clamped SwiGLU (MiniMax-M3)."""

    def __init__(self, s, W, g):
        p = s["prefix"]
        if g["tp"]["world"] > 1:
            raise NotImplementedError("moe_fused under tensor parallelism")
        self.rw = W.get(p + "gate.weight")
        bn = p + "gate.e_score_correction_bias"
        self.rb = W.get(bn).float() if W.has(bn) else None
        self.gu, self.dn = W.get(p + "experts.gate_up_proj"), W.get(p + "experts.down_proj")
        self.I = self.gu.shape[1] // 2
        self.k, self.sig, self.norm, self.rs, self.clamp = s["top_k"], s["sigmoid"], s["norm"], s["routed_scale"], s.get("clamp")
        self.shared = make(s["shared"], W, g) if s.get("shared") else None
        self.sg = W.get(s["shared_gate"]) if s.get("shared_gate") else None

    def _act(self, h):
        gt, up = h[..., :self.I], h[..., self.I:]
        if self.clamp:
            al, lim = self.clamp
            gt, up = gt.clamp(max=lim), up.clamp(-lim, lim)
            return (up + 1) * (gt * torch.sigmoid(gt * al))
        return F.silu(gt) * up

    def _grouped(self, x, ti, w):
        """expert-sorted grouped GEMMs (kernels.moe_bf16_gemm); expert output and weighted product rounded to
        x.dtype, summed in fp32 (= the per-expert loop)."""
        from kernels import moe_align, moe_bf16_gemm
        R, k = ti.shape
        BM = 16 if ti.numel() <= 4 * self.gu.shape[0] else 64
        pr, be, po = moe_align(ti, self.gu.shape[0], BM)
        if MOE_FUSED_EPI and not self.clamp:
            from kernels import moe_combine
            a = moe_bf16_gemm(x.contiguous(), self.gu, pr, be, BM, glu=True)
            y = moe_bf16_gemm(a, self.dn, pr, be, BM, slot_rows=True)
            return moe_combine(y, po, w)
        h = moe_bf16_gemm(x.contiguous(), self.gu, pr, be, BM)
        y = moe_bf16_gemm(self._act(h).contiguous(), self.dn, pr, be, BM, slot_rows=True)
        sel = y[po].view(R, k, -1).float()
        return (sel * w[:, :, None]).to(x.dtype).float().sum(1)

    def _grouped_final(self, x, ti, w):
        """the whole layer tail in the combine kernel: bf16(sum) * rs + sigmoid(gate) * shared (torch roundings)."""
        from kernels import moe_align, moe_bf16_gemm, moe_combine
        BM = 16 if ti.numel() <= 4 * self.gu.shape[0] else 64
        pr, be, po = moe_align(ti, self.gu.shape[0], BM)
        a = moe_bf16_gemm(x.contiguous(), self.gu, pr, be, BM, glu=True)
        y = moe_bf16_gemm(a, self.dn, pr, be, BM, slot_rows=True)
        sh = self.shared(x) if self.shared is not None else None
        if sh is not None and self.sg is not None:
            sh = torch.sigmoid(F.linear(x, self.sg.to(x.dtype))) * sh
        return moe_combine(y, po, w, final=True, rs=self.rs, sh=sh)

    def _batched(self, x, ti, w):
        """routed (row, slot) pairs <= experts: gather + batched GEMM over only those experts; else one batched GEMM
        over all experts.  Each expert output rounded to x.dtype, weighted in fp32 (= the per-expert loop)."""
        R, k = ti.shape
        E = self.gu.shape[0]
        if R * k <= E:
            li = ti.reshape(-1)
            h = torch.bmm(self.gu[li].to(x.dtype), x.repeat_interleave(k, 0)[:, :, None])[:, :, 0]
            y = torch.bmm(self.dn[li].to(x.dtype), self._act(h)[:, :, None])[:, :, 0]
            return (y.to(x.dtype).float().view(R, k, -1) * w[:, :, None]).to(x.dtype).float().sum(1)
        we = torch.zeros(R, E, dtype=torch.float32, device=x.device).scatter_add_(1, ti, w.float())
        rc = max(1, (1 << 26) // (E * max(self.gu.shape[1], self.dn.shape[1])))  # static row chunk: bounded workspace
        outs = []
        for r0 in range(0, R, rc):
            h = torch.matmul(x[None, r0:r0 + rc], self.gu.to(x.dtype).transpose(1, 2))  # (E, rc, 2I)
            y = torch.bmm(self._act(h), self.dn.to(x.dtype).transpose(1, 2)).to(x.dtype).float()  # (E, rc, d)
            outs.append((y * we[r0:r0 + rc].t()[:, :, None]).to(x.dtype).float().sum(0))
        return torch.cat(outs, 0)

    def _ffn(self, x, e):
        h = F.linear(x, self.gu[e].to(x.dtype))
        gt, up = h[:, :self.I], h[:, self.I:]
        if self.clamp:
            al, lim = self.clamp
            gt, up = gt.clamp(max=lim), up.clamp(-lim, lim)
            a = (up + 1) * (gt * torch.sigmoid(gt * al))
        else:
            a = F.silu(gt) * up
        return F.linear(a, self.dn[e].to(x.dtype))

    def __call__(self, x):
        lg = F.linear(x, self.rw.to(x.dtype)).float()
        cap = x.is_cuda and torch.cuda.is_current_stream_capturing()
        grouped = (MOE_GROUPED and x.is_cuda and torch.is_tensor(self.gu) and x.dtype == self.gu.dtype == BF
                   and (cap or 2 < x.shape[0] <= 512))  # eager 1-2 rows: gather is fewer launches
        if grouped and MOE_ROUTER_FUSED and lg.shape[-1] <= 1024:
            from kernels import moe_router
            ti, w = moe_router(lg, self.k, self.sig, self.rb, self.norm)
        else:
            sc = torch.sigmoid(lg) if self.sig else torch.softmax(lg, -1)
            ti = (sc + self.rb if self.rb is not None else sc).topk(self.k, -1).indices
            w = sc.gather(1, ti)
            if self.norm:
                w = w / w.sum(-1, keepdim=True)
        if grouped and MOE_FUSED_EPI and not self.clamp and x.shape[-1] == self.dn.shape[1]:
            return self._grouped_final(x, ti, w)
        if grouped:
            out = self._grouped(x, ti, w)  # graph-capturable grouped Triton GEMM: each routed expert read once
        elif x.is_cuda and torch.is_tensor(self.gu) and (cap or ti.numel() <= self.gu.shape[0]):
            out = self._batched(x, ti, w)  # graph-capturable batched experts (no host sync)
        elif cap:  # graph-capturable: all experts, unrouted rows weighted 0 (no host sync)
            out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
            for e in range(self.gu.shape[0]):
                out += (self._ffn(x, e).float() * (w * (ti == e)).sum(1)[:, None]).to(x.dtype).float()
        else:
            out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
            for e in torch.unique(ti).tolist():
                rows, kk = torch.nonzero(ti == e, as_tuple=True)
                out.index_add_(0, rows, (self._ffn(x[rows], e).float() * w[rows, kk, None]).to(x.dtype).float())
        out = out.to(x.dtype) * self.rs if self.rs != 1.0 else out.to(x.dtype)
        if self.shared is None:
            return out
        sh = self.shared(x)
        return out + (sh if self.sg is None else torch.sigmoid(F.linear(x, self.sg.to(x.dtype))) * sh)

    def weights(self):
        return {"gu": self.gu, "dn": self.dn}


import ds4  # noqa: E402,F401  (registers ds4_attn / moe_ds4)
