"""Generic decoder model assembled from adapter spec + block registry.  No model-specific code."""
import torch
import torch.nn.functional as F

import blocks as Bk
from adapter import build_spec
from ctx import RowCtx
from dev import DEV, CUDA, sync  # noqa: F401

BF = torch.bfloat16


def _nb(w):
    return w.numel() * w.element_size() if isinstance(w, torch.Tensor) else w.nbytes()


FUSED = CUDA  # fused residual-add + RMSNorm (kernels.rms_fused); False = plain torch ops (reference path)


class Layer:
    def __init__(self, L, W, g):
        self.n1 = W.get(L["norm1"]) if L.get("norm1") else None
        self.n2 = W.get(L["norm2"]) if L.get("norm2") else None
        self.p1 = W.get(L["post1"]) if L.get("post1") else None  # post-sublayer norms (Gemma 2/3, OLMo 2)
        self.p2 = W.get(L["post2"]) if L.get("post2") else None
        self.rm = float(L.get("resid_mult", 1.0))  # Granite residual_multiplier
        self.par = bool(L.get("parallel"))  # Cohere: x + mix(n1(x)) + mlp(n1(x))
        self.ln = g.get("norm_type") == "layer"
        bias = {n[:-len("bias")] + "weight": W.get(n) for n in L.get("extra", ())}
        self.nb = {id(w): bias.get(L.get(k)) for k, w in (("norm1", self.n1), ("norm2", self.n2),
                                                          ("post1", self.p1), ("post2", self.p2)) if w is not None}
        self.hc = None
        if L.get("hc"):  # hyper-connection residual streams (DeepSeek-V4): x is (R, hc_mult, d)
            from ds4 import HyperConn
            h = L["hc"]
            self.hc = [HyperConn(W, h[k], h["n"], h["iters"], h["eps"], g["eps"]) for k in ("attn", "ffn")]
        self.plain = self.hc is None and (self.n1 is not None and self.n2 is not None and self.p1 is None and self.p2 is None
                      and self.rm == 1.0 and not self.par and not self.ln)
        self.mix = Bk.make(L["mixer"], W, g)
        self.mlp = Bk.make(L["mlp"], W, g)
        self.eps, self.off = g["eps"], g["norm_offset"]
        self.g = g

    def run_fused(self, x, pend, ctx, fn):
        """x (R, d) residual stream, updated IN PLACE (x += pend, x += mixer out); returns the pending MLP output.
        Residual add + RMSNorm are one kernel (kernels.rms_fused), same bf16 roundings as the unfused path."""
        if not self.plain:  # non pre-norm layer: unfused, x updated in place, nothing pending
            if pend is not None:
                x += pend
            x.copy_(self.run(x, ctx, fn))
            return None
        from kernels import rms_fused
        h = rms_fused(x, self.n1, self.eps, self.off, y=pend)
        y = Bk.ALLREDUCE(getattr(self.mix, fn)(h, ctx), self.g)
        h2 = rms_fused(x, self.n2, self.eps, self.off, y=y)
        return Bk.ALLREDUCE(self.mlp(h2), self.g)

    def _n(self, t, w):
        if w is None:
            return t
        if self.ln:
            return Bk.layer_norm(t, w, self.nb.get(id(w)), self.eps)
        return Bk.rms(t, w, self.eps, self.off)

    def run(self, x, ctx, fn):
        if self.hc:
            x = self.hc[0](x, lambda h: Bk.ALLREDUCE(getattr(self.mix, fn)(self._n(h, self.n1), ctx), self.g))
            return self.hc[1](x, lambda h: Bk.ALLREDUCE(self.mlp(self._n(h, self.n2)), self.g))
        if self.par:
            h = self._n(x, self.n1)
            a = Bk.ALLREDUCE(getattr(self.mix, fn)(h, ctx), self.g)
            return x + a + Bk.ALLREDUCE(self.mlp(h), self.g)
        y = self._n(Bk.ALLREDUCE(getattr(self.mix, fn)(self._n(x, self.n1), ctx), self.g), self.p1)
        x = x + (y * self.rm if self.rm != 1.0 else y)
        y = self._n(Bk.ALLREDUCE(self.mlp(self._n(x, self.n2)), self.g), self.p2)
        return x + (y * self.rm if self.rm != 1.0 else y)


class Model:
    """B users, Smax positions.  hidden_mode: which hidden the MTP head consumes ('final' = after the final norm)."""

    def __init__(self, path, B=1, smax=4096, load_mtp=True, skip=(), tp=None):
        spec, W = build_spec(path)
        self.spec, self.path = spec, path
        self.g = {"eps": spec["eps"], "norm_offset": spec["norm_offset"], "norm_type": spec.get("norm_type", "rms"),
                  "tp": tp or {"rank": 0, "world": 1, "group": None}}
        self.embed = W.get(spec["embed"])
        self.head = W.get(spec["head"]) if spec["head"] != spec["embed"] else self.embed
        self.fnorm = W.get(spec["final_norm"])
        self.escale = float(spec.get("embed_scale", 1.0))  # Gemma sqrt(d) / Granite embedding_multiplier
        self.ldiv = float(spec.get("logit_div", 1.0))  # Granite logits_scaling
        self.lcap = spec.get("logit_softcap")  # Gemma 2 final_logit_softcapping
        self.lmult = float(spec.get("logit_mult", 1.0))  # Cohere logit_scale
        self.lnorm = spec.get("norm_type") == "layer"
        self.fnorm_b = W.get(spec["final_norm_bias"]) if spec.get("final_norm_bias") else None
        self.layers = [Layer(L, W, self.g) for L in spec["layers"]]
        self.hch = None
        if spec.get("hc_head"):
            from ds4 import HyperConn
            h = spec["hc_head"]
            self.hch = HyperConn(W, h["prefix"], h["n"], 0, h["eps"], self.g["eps"], head=True)
        self.mtp = MTPHead(spec["mtp"], W, self) if (load_mtp and "mtp" in spec) else None
        W.close()
        torch.cuda.empty_cache()
        self.d, self.V = spec["d"], spec["vocab"]
        self.alloc(B, smax)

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

    def weight_bytes(self):
        n = _nb(self.embed) + (_nb(self.head) if self.head is not self.embed else 0) + _nb(self.fnorm)
        for L in self.layers:
            n += sum(_nb(w) for w in L.mix.weights().values()) + sum(_nb(w) for w in L.mlp.weights().values())
        return n

    def state_bytes(self):
        return sum(L.mix.state_bytes() for L in self.layers)

    def final(self, x):
        if self.lnorm:
            return Bk.layer_norm(x, self.fnorm, self.fnorm_b, self.g["eps"])
        return Bk.rms(x, self.fnorm, self.g["eps"], self.g["norm_offset"])

    def draft_head(self, n):
        """LM head restricted to token ids [0, n) for proposers (cached; a view when the head is bf16)."""
        c = getattr(self, "_dheads", {})
        self._dheads = c
        if n not in c:
            if isinstance(self.head, torch.Tensor):
                c[n] = self.head[:n]
            else:  # coded head: decode row blocks (a full decode needs ~10 GB of temporaries)
                import wcode
                c[n] = wcode.C12Weight(self.head.decode_rows(0, n))
        return c[n]

    logits_hook = None  # P27 R2: fn(h, head) -> logits (e.g. vocab-sharded head + all-gather)
    stack_hook = None   # P27 R2: fn(model, x, ctx, fn) -> (pre-norm residual, final-normed hidden) (residual schemes)

    def logits(self, h):
        z = self.logits_hook(h, self.head) if self.logits_hook is not None else Bk.LINEAR(h, self.head)
        return self.post_logits(z)

    def post_logits(self, z):
        if self.lmult != 1.0:
            z = z * self.lmult
        if self.ldiv != 1.0:
            z = z / self.ldiv
        if self.lcap:
            z = torch.tanh(z / self.lcap) * self.lcap
        return z

    def emb(self, t):
        e = self.embed[t]
        if self.escale != 1.0:  # in the embedding dtype, as HF does
            e = e * torch.tensor(self.escale, dtype=e.dtype, device=e.device)
        return e.to(Bk.ACT)

    # ---------------------------------------------------------------- prefill (one user, chunked)
    @torch.no_grad()
    def prefill(self, toks, b=0, pos0=0, chunk=4096, keep_hidden=True):
        """toks (T,) long cuda.  Returns final-normed hidden of every row (T, d) (or of the last row)."""
        outs = []
        T = toks.shape[0]
        for s in range(0, T, chunk):
            t = toks[s:s + chunk]
            self.g["tok"] = t  # token ids of the rows (hash-routed MoE)
            ctx = RowCtx("prefill", b=b, pos0=pos0 + s)
            x, h = self._stack(self.emb(t), ctx, "prefill")
            outs.append(h if keep_hidden else h[-1:])
        return torch.cat(outs, 0)

    # ---------------------------------------------------------------- tree verify (B users x N rows)
    def tree(self, tok, ctx):
        """tok (B, N) long.  Returns final-normed hidden (B*N, d).  Committed state untouched."""
        self.g["tok"] = tok.reshape(-1)
        x, h = self._stack(self.emb(tok.reshape(-1)), ctx, "tree")
        self.xpre = x
        return h

    def _stack(self, x, ctx, fn):
        """returns (pre-norm residual stream, final-normed hidden)."""
        if self.stack_hook is not None:
            return self.stack_hook(self, x, ctx, fn)
        if self.hch is not None:
            x = x[:, None].expand(-1, self.hch.n, -1).contiguous()
            for L in self.layers:
                x = L.run(x, ctx, fn)
            x = self.hch.head(x)
            return x, self.final(x)
        if FUSED and not self.lnorm:
            from kernels import rms_fused
            pend = None
            for L in self.layers:
                pend = L.run_fused(x, pend, ctx, fn)
            return x, rms_fused(x, self.fnorm, self.g["eps"], self.g["norm_offset"], y=pend)
        for L in self.layers:
            x = L.run(x, ctx, fn)
        return x, self.final(x)

    def commit(self, ctx):
        for L in self.layers:
            L.mix.commit(ctx)


class MTPHead:
    """Multi-token-prediction head (DeepSeek-V3 / Qwen3-Next style): h' = layers(fc([norm_e(embed(x_{j+1})) ;
    norm_h(h_j)])), logits = head(norm(h')).  Row j (position j) predicts x_{j+2}.  Its attention layers own their KV
    caches (same block code as the main model)."""

    def __init__(self, s, W, m):
        self.m = m
        self.fc = W.get(s["fc"])
        self.ne = W.get(s["norm_emb"])
        self.nh = W.get(s["norm_hid"])
        self.nf = W.get(s["norm"])
        self.layers = [Layer(L, W, m.g) for L in s["layers"]]

    def alloc(self, B, smax):
        for L in self.layers:
            L.mix.alloc(B, smax)

    def weight_bytes(self):
        n = _nb(self.fc)
        for L in self.layers:
            n += sum(_nb(w) for w in L.mix.weights().values()) + sum(_nb(w) for w in L.mlp.weights().values())
        return n

    def state_bytes(self):
        return sum(L.mix.state_bytes() for L in self.layers)

    def _in(self, tok, h):
        g = self.m.g
        e = Bk.rms(self.m.embed[tok.reshape(-1)].to(Bk.ACT), self.ne, g["eps"], g["norm_offset"])
        hh = Bk.rms(h, self.nh, g["eps"], g["norm_offset"])
        return Bk.LINEAR(torch.cat([e, hh], -1), self.fc)

    def _out(self, x):
        return Bk.rms(x, self.nf, self.m.g["eps"], self.m.g["norm_offset"])

    @torch.no_grad()
    def prefill(self, tok_next, h, b=0, pos0=0, chunk=4096):
        outs = []
        for s in range(0, tok_next.shape[0], chunk):
            ctx = RowCtx("prefill", b=b, pos0=pos0 + s)
            x = self._in(tok_next[s:s + chunk], h[s:s + chunk])
            x = self._stack(x, ctx, "prefill")
            outs.append(self._out(x[-1:]))
        return outs[-1]

    def tree(self, tok, h, ctx):
        x = self._in(tok, h)
        return self._out(self._stack(x, ctx, "tree"))

    def _stack(self, x, ctx, fn):
        if FUSED:
            pend = None
            for L in self.layers:
                pend = L.run_fused(x, pend, ctx, fn)
            return x + pend
        for L in self.layers:
            x = L.run(x, ctx, fn)
        return x

    def commit(self, ctx):
        for L in self.layers:
            L.mix.commit(ctx)
