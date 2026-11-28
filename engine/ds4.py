"""DeepSeek-V4 blocks (declarative, no model-name branches): sliding-window shared-KV MQA with per-head sinks, a
grouped low-rank output projection and an optional compressed long-range KV series -- HCA (non-overlapping windows of
r tokens, all complete windows visible) or CSA (overlapping 2r windows, a lightning indexer keeps the top-k complete
windows per query); hash-routed / sqrtsoftplus MoE with a shared expert and clamped SwiGLU; hyper-connection
(mHC) residual streams are applied by model.Layer / model.Model (hc_* weights).

Compressed entries are a pure function of committed raw projections, so the committed state is: K=V cache (B, Smax,
hd), raw compressor (+ indexer) projections per position, and the entries of every complete committed window.  A tree
pass rebuilds, per tree row, the few windows that end inside the row's own root path (exact, ancestors only)."""
import torch
import torch.nn.functional as F

import blocks as Bk
from blocks import register, LINEAR, make  # noqa: F401
from dev import DEV, CUDA  # noqa: F401

NEG = float("-inf")


def LIN(x, w):
    return LINEAR(x.reshape(-1, x.shape[-1]), w).view(*x.shape[:-1], -1)


def urms(x, eps):
    return x * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps).to(x.dtype)


def wrms(x, w, eps):
    xf = x.float()
    return (w.float() * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps))).to(x.dtype)


class TailRope:
    """interleaved-pair RoPE on the trailing `rot` dims of each head (DeepSeek-V4 [nope | rope] layout)."""

    def __init__(self, theta, rot, smax):
        inv = 1.0 / (theta ** (torch.arange(0, rot, 2, dtype=torch.float) / rot))
        fr = torch.arange(smax, dtype=torch.float)[:, None] * inv[None]
        self.c, self.s, self.rot = fr.cos().to(DEV), fr.sin().to(DEV), rot

    def __call__(self, x, pos, inverse=False):
        """x (..., H, hd), pos long of shape x.shape[:-2]."""
        r = self.rot
        c = self.c[pos].repeat_interleave(2, -1).unsqueeze(-2)
        s = self.s[pos].repeat_interleave(2, -1).unsqueeze(-2)
        if inverse:
            s = -s
        xr = x[..., -r:]
        rh = torch.stack((-xr[..., 1::2], xr[..., 0::2]), -1).flatten(-2)
        y = (xr.float() * c + rh.float() * s).to(x.dtype)
        return torch.cat([x[..., :-r], y], -1)


class _Comp:
    """one compressed series (outer compressor or the indexer's): raw (kv, gate) projections -> window entries."""

    def __init__(self, W, p, r, hd, csa, eps, rope):
        self.wk, self.wg = W.get(p + "wkv.weight"), W.get(p + "wgate.weight")
        self.pb = W.get(p + "ape").float()
        self.nw = W.get(p + "norm.weight")
        self.r, self.hd, self.csa, self.eps, self.rope = r, hd, csa, eps, rope
        self.cw = self.wk.shape[0]

    def proj(self, x):
        return LIN(x, self.wk), LIN(x, self.wg)

    def entries(self, kv, g, w0):
        """kv, g (..., (n+1)*r, cw) raw projections of windows w0-1 .. w0+n-1 (window w0-1 read by CSA only, as its
        Ca half); w0 long (...).  Returns (..., n, hd) normed + RoPE'd entries of windows w0 .. w0+n-1."""
        r, hd = self.r, self.hd
        sh = kv.shape[:-2]
        n = kv.shape[-2] // r - 1
        kv = kv.reshape(*sh, n + 1, r, self.cw)
        g = g.reshape(*sh, n + 1, r, self.cw).float() + self.pb
        wi = w0[..., None] + torch.arange(n, device=kv.device)  # (..., n)
        if self.csa:
            ks = torch.cat([kv[..., :-1, :, :hd], kv[..., 1:, :, hd:]], -2)
            gs = torch.cat([g[..., :-1, :, :hd], g[..., 1:, :, hd:]], -2)
            first = (wi == 0)[..., None, None] & (torch.arange(2 * r, device=kv.device) < r)[:, None]
            gs = gs.masked_fill(first, NEG)
            ks = ks.masked_fill(first, 0.0)
        else:
            ks, gs = kv[..., 1:, :, :], g[..., 1:, :, :]
        e = (ks * torch.softmax(gs, -2).to(ks.dtype)).sum(-2)
        e = wrms(e, self.nw, self.eps)
        return self.rope(e[..., None, :], (wi * r).clamp(max=self.rope.c.shape[0] - 1))[..., 0, :]


@register("ds4_attn")
class DS4Attention:
    def __init__(self, s, W, g):
        p = s["prefix"]
        if g["tp"]["world"] > 1:
            raise NotImplementedError("ds4_attn under tensor parallelism")
        self.s = s
        self.nh, self.hd, self.eps = s["nh"], s["hd"], s["eps"]
        self.win, self.r, self.csa = s["window"], s.get("rate"), bool(s.get("csa"))
        self.scale = self.hd ** -0.5
        self.wqa, self.qan, self.wqb = W.get(p + "wq_a.weight"), W.get(p + "q_norm.weight"), W.get(p + "wq_b.weight")
        self.wkv, self.kvn = W.get(p + "wkv.weight"), W.get(p + "norm.weight")
        self.woa, self.wob = W.get(p + "wo_a.weight"), W.get(p + "wo_b.weight")
        self.sink = W.get(p + "attn_sink").float()
        self.G = s["groups"]
        self.W_ = W
        self.p = p

    def weights(self):
        return {"wqa": self.wqa, "wqb": self.wqb, "wkv": self.wkv, "woa": self.woa, "wob": self.wob}

    def alloc(self, B, smax):
        A = Bk.ACT
        self.smax = smax
        self.rope = TailRope(self.s["theta"], self.s["rot"], smax)
        self.kc = torch.zeros(B, smax, self.hd, dtype=A, device=DEV)
        self.series = []
        if self.r:
            W, p, r = self.W_, self.p, self.r
            crope = TailRope(self.s["ctheta"], self.s["rot"], smax)
            self.comp = _Comp(W, p + "compressor.", r, self.hd, self.csa, self.eps, crope)
            self.series = [self.comp]
            if self.csa:
                self.ix = _Comp(W, p + "indexer.compressor.", r, self.s["ihd"], True, self.eps, crope)
                self.iwq, self.iwp = W.get(p + "indexer.wq_b.weight"), W.get(p + "indexer.weights_proj.weight")
                self.series.append(self.ix)
            self.C = smax // r + 1  # last slot = scratch for out-of-range writes
            for c in self.series:
                c.bk = torch.zeros(B, smax, c.cw, dtype=A, device=DEV)
                c.bg = torch.zeros(B, smax, c.cw, dtype=A, device=DEV)
                c.ce = torch.zeros(B, self.C, c.hd, dtype=A, device=DEV)

    def _bufs(self):
        out = [self.kc]
        for c in self.series:
            out += [c.bk, c.bg, c.ce]
        return out

    def state_bytes(self):
        return sum(t.numel() * t.element_size() for t in self._bufs())

    def reset(self, b=None):
        pass

    def reset_rows(self, rows):
        pass

    def copy_rows(self, src, dst, n=None):
        for t in self._bufs():
            t[dst] = t[src]

    def fixed_bytes(self):
        return 0

    def kv_bytes_per_token(self):
        return self.kc.element_size() * (self.hd + sum(2 * c.cw + c.hd / self.r for c in self.series))

    # ------------------------------------------------------------------ shared math
    def _q(self, x, pos):
        qr = wrms(LIN(x, self.wqa), self.qan, self.eps)
        q = urms(LIN(qr, self.wqb).view(*x.shape[:-1], self.nh, self.hd), self.eps)
        kv = wrms(LIN(x, self.wkv), self.kvn, self.eps)
        return qr, self.rope(q, pos), self.rope(kv[..., None, :], pos)[..., 0, :]

    def _iscore(self, qr, x, pos, ents):
        """indexer score (..., E) of every query against entries ents (..., E, ihd) (broadcast on leading dims)."""
        ihd = self.ix.hd
        iq = self.ix.rope(LIN(qr, self.iwq).view(*qr.shape[:-1], -1, ihd), pos).float()  # (..., IH, ihd)
        sc = F.relu(torch.matmul(iq, ents.float().transpose(-1, -2))) * ihd ** -0.5  # (..., IH, E)
        w = LIN(x, self.iwp).float() * iq.shape[-2] ** -0.5
        return (sc * w[..., None]).sum(-2)

    def _attend(self, q, parts):
        """q (..., H, hd); parts: [(keys (..|1, K, hd), mask (..., K))] -> (..., H, hd) fp32 (sink column dropped)."""
        qf = q.float()
        sc = [torch.matmul(qf, k.float().transpose(-1, -2)).masked_fill(~m[..., None, :], NEG) * self.scale
              for k, m in parts]
        sk = self.sink.view(*([1] * (q.dim() - 2)), self.nh, 1).expand(*q.shape[:-1], 1)
        p = torch.softmax(torch.cat(sc + [sk], -1), -1)
        o, i = 0, 0
        for k, m in parts:
            K = k.shape[-2]
            o = o + torch.matmul(p[..., i:i + K], k.float())
            i += K
        return o

    def _out(self, o, pos, dt):
        o = self.rope(o.to(dt), pos, inverse=True)
        sh = o.shape[:-2]
        o = o.reshape(*sh, self.G, -1)
        y = torch.einsum("...gi,gri->...gr", o, self.woa.view(self.G, -1, o.shape[-1]).to(o.dtype))
        return LINEAR(y.reshape(-1, y.shape[-2] * y.shape[-1]), self.wob)

    def _refresh(self, bi, w0, n, wend):
        """recompute committed entries of windows w0 .. w0+n-1 (those < wend) of users bi from the raw buffers."""
        r = self.r
        P = ((w0[:, None] - 1) * r + torch.arange((n + 1) * r, device=DEV)).clamp(0, self.smax - 1)
        idx = (w0[:, None] + torch.arange(n, device=DEV))
        ok = (idx < wend[:, None])[..., None]
        idx = idx.clamp(max=self.C - 1)
        b2 = bi[:, None]
        for c in self.series:
            e = c.entries(c.bk[b2, P], c.bg[b2, P], w0)
            c.ce[b2, idx] = torch.where(ok, e.to(c.ce.dtype), c.ce[b2, idx])

    # ------------------------------------------------------------------ entry points
    def prefill(self, x, ctx, chunk=512):
        T, b, p0 = x.shape[0], ctx.b, ctx.pos0
        end = p0 + T
        pos = torch.arange(p0, end, device=x.device)
        qr, q, kv = self._q(x, pos)
        self.kc[b, p0:end] = kv
        bi = torch.tensor([b], device=DEV)
        if self.r:
            for c in self.series:
                c.bk[b, p0:end], c.bg[b, p0:end] = c.proj(x)
            w0, w1 = p0 // self.r, end // self.r
            if w1 > w0:
                self._refresh(bi, torch.tensor([w0], device=DEV), w1 - w0, torch.tensor([w1], device=DEV))
        out = []
        kp = torch.arange(end, device=x.device)
        for s0 in range(0, T, chunk):
            s1 = min(T, s0 + chunk)
            t = pos[s0:s1]
            m = (kp[None] <= t[:, None]) & (kp[None] > t[:, None] - self.win)
            parts = [(self.kc[b, :end][None], m)]
            if self.r:
                nE = end // self.r
                wv = torch.arange(nE, device=x.device)[None] < ((t + 1) // self.r)[:, None]  # (Q, nE)
                ents = self.comp.ce[b, :nE]
                if self.csa and nE:
                    si = self._iscore(qr[s0:s1], x[s0:s1], t, self.ix.ce[b, :nE]).masked_fill(~wv, NEG)
                    ti = si.topk(min(self.s["itopk"], nE), -1).indices
                    wv = wv & torch.zeros_like(wv).scatter(-1, ti, True)
                parts.append((ents[None], wv))
            out.append(self._attend(q[s0:s1], parts))
        return self._out(torch.cat(out, 0), pos, x.dtype)

    def tree(self, x, ctx):
        B, N = ctx.B, ctx.N
        pos = ctx.pos  # (B, N)
        L = ctx.lens.long()
        xb = x.view(B, N, -1)
        qr, q, kv = self._q(xb, pos)
        self._tkv = kv
        kp = torch.arange(self.smax, device=x.device)
        mc = (kp[None, None] < L[:, None, None]) & (kp[None, None] > pos[..., None] - self.win)  # (B, N, smax)
        anc = ctx.shape.anc[None].expand(B, N, N)
        mt = anc & (pos[:, None, :] > pos[..., None] - self.win)
        parts = [(self.kc[:, None], mc), (kv[:, None], mt)]
        if self.r:
            r = self.r
            raw = [c.proj(x) for c in self.series]
            self._traw = [(k.view(B, N, -1), g.view(B, N, -1)) for k, g in raw]
            X = (ctx.maxd + 1) // r + 1
            w0 = L // r  # (B,)
            P = (w0[:, None] - 1) * r + torch.arange((X + 1) * r, device=DEV)  # (B, S) source positions
            paths = ctx.shape.paths.long()  # (N, MAXL) root..node
            MAXL = paths.shape[1]
            j = (P - L[:, None]).clamp(0, MAXL - 1)  # (B, S)
            node = paths[:, j].permute(1, 0, 2)  # (B, N, S)
            committed = (P < L[:, None])[:, None, :, None]
            live = (P[:, None, :] <= pos[..., None])[..., None]
            Pc = P.clamp(0, self.smax - 1)
            bi = torch.arange(B, device=DEV)[:, None, None]
            wi = w0[:, None, None] + torch.arange(X, device=DEV)  # (B, 1, X)
            xv = wi < ((pos + 1) // r)[..., None]  # (B, N, X)
            cv = (torch.arange(self.C, device=DEV)[None] < w0[:, None])[:, None].expand(B, N, self.C)
            ents = []
            for c, (tk, tg) in zip(self.series, self._traw):
                ck, cg = c.bk[bi[..., 0], Pc][:, None], c.bg[bi[..., 0], Pc][:, None]  # (B, 1, S, cw)
                sk, sg = tk[bi, node], tg[bi, node]  # (B, N, S, cw)
                sk = torch.where(committed, ck, torch.where(live, sk, torch.zeros_like(sk)))
                sg = torch.where(committed, cg, torch.where(live, sg, torch.zeros_like(sg)))
                ents.append(c.entries(sk, sg, w0[:, None].expand(B, N)))  # (B, N, X, hd)
            if self.csa:
                si = torch.cat([self._iscore(qr, xb, pos, self.ix.ce[:, None]),
                                self._iscore(qr, xb, pos, ents[1])],
                               -1)
                vis = torch.cat([cv, xv], -1)
                si = si.masked_fill(~vis, NEG)
                ti = si.topk(min(self.s["itopk"], si.shape[-1]), -1).indices
                vis = vis & torch.zeros_like(vis).scatter(-1, ti, True)
                cv, xv = vis[..., :self.C], vis[..., self.C:]
            parts += [(self.comp.ce[:, None], cv), (ents[0], xv)]
        o = self._attend(q, parts)
        return self._out(o, pos, x.dtype)

    def commit(self, ctx):
        B, ML = ctx.acc_path.shape
        bi = torch.arange(B, device=DEV)[:, None].expand(B, ML)
        L = ctx.lens.long()
        dst = (L[:, None] + torch.arange(ML, device=DEV)[None]).clamp_(max=self.smax - 1)
        src = ctx.acc_path.long()
        self.kc[bi, dst] = self._tkv[bi, src]
        if self.r:
            for c, (tk, tg) in zip(self.series, self._traw):
                c.bk[bi, dst], c.bg[bi, dst] = tk[bi, src], tg[bi, src]
            r = self.r
            self._refresh(torch.arange(B, device=DEV), L // r, ML // r + 1, (L + ctx.acc_len.long()) // r)


@register("moe_ds4")
class MoEDS4:
    """routed MoE over per-expert w1 (gate) / w3 (up) / w2 (down): scores sqrtsoftplus | sigmoid | softmax of the
    router logits; experts chosen by top-k of score (+ correction bias) or by a frozen token-id table (hash); weights
    = gathered scores renormalised (+1e-20) * routed scale; clamped SwiGLU silu(min(g, l)) * clip(u, -l, l); plus a
    shared expert of the same form."""

    def __init__(self, s, W, g):
        p = s["prefix"]
        if g["tp"]["world"] > 1:
            raise NotImplementedError("moe_ds4 under tensor parallelism")
        E = s["E"]
        self.gu = torch.stack([torch.cat([W.get(f"{p}experts.{e}.w1.weight"), W.get(f"{p}experts.{e}.w3.weight")], 0)
                               for e in range(E)])
        self.dn = torch.stack([W.get(f"{p}experts.{e}.w2.weight") for e in range(E)])
        self.I = self.gu.shape[1] // 2
        self.rw = W.get(p + "gate.weight")
        self.rb = W.get(p + "gate.bias").float() if W.has(p + "gate.bias") else None
        self.tid = W.get(p + "gate.tid2eid").long() if s.get("hash") else None
        self.k, self.score, self.rs, self.lim = s["top_k"], s["score"], s["routed_scale"], s["limit"]
        self.sh = [W.get(p + f"shared_experts.{n}.weight") for n in ("w1", "w3", "w2")] if s.get("shared") else None
        self.g = g

    def _act(self, gt, up):
        return F.silu(gt.clamp(max=self.lim)) * up.clamp(-self.lim, self.lim)

    def _ffn(self, x, e):
        h = F.linear(x, self.gu[e].to(x.dtype))
        return F.linear(self._act(h[:, :self.I], h[:, self.I:]), self.dn[e].to(x.dtype))

    def __call__(self, x):
        lg = F.linear(x, self.rw.to(x.dtype)).float()
        sc = (F.softplus(lg).sqrt() if self.score == "sqrtsoftplus" else torch.sigmoid(lg) if self.score == "sigmoid"
              else torch.softmax(lg, -1))
        if self.tid is not None:
            ti = self.tid[self.g["tok"].long()]
        else:
            ti = (sc + self.rb if self.rb is not None else sc).topk(self.k, -1).indices
        w = sc.gather(1, ti)
        w = (w / (w.sum(-1, keepdim=True) + 1e-20) * self.rs).to(x.dtype)
        out = torch.zeros_like(x)
        if x.is_cuda:
            for e in range(self.gu.shape[0]):
                out += self._ffn(x, e) * (w * (ti == e)).sum(1)[:, None]
        else:
            for e in torch.unique(ti).tolist():
                rows, kk = torch.nonzero(ti == e, as_tuple=True)
                out.index_add_(0, rows, self._ffn(x[rows], e) * w[rows, kk, None])
        if self.sh is not None:
            g_, u_, d_ = self.sh
            out = out + LINEAR(self._act(LINEAR(x, g_), LINEAR(x, u_)), d_)
        return out

    def weights(self):
        return {"gu": self.gu, "dn": self.dn}


class HyperConn:
    """manifold-constrained hyper-connection: (pre, post, comb) from the flattened normed streams; Sinkhorn comb."""

    def __init__(self, W, p, n, iters, heps, eps, head=False):
        if head:
            self.fn, self.base, self.sc = (W.get(p + "hc_fn").float(), W.get(p + "hc_base").float(),
                                           W.get(p + "hc_scale").float())
        else:
            self.fn, self.base, self.sc = (W.get(p + "fn").float(), W.get(p + "base").float(),
                                           W.get(p + "scale").float())
        self.n, self.iters, self.heps, self.eps = n, iters, heps, eps

    def _mix(self, x):
        return F.linear(urms(x.reshape(x.shape[0], -1).float(), self.eps), self.fn)

    def head(self, x):
        pre = torch.sigmoid(self._mix(x) * self.sc + self.base) + self.heps
        return (pre[..., None] * x).sum(1).to(x.dtype)

    def __call__(self, x, f):
        n, mx = self.n, self._mix(x)
        b = self.base
        pre = torch.sigmoid(mx[:, :n] * self.sc[0] + b[:n]) + self.heps
        post = 2 * torch.sigmoid(mx[:, n:2 * n] * self.sc[1] + b[n:2 * n])
        comb = torch.softmax(mx[:, 2 * n:].view(-1, n, n) * self.sc[2] + b[2 * n:].view(n, n), -1) + self.heps
        comb = comb / (comb.sum(-2, keepdim=True) + self.heps)
        for _ in range(self.iters - 1):
            comb = comb / (comb.sum(-1, keepdim=True) + self.heps)
            comb = comb / (comb.sum(-2, keepdim=True) + self.heps)
        y = f((pre[..., None] * x).sum(1).to(x.dtype))
        dt = x.dtype
        return post.to(dt)[..., None] * y[:, None, :] + torch.matmul(comb.to(dt).transpose(-1, -2), x)
