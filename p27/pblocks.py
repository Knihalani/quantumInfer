"""Lane P27 blocks for the one engine (registered into gpu/engine/blocks.py REGISTRY; written once, reusable, no
model names).  Every block is tensor-parallel aware through g["tp"] = {"rank", "world", "group"}: it loads only its
shard (W.get(name, shard=...)) and returns a PARTIAL output that the residual wiring all-reduces (blocks.ALLREDUCE).

  dense_glu_act  dense gated MLP with a declared activation: silu (SwiGLU) or situ(beta, linear_beta)
  kda            Kimi Delta Attention (per-key-channel decay delta rule, short convs, gated RMSNorm output)
  mla            multi-head latent attention, absorbed decode/tree form, latent KV cache (kv_lora_rank + rope dims)
  moe            routed (+ shared) experts: sigmoid/softmax router + correction bias, (group-limited) top-k,
                 renormalise, routed scaling, optional latent projection (down -> experts -> norm -> up);
                 expert weights bf16 / mxfp4 / fp8-block; capacity-free exact dispatch; experts sharded TP or EP.
"""
import math

import torch
import torch.nn.functional as F
try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs: Triton kernels are never launched; torch reference paths run instead
    from kernels import triton, tl

import blocks as Bk
from blocks import register, rms, LINEAR
from kernels import gdn_paths
from dev import DEV, CUDA
import quant as Q

BF = torch.bfloat16


FAST = False  # fused Triton RMSNorm (core kernels.rms_fused) + torch.compile'd elementwise glue; False = torch ops
AR32 = True  # fp32 accumulation of TP partials; False uses the native low-precision collective (vLLM-style, fewer kernels/bytes)


def rmsn(x, w, eps, off):
    """RMSNorm with the HF rounding (one Triton kernel for 2-D bf16 rows; torch reference otherwise)."""
    if FAST and x.dim() == 2 and x.dtype == BF and x.stride(-1) == 1:
        from kernels import rms_fused
        return rms_fused(x, w, eps, off)
    return rms(x, w, eps, off)


def _maybe_compile(fn):
    if not FAST:
        return fn
    try:
        import torch._dynamo as dyn
        dyn.config.recompile_limit = max(getattr(dyn.config, "recompile_limit", 8), 64)
        return torch.compile(fn, dynamic=None, fullgraph=False)
    except Exception:  # noqa
        return fn


# ----------------------------------------------------------------------------------------------- comm helpers
def tp_of(g):
    return g.get("tp") or {"rank": 0, "world": 1, "group": None}


SYM_AR = True  # NVSHMEM symmetric-memory one-shot all-reduce: exact, CUDA-graph safe, ~10us vs ~24-40us NCCL at decode shapes
_SYMM = {"pool": None, "buf": {}, "ok": True}


def _symm_ar(y, t):
    """one-shot all-reduce through a cached symmetric-memory staging buffer; None if unavailable for this call."""
    if not SYM_AR or not _SYMM["ok"] or not y.is_cuda or y.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return None
    try:
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as sm
        if not sm.is_nvshmem_available():
            return None
        key = (tuple(y.shape), y.dtype, y.device.index)
        buf = _SYMM["buf"].get(key)
        if buf is None:
            if torch.cuda.is_current_stream_capturing():
                return None  # symmetric pool allocation is host-synchronising; warm shapes are cached eagerly
            if _SYMM["pool"] is None:
                _SYMM["pool"] = sm.get_mem_pool(y.device)
            with torch.cuda.use_mem_pool(_SYMM["pool"]):
                buf = torch.empty_like(y)
            _SYMM["buf"][key] = buf
        g = t["group"]
        gn = g.group_name if g is not None else dist.group.WORLD.group_name
        return torch.ops.symm_mem.one_shot_all_reduce_copy(buf, y.contiguous(), "sum", gn)
    except Exception:
        _SYMM["ok"] = False
        return None


def all_reduce(y, g):
    """sum of partial outputs over the TP group, accumulated in fp32, returned in y's dtype."""
    t = tp_of(g)
    if t["world"] == 1:
        return y
    import torch.distributed as dist
    if not AR32 and y.dtype in (torch.bfloat16, torch.float16):
        z = _symm_ar(y, t)
        if z is not None:
            return z
        dist.all_reduce(y, group=t["group"])
        return y
    yf = y.float()
    z = _symm_ar(yf, t)
    if z is not None:
        return z.to(y.dtype)
    dist.all_reduce(yf, group=t["group"])
    return yf.to(y.dtype)


def all_gather_last(y, g):
    """concatenate the ranks' shards along the last dim."""
    t = tp_of(g)
    if t["world"] == 1:
        return y
    import torch.distributed as dist
    W = t["world"]
    out = torch.empty((W,) + tuple(y.shape), dtype=y.dtype, device=y.device)
    dist.all_gather_into_tensor(out, y.contiguous(), group=t["group"])
    return out.movedim(0, -2).reshape(*y.shape[:-1], W * y.shape[-1])


QBLOCK = {"qn": 128, "qk": 128}  # block-fp8 tile (set from the checkpoint's quantization_config by the adapter)
MOE_BF16_GROUPED = False  # bf16 experts on CUDA: grouped Triton GEMM (quant.moe_bf16_gemm); off until GPU-validated
MOE_FP8A8 = False  # dynamic-fp8 activations for block-fp8 experts (published activation_scheme); validate quality first


import threading
_TL = threading.local()


def _handle(W, f):
    """thread-local safetensors handles (so several reader threads can load one rank's tensors concurrently)."""
    from safetensors import safe_open
    import os
    hs = getattr(_TL, "h", None)
    if hs is None:
        hs = _TL.h = {}
    key = (W.path, f)
    if key not in hs:
        hs[key] = safe_open(os.path.join(W.path, f), "pt", device="cpu")
    return hs[key]


def _slice(W, name, dim=None, a=None, b=None):
    """read tensor `name` (or only rows/cols [a, b) along dim) from storage to this rank's GPU."""
    h = _handle(W, W.map[name])
    if dim is None:
        return h.get_tensor(name).to(DEV, non_blocking=False)
    sl = h.get_slice(name)
    idx = [slice(None)] * len(sl.get_shape())
    idx[dim] = slice(a, b)
    return sl[tuple(idx)].to(DEV)


LOAD_THREADS = 16


def pmap(fn, items):
    """ordered parallel map with LOAD_THREADS reader threads (I/O bound weight loading)."""
    from concurrent.futures import ThreadPoolExecutor
    dev = torch.cuda.current_device() if CUDA else None

    def run(x):
        if CUDA:
            torch.cuda.set_device(dev)
        return fn(x)
    with ThreadPoolExecutor(LOAD_THREADS) as ex:
        return list(ex.map(run, items))


def _is_q(W, name):
    return name.endswith(".weight") and W.has(name[:-len(".weight")] + ".weight_scale_inv")


def _getw(W, name, dim=None, a=None, b=None):
    """weight (tensor, or QWeight for block-fp8) restricted to [a, b) along dim (None = whole)."""
    if not _is_q(W, name):
        return _slice(W, name, dim, a, b)
    sname = name[:-len(".weight")] + ".weight_scale_inv"
    qn, qk = QBLOCK["qn"], QBLOCK["qk"]
    if dim is None:
        w8, sc = _slice(W, name), _slice(W, sname)
    else:
        q = qn if dim == 0 else qk
        assert a % q == 0, (name, dim, a, q)
        w8 = _slice(W, name, dim, a, b)
        sc = _slice(W, sname, dim, a // q, (b + q - 1) // q)
    return Q.QWeight([("fp8blk", w8.contiguous(), sc.float().contiguous(), qn, qk)])


def _shape(W, name):
    from safetensors import safe_open
    import os
    with safe_open(os.path.join(W.path, W.map[name]), "pt") as h:
        return h.get_slice(name).get_shape()


def shard_rows(W, name, t, sections=None):
    """rows of weight `name` for this rank.  sections: row counts of concatenated sub-blocks, each split evenly."""
    if t["world"] == 1:
        return _getw(W, name)
    n = _shape(W, name)[0]
    sections = sections or [n]
    parts, o = [], 0
    for m in sections:
        c = m // t["world"]
        parts.append(_getw(W, name, 0, o + t["rank"] * c, o + (t["rank"] + 1) * c))
        o += m
    return Q.cat_rows(parts) if len(parts) > 1 else parts[0]


def shard_cols(W, name, t):
    if t["world"] == 1:
        return _getw(W, name)
    n = _shape(W, name)[1]
    c = n // t["world"]
    return _getw(W, name, 1, t["rank"] * c, (t["rank"] + 1) * c)


def full_w(W, name):
    return _getw(W, name)


def _act_glu(gu, inter, act):
    """gu (R, 2*inter) = [gate | up] -> (R, inter).  act = ("silu",) or ("situ", beta, linear_beta)."""
    gate, up = gu[:, :inter], gu[:, inter:]
    if act[0] == "silu":
        return F.silu(gate) * up
    if act[0] == "situ":
        b, lb = act[1], act[2]
        gf, uf = gate.float(), up.float()
        a = b * torch.tanh(gf / b) * torch.sigmoid(gf)
        if lb is not None:
            uf = lb * torch.tanh(uf / lb)
        return (a * uf).to(gu.dtype)
    raise NotImplementedError(act)


_act_glu_c = {}


def act_glu(gu, inter, act):
    key = (inter, tuple(act))
    if key not in _act_glu_c:
        _act_glu_c[key] = _maybe_compile(lambda g, _i=inter, _a=tuple(act): _act_glu(g, _i, _a))
    return _act_glu_c[key](gu)


@register("dense_glu_act")
class DenseGLUAct:
    """gate/up/down MLP, intermediate sharded across TP ranks (column- then row-parallel)."""

    def __init__(self, s, W, g):
        t = tp_of(g)
        p = s["prefix"]
        self.wgu = Q.cat_rows([shard_rows(W, p + s["gate"], t), shard_rows(W, p + s["up"], t)])
        self.wd = shard_cols(W, p + s["down"], t)
        self.inter = self.wd.shape[1]
        self.act = tuple(s["act"])

    def __call__(self, x):
        return LINEAR(act_glu(LINEAR(x, self.wgu), self.inter, self.act), self.wd)

    def weights(self):
        return {"wgu": self.wgu, "wd": self.wd}


# ----------------------------------------------------------------------------------------------- KDA
class _Conv:
    """depthwise causal conv (width K) + SiLU over channels C, state (B, K-1, C) of the last K-1 *inputs*."""

    @staticmethod
    def prefill(xc, cs_b, w):
        """xc (T, C) bf16, cs_b (K-1, C), w (C, K) -> y (T, C) bf16, new state (K-1, C)."""
        K = w.shape[1]
        cat = torch.cat([cs_b, xc], 0)
        y = F.conv1d(cat.t()[None].float(), w[:, None, :].float(), groups=w.shape[0])[0].t()
        return F.silu(y).to(xc.dtype), cat[-(K - 1):]

    @staticmethod
    def tree(X, cidx, w):
        """X (B, K-1+N, C) = [state | tree rows]; cidx (N, K) window rows -> (B*N, C)."""
        win = X[:, cidx]  # (B, N, K, C)
        y = (win.float() * w.t()[None, None].float()).sum(2)
        return F.silu(y).to(X.dtype).reshape(-1, X.shape[-1])


@register("kda")
class KimiDeltaAttention:
    """Kimi Delta Attention (fla KDA semantics: l2-normed q/k, scale dk^-1/2, per-key-channel log decay g in
    (lower_bound, 0), beta = sigmoid(b), delta rule, fp32 state (B, H, DK, DV)).  Heads sharded over TP ranks.
    g = lower_bound * sigmoid(exp(A_log)[d] * (f_b(f_a(x)) + dt_bias)) rounded to the activation dtype (as the
    reference does), output = o_proj(rmsnorm(o) * w * sigmoid(g_out(x))).  Prefill: fla chunk_kda when available
    (cross-checked against the path-walk kernel), tree/decode/commit: kernels.gdn_paths with vector decay."""

    def __init__(self, s, W, g):
        t = tp_of(g)
        self.t = t
        p = s["prefix"]
        H, D = s["heads"], s["head_dim"]
        assert H % t["world"] == 0
        self.H = H // t["world"]
        self.D = D
        self.K = s["conv"]
        self.lb = s["lower_bound"]
        self.eps = s["eps"]
        hd = self.H * D
        self.hd = hd
        self.wq = shard_rows(W, p + "q_proj.weight", t)
        self.wk = shard_rows(W, p + "k_proj.weight", t)
        self.wv = shard_rows(W, p + "v_proj.weight", t)
        self.wb = shard_rows(W, p + "b_proj.weight", t)
        self.wfa = full_w(W, p + "f_a_proj.weight")  # (D, d) replicated (small)
        self.wfb = shard_rows(W, p + "f_b_proj.weight", t)
        self.wga = self.wgb = None
        if W.has(p + "g_proj.weight"):
            self.wgo = shard_rows(W, p + "g_proj.weight", t)
        else:  # low-rank output gate g_b(g_a(x)) (Kimi-Linear)
            self.wga, self.wgb = full_w(W, p + "g_a_proj.weight"), shard_rows(W, p + "g_b_proj.weight", t)
            self.wgo = self.wq[:0]
        # one fused input projection [q | k | v | gate_out | b] (all row-sharded by heads)
        self.win = torch.cat([self.wq, self.wk, self.wv, self.wgo, self.wb], 0).contiguous()
        del self.wq, self.wk, self.wv, self.wgo, self.wb
        cw = []
        for n in ("q_conv1d", "k_conv1d", "v_conv1d"):
            w = full_w(W, p + n + ".weight")  # (C, 1, K)
            C = w.shape[0]
            c = C // t["world"]
            cw.append(w.reshape(C, -1)[t["rank"] * c:(t["rank"] + 1) * c])
        self.convw = torch.cat(cw, 0).contiguous()  # (3*hd, K)
        A = full_w(W, p + "A_log").float()
        # Kimi-Linear layout A_log (1, 1, H, 1): per-head rate, g = -exp(A) * softplus(f + dt_bias), no lower bound
        self.softplus = A.dim() == 4 and A.shape[-1] == 1 and A.numel() == H
        self.A_shared = A.numel() == D and not self.softplus  # per-channel decay shared by all heads (released K3)
        if self.softplus:
            A = A.reshape(H, 1)[t["rank"] * self.H:(t["rank"] + 1) * self.H]
            self.Aexp = A.exp()
        elif not self.A_shared:
            A = A.reshape(H, D)[t["rank"] * self.H:(t["rank"] + 1) * self.H]
        if not self.softplus:
            self.Aexp = A.exp().reshape(-1, D)  # (1 or H_local, D)
        dtb = full_w(W, p + "dt_bias").float().reshape(H, D)
        self.dtb = dtb[t["rank"] * self.H:(t["rank"] + 1) * self.H].contiguous()
        self.nw = full_w(W, p + "o_norm.weight")
        self.wo = shard_cols(W, p + "o_proj.weight", t)

    def weights(self):
        w = {"win": self.win, "wfa": self.wfa, "wfb": self.wfb, "wo": self.wo}
        if self.wga is not None:
            w.update(wga=self.wga, wgb=self.wgb)
        return w

    def alloc(self, B, smax):
        self.S = torch.zeros(B, self.H, self.D, self.D, dtype=torch.float32, device=DEV)
        self.cs = torch.zeros(B, self.K - 1, 3 * self.hd, dtype=Bk.ACT, device=DEV)

    def state_bytes(self):
        return self.S.numel() * 4 + self.cs.numel() * 2

    def reset(self, b=None):
        (self.S if b is None else self.S[b]).zero_()
        (self.cs if b is None else self.cs[b]).zero_()

    def fork(self, src, dst):
        """copy committed state of user src into users dst (LongTensor) -- shared-prompt worlds."""
        self.S[dst] = self.S[src]
        self.cs[dst] = self.cs[src]

    def _proj(self, x):
        hd = self.hd
        y = LINEAR(x, self.win)
        xc = y[:, :3 * hd]
        if self.wga is not None:
            go = LINEAR(LINEAR(x, self.wga), self.wgb)
            braw = y[:, 3 * hd:]
        else:
            go = y[:, 3 * hd:4 * hd]
            braw = y[:, 4 * hd:]
        f = LINEAR(LINEAR(x, self.wfa), self.wfb).float().view(-1, self.H, self.D)
        if self.softplus:
            gf = f + self.dtb[None]
            gdec = -self.Aexp[None] * torch.where(gf > 20.0, gf, torch.log1p(torch.exp(gf)))
        else:
            gdec = (self.lb * torch.sigmoid(self.Aexp[None] * (f + self.dtb[None]))).to(x.dtype).float()
        beta = torch.sigmoid(braw.float())
        return xc, go, gdec.contiguous(), beta.contiguous()

    def _post(self, o, go):
        R = o.shape[0]
        of = o.view(R, self.H, self.D).float()
        of = of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + self.eps) * self.nw.float()
        of = of * torch.sigmoid(go.view(R, self.H, self.D).float())
        return LINEAR(of.to(o.dtype).reshape(R, -1), self.wo)

    def prefill(self, x, ctx):
        b = ctx.b
        T = x.shape[0]
        xc, go, gdec, beta = self._proj(x)
        conv, self.cs[b] = _Conv.prefill(xc, self.cs[b], self.convw)
        hd = self.hd
        q, k, v = conv[:, :hd], conv[:, hd:2 * hd], conv[:, 2 * hd:]
        o = self._recur_prefill(q, k, v, gdec, beta, b, T)
        return self._post(o, go)

    def _recur_prefill(self, q, k, v, gdec, beta, b, T):
        if PREFILL_FLA:
            try:
                return self._fla_prefill(q, k, v, gdec, beta, b, T)
            except Exception as e:  # noqa
                print("kda: fla chunk_kda unavailable, path-walk prefill:", repr(e)[:200])
                _disable_fla()
        o = torch.empty(T, self.hd, dtype=q.dtype, device=q.device)
        CH = 4096
        for s0 in range(0, T, CH):
            n = min(CH, T - s0)
            path = torch.arange(n, dtype=torch.int32, device=q.device).view(1, 1, n)
            plen = torch.full((1, 1), n, dtype=torch.int32, device=q.device)
            S0 = self.S[b:b + 1]
            sl = slice(s0, s0 + n)
            # emit every row's output while walking the single chain path (store final state)
            gdn_paths(q[sl], k[sl], v[sl], gdec[sl], beta[sl], S0, path, plen, plen - 1, o[sl], n, self.H, self.H,
                      self.D, self.D, store=True, out=False, emit=True)
        return o

    def _fla_prefill(self, q, k, v, gdec, beta, b, T):
        from fla.ops.kda import chunk_kda
        H, D = self.H, self.D
        o, st = chunk_kda(q=q.view(1, T, H, D), k=k.view(1, T, H, D), v=v.view(1, T, H, D),
                          g=gdec.view(1, T, H, D).to(q.dtype), beta=beta.view(1, T, H),
                          initial_state=self.S[b:b + 1].clone(), output_final_state=True,
                          use_qk_l2norm_in_kernel=True, **FLA_KW)
        self.S[b] = st[0].float().view(H, D, D) if not FLA_T else st[0].float().view(H, D, D).transpose(-1, -2)
        return o.reshape(T, -1)

    def tree(self, x, ctx):
        B, N = ctx.B, ctx.N
        xc, go, gdec, beta = self._proj(x)
        X = torch.cat([self.cs, xc.view(B, N, -1)], 1)
        conv = _Conv.tree(X, ctx.cidx_for(self.K), self.convw)
        hd = self.hd
        q, k, v = conv[:, :hd], conv[:, hd:2 * hd], conv[:, 2 * hd:]
        o = torch.empty(B * N, hd, dtype=x.dtype, device=x.device)
        gdn_paths(q, k, v, gdec, beta, self.S, ctx.paths, ctx.plen, ctx.orow, o, N, self.H, self.H, self.D, self.D,
                  store=False, out=True)
        self._st = (X, q, k, v, gdec, beta)
        return self._post(o, go)

    def commit(self, ctx):
        X, q, k, v, gdec, beta = self._st
        B, N = ctx.B, ctx.N
        gdn_paths(q, k, v, gdec, beta, self.S, ctx.acc_path[:, None], ctx.acc_len[:, None], ctx.acc_len[:, None],
                  None, N, self.H, self.H, self.D, self.D, store=True, out=False)
        idx = ctx.cidx_for(self.K)[ctx.leaf][:, 1:]
        bi = torch.arange(B, device=X.device)[:, None]
        self.cs.copy_(X[bi, idx])


PREFILL_FLA = True
FLA_KW = {}
FLA_T = False


def _disable_fla():
    global PREFILL_FLA
    PREFILL_FLA = False


# ----------------------------------------------------------------------------------------------- MLA
@triton.jit
def _mla_dec_k(Q, CK, TK, ANC, LENS, OP, LP, N, scale, CH,
               sqr, sqh, sckb, scks, stkb, stkn, sor, soh, sos, slr, sls,
               H: tl.constexpr, HB: tl.constexpr, DL: tl.constexpr, DR: tl.constexpr, BS: tl.constexpr):
    """Absorbed MLA attention for tree rows.  Program (row r = b*N + i, split s): keys = committed cache positions
    [s*CH, min((s+1)*CH, lens[b])) plus (split 0 only) the N tree rows visible to row i (ancestor bits ANC[r]).
    Q (R, H, DL+DR) bf16; CK (B, Smax, DL+DR); TK (B, N, DL+DR).  Writes partial o (R, H, S, DL) fp32 and lse."""
    r = tl.program_id(0)
    s = tl.program_id(1)
    b = r // N
    L = tl.load(LENS + b)
    hh = tl.arange(0, HB)
    hm = hh < H
    dl = tl.arange(0, DL)
    dr = tl.arange(0, DR)
    ql = tl.load(Q + r * sqr + hh[:, None] * sqh + dl[None, :], mask=hm[:, None], other=0.0)
    qr = tl.load(Q + r * sqr + hh[:, None] * sqh + DL + dr[None, :], mask=hm[:, None], other=0.0)
    m_i = tl.full((HB,), float("-inf"), tl.float32)
    l_i = tl.zeros((HB,), tl.float32)
    acc = tl.zeros((HB, DL), tl.float32)
    lo = s * CH
    hi = tl.minimum(lo + CH, L)
    for k0 in range(lo, hi, BS):
        kk = k0 + tl.arange(0, BS)
        km = kk < hi
        cl = tl.load(CK + b * sckb + kk[:, None] * scks + dl[None, :], mask=km[:, None], other=0.0)
        cr = tl.load(CK + b * sckb + kk[:, None] * scks + DL + dr[None, :], mask=km[:, None], other=0.0)
        sc = (tl.dot(ql, tl.trans(cl)) + tl.dot(qr, tl.trans(cr))) * scale
        sc = tl.where(km[None, :], sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), cl)
        m_i = m_new
    if s == 0:
        anc = tl.load(ANC + r)
        jj = tl.arange(0, 16)
        for t0 in range(0, N, 16):
            kj = t0 + jj
            vis = (kj < N) & (((anc >> kj) & 1) != 0)
            cl = tl.load(TK + b * stkb + kj[:, None] * stkn + dl[None, :], mask=vis[:, None], other=0.0)
            cr = tl.load(TK + b * stkb + kj[:, None] * stkn + DL + dr[None, :], mask=vis[:, None], other=0.0)
            sc = (tl.dot(ql, tl.trans(cl)) + tl.dot(qr, tl.trans(cr))) * scale
            sc = tl.where(vis[None, :], sc, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(sc, 1))
            alpha = tl.where(m_new == float("-inf"), 1.0, tl.exp(m_i - m_new))
            p = tl.where(vis[None, :], tl.exp(sc - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), cl)
            m_i = m_new
    lse = tl.where(l_i > 0, m_i + tl.log(l_i), float("-inf"))
    o = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]
    tl.store(OP + r * sor + hh[:, None] * soh + s * sos + dl[None, :], o, mask=hm[:, None])
    tl.store(LP + (r * H + hh) * sls + s, lse, mask=hm)


class RopeTab:
    """cos/sin tables (fp32) for `rot` rotary dims; style "interleave" (pairs (0,1),(2,3).. -> output [evens | odds],
    the DeepSeek / GLM layout) or "half" (rotate_half)."""
    _c = {}

    def __init__(self, theta, rot, smax, style, scaling=None):
        key = (theta, rot, smax)
        if key not in RopeTab._c:
            inv = 1.0 / (theta ** (torch.arange(0, rot, 2, dtype=torch.float) / rot))
            if scaling:
                raise NotImplementedError("rope scaling (yarn): add the frequency interpolation")
            fr = torch.arange(smax, dtype=torch.float)[:, None] * inv[None]
            RopeTab._c[key] = (fr.cos().to(DEV), fr.sin().to(DEV))
        self.cos, self.sin = RopeTab._c[key]
        self.style = style

    def __call__(self, x, pos):
        """x (R, ..., rot) any float dtype, pos (R,) long -> rotated, same dtype (computed in fp32)."""
        global _rope_c
        if _rope_c is None:
            _rope_c = _maybe_compile(_rope_apply)
        return _rope_c(x, pos, self.cos, self.sin, self.style == "interleave")


_rope_c = None


def _rope_apply(x, pos, cos, sin, inter: bool):
    sh = [x.shape[0]] + [1] * (x.dim() - 2) + [-1]
    c, s_ = cos[pos].view(sh), sin[pos].view(sh)
    xf = x.float()
    if inter:
        x1, x2 = xf[..., 0::2], xf[..., 1::2]
    else:
        h = xf.shape[-1] // 2
        x1, x2 = xf[..., :h], xf[..., h:]
    return torch.cat([x1 * c - x2 * s_, x2 * c + x1 * s_], -1).to(x.dtype)


def _layernorm(x, w, b, eps):
    return F.layer_norm(x.float(), (x.shape[-1],), w.float(), b.float(), eps).to(x.dtype)


@register("mla")
class MLA:
    """Multi-head latent attention (DeepSeek-V2/V3/V3.2, GLM-5, Kimi), optionally with DSA (DeepSeek sparse
    attention: a lightning indexer picks the top-k keys per query; layers may reuse the previous indexer's top-k).
    q = q_b(norm(q_a(x))) (or q_proj(x)); [c ; k_rope] = kv_a(x); c = norm(c); [k_nope_h ; v_h] = kv_b_h(c).
    RoPE on the rope dims (interleave / half style) or NoPE; optional sigmoid output gate g_proj.
    Cache per token: c (kv_lora) + rotated k_rope (qk_rope), bf16, replicated on TP ranks (heads sharded); plus the
    indexer key (index_dim) for layers with their own indexer.
    Prefill: explicit K/V + SDPA (dense, or masked to the indexer's top-k when the context exceeds it).
    Tree/decode: absorbed form (q_lat = W_uk^T q_nope, o_h = W_uv o_lat); dense Triton kernel when the allocation
    never exceeds top-k (then DSA selects every key: identical), else indexer + gathered top-k keys."""

    def __init__(self, s, W, g):
        t = tp_of(g)
        self.t = t
        p = s["prefix"]
        H = s["heads"]
        assert H % t["world"] == 0
        self.H = H // t["world"]
        self.dn, self.dr, self.dv, self.dl = s["qk_nope"], s["qk_rope"], s["v_head"], s["kv_lora"]
        self.dq = self.dn + self.dr
        self.eps = s["eps"]
        self.off = g["norm_offset"]
        self.scale = s.get("scale") or self.dq ** -0.5
        if s.get("q_lora"):
            self.wqa = full_w(W, p + "q_a_proj.weight")
            self.qan = full_w(W, p + "q_a_layernorm.weight")
            self.wqb = shard_rows(W, p + "q_b_proj.weight", t)
        else:
            self.wqa = None
            self.wqb = shard_rows(W, p + "q_proj.weight", t)
        self.wkva = full_w(W, p + "kv_a_proj_with_mqa.weight")
        self.kvn = full_w(W, p + "kv_a_layernorm.weight")
        wkvb = shard_rows(W, p + "kv_b_proj.weight", t)
        wkvb = (wkvb.dequant(torch.float32) if isinstance(wkvb, Q.QWeight) else wkvb.float())
        wkvb = wkvb.view(self.H, self.dn + self.dv, self.dl)
        # absorbed-form factors kept in fp32 (exact dequantised values); explicit form for prefill
        self.wuk = wkvb[:, :self.dn].contiguous()
        self.wuv = wkvb[:, self.dn:].contiguous()
        self.wkvb = shard_rows(W, p + "kv_b_proj.weight", t)
        self.wg = shard_rows(W, p + "g_proj.weight", t) if s.get("gate") else None
        self.wo = shard_cols(W, p + "o_proj.weight", t)
        self.rope_spec = s.get("rope")
        ix = s.get("indexer")
        self.ix = ix
        if ix and ix.get("own"):
            ip = p + "indexer."
            self.iwq = full_w(W, ip + "wq_b.weight")
            self.iwk = full_w(W, ip + "wk.weight")
            self.ikn = (full_w(W, ip + "k_norm.weight"), full_w(W, ip + "k_norm.bias"))
            self.iww = full_w(W, ip + "weights_proj.weight")
        # q_b and the indexer query share the same qr input; row-concatenating them removes one latency-bound
        # decode GEMM per layer.  Likewise the output gate (when present) is an x-input projection.
        self.wqf, self._qrows = (None, [])
        if self.wqa is not None and ix and ix.get("own"):
            cfq = Q.cat_rows_fp8_padded([self.wqb, self.iwq])
            self.wqf, self._qrows = (cfq if cfq is not None else (None, []))
        # x-input projections row-concatenated by format: fp8 quantized projections in one block-fp8 GEMM and
        # unquantised indexer/gate projections in one bf16 GEMM (GLM deliberately leaves several indexer weights bf16;
        # mixing them into one kernel would lose the published fp8 weight path).
        xp, self._xrows, self._xkinds = [], [], []
        bp, self._brows, self._bkinds = [], [], []

        def xpart(kind, w):
            if isinstance(w, Q.QWeight) and len(w.segs) == 1 and w.segs[0][0] == "fp8blk":
                xp.append(w); self._xrows.append(w.shape[0]); self._xkinds.append(kind)
            else:
                bp.append(w); self._brows.append(w.shape[0]); self._bkinds.append(kind)
        if self.wqa is not None:
            xpart("qa", self.wqa)
        xpart("kv", self.wkva)
        if ix and ix.get("own"):
            xpart("ki", self.iwk); xpart("wi", self.iww)
        if self.wg is not None:
            xpart("g", self.wg)
        cf = Q.cat_rows_fp8_padded(xp) if len(xp) > 1 else None
        self.wxf, self._xrows = (cf if cf is not None else (None, []))
        self.wxb = Q.cat_rows(bp) if len(bp) > 1 else None
        self._bsingle = bp[0] if len(bp) == 1 else None

    def weights(self):
        w = {"wqb": self.wqb, "wkva": self.wkva, "wo": self.wo, "wkvb": self.wkvb}
        if self.wqa is not None:
            w["wqa"] = self.wqa
        if self.wg is not None:
            w["wg"] = self.wg
        if self.ix and self.ix.get("own"):
            w.update(iwq=self.iwq, iwk=self.iwk, iww=self.iww)
        return w

    def alloc(self, B, smax):
        self.cache = torch.zeros(B, smax, self.dl + self.dr, dtype=Bk.ACT, device=DEV)
        self.smax = smax
        self.rope = None
        if self.rope_spec is not None:
            r = self.rope_spec
            self.rope = RopeTab(r["theta"], self.dr, smax + 64, r.get("style", "interleave"), r.get("scaling"))
        self.sparse = bool(self.ix) and smax > self.ix["topk"]
        if self.ix and self.ix.get("own"):
            self.kcache = torch.zeros(B, smax, self.ix["dim"], dtype=Bk.ACT, device=DEV)

    def state_bytes(self):
        n = self.cache.numel() * 2
        if hasattr(self, "kcache"):
            n += self.kcache.numel() * 2
        return n

    def reset(self, b=None):
        pass

    def fork(self, src, dst, L):
        self.cache[dst, :L] = self.cache[src, :L]
        if hasattr(self, "kcache"):
            self.kcache[dst, :L] = self.kcache[src, :L]

    # ---- projections
    def _xproj(self, x):
        """the x-input projections as (q_a, kv_a, indexer_k, indexer_w); one fused GEMM when formats allow."""
        self._g0 = None
        if self.wxf is None:
            qa = LINEAR(x, self.wqa) if self.wqa is not None else None
            kv = LINEAR(x, self.wkva)
            ki = LINEAR(x, self.iwk) if self.ix and self.ix.get("own") else None
            wi = LINEAR(x, self.iww) if self.ix and self.ix.get("own") else None
            return qa, kv, ki, wi
        got = {}
        if self.wxf is not None:
            z = LINEAR(x, self.wxf)
            o = 0
            qn = self.wxf.segs[0][3]
            for kind, n in zip(self._xkinds, self._xrows):
                got[kind] = z[:, o:o + n]
                o += (-n) % qn + n  # skip the zero row-padding after this logical output
        if self.wxb is not None:
            z = LINEAR(x, self.wxb)
            o = 0
            for kind, n in zip(self._bkinds, self._brows):
                got[kind] = z[:, o:o + n]
                o += n
        elif self._bsingle is not None:
            got[self._bkinds[0]] = LINEAR(x, self._bsingle)
        self._g0 = got.get("g")
        return got.get("qa"), got.get("kv"), got.get("ki"), got.get("wi")

    def _q(self, x, pos, qa=None):
        self._qi0 = None
        if self.wqa is not None:
            qr = rmsn(LINEAR(x, self.wqa) if qa is None else qa, self.qan, self.eps, self.off)
            if self.wqf is not None:
                z = LINEAR(qr, self.wqf)
                n0 = self._qrows[0]
                q = z[:, :n0]
                o = n0 + ((-n0) % self.wqf.segs[0][3])
                self._qi0 = z[:, o:o + self._qrows[1]]
            else:
                q = LINEAR(qr, self.wqb)
        else:
            qr = None
            q = LINEAR(x, self.wqb)
        q = q.view(-1, self.H, self.dq)
        if self.rope is not None:
            q = torch.cat([q[..., :self.dn], self.rope(q[..., self.dn:], pos)], -1)
        return q, qr

    def _ckv(self, x, pos, y=None):
        y = LINEAR(x, self.wkva) if y is None else y
        c = rmsn(y[:, :self.dl], self.kvn, self.eps, self.off)
        kr = y[:, self.dl:]
        if self.rope is not None:
            kr = self.rope(kr, pos)
        return torch.cat([c, kr], -1)  # (R, dl + dr)

    def _ix_qkw(self, x, qr, pos, ki0=None, wi0=None):
        """indexer query (R, Hi, Di), key (R, Di), head weights (R, Hi) fp32."""
        ix = self.ix
        Hi, Di = ix["heads"], ix["dim"]
        qi = (self._qi0 if self._qi0 is not None else LINEAR(qr, self.iwq)).view(-1, Hi, Di)
        ki = _layernorm(LINEAR(x, self.iwk) if ki0 is None else ki0, self.ikn[0], self.ikn[1], 1e-6)
        if self.rope is not None:
            rr = self.dr
            qi = torch.cat([self.rope(qi[..., :rr], pos), qi[..., rr:]], -1)
            ki = torch.cat([self.rope(ki[:, None, :rr], pos)[:, 0], ki[:, rr:]], -1)
        wi = (LINEAR(x, self.iww) if wi0 is None else wi0).float() * (Hi ** -0.5)
        return qi, ki, wi

    @staticmethod
    def _ix_scores(qi, kk, wi, Di):
        """sum_h w_h relu(q_h . k / sqrt(Di)) in fp32: qi (R, Hi, Di), kk (1, S, Di) -> (R, S); head loop keeps the
        working set at R x S."""
        kf = kk[0].float()
        acc = None
        for h in range(qi.shape[1]):
            sh = F.relu((qi[:, h].float() @ kf.t()) * (Di ** -0.5)) * wi[:, h:h + 1]
            acc = sh if acc is None else acc + sh
        return acc

    def _out(self, o, x):
        R = o.shape[0]
        o = o.reshape(R, -1)
        if self.wg is not None:
            o = o * torch.sigmoid(self._g0 if getattr(self, "_g0", None) is not None else LINEAR(x, self.wg))
        return LINEAR(o, self.wo)

    # ---- prefill
    def prefill(self, x, ctx):
        b, p0 = ctx.b, ctx.pos0
        T = x.shape[0]
        pos = torch.arange(p0, p0 + T, device=x.device)
        qa0, kv0, ki0, wi0 = self._xproj(x)
        q, qr = self._q(x, pos, qa0)
        ckv = self._ckv(x, pos, kv0)
        self.cache[b, p0:p0 + T] = ckv
        S = p0 + T
        if self.ix and self.ix.get("own"):
            qi, ki, wi = self._ix_qkw(x, qr, pos, ki0, wi0)
            self.kcache[b, p0:p0 + T] = ki
        cc = self.cache[b, :S]
        kv = LINEAR(cc[:, :self.dl].contiguous(), self.wkvb).view(S, self.H, self.dn + self.dv)
        k = torch.cat([kv[..., :self.dn], cc[:, None, self.dl:].expand(S, self.H, self.dr)], -1)
        v = kv[..., self.dn:]
        kh, vh = k.transpose(0, 1)[None], v.transpose(0, 1)[None]
        causal = torch.arange(S, device=x.device)[None] <= pos[:, None]  # (T, S)
        if self.ix and S > self.ix["topk"]:
            # DSA: own indexer, or the top-k of the previous indexer layer in this forward (ctx slot)
            if self.ix.get("own"):
                kk = self.kcache[b:b + 1, :S]
                tops = []
                for c0 in range(0, T, 1024):
                    sc = self._ix_scores(qi[c0:c0 + 1024], kk, wi[c0:c0 + 1024], self.ix["dim"])
                    sc = sc.masked_fill(~causal[c0:c0 + 1024], float("-inf"))
                    tops.append(sc.topk(self.ix["topk"], -1).indices)
                ctx.__dict__.setdefault("_topk", {})["cur"] = torch.cat(tops, 0)
            top = ctx._topk["cur"]
            sel = torch.zeros(T, S, dtype=torch.bool, device=x.device).scatter_(1, top, True)
            mask = sel & causal
        else:
            mask = None
        qh = q.transpose(0, 1)[None]
        if mask is None and p0 == 0:
            o = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True, scale=self.scale)
        else:
            o = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask if mask is not None else causal,
                                               scale=self.scale)
        return self._out(o[0].transpose(0, 1), x)

    # ---- tree / decode
    def tree(self, x, ctx):
        B, N = ctx.B, ctx.N
        R = B * N
        pos = ctx.pos.reshape(-1)
        qa0, kv0, ki0, wi0 = self._xproj(x)
        q, qr = self._q(x, pos, qa0)  # (R, H, dq)
        ql = torch.einsum("rhn,hnl->rhl", q[..., :self.dn].float(), self.wuk).to(Bk.ACT)
        qa = torch.cat([ql, q[..., self.dn:]], -1).contiguous()  # (R, H, dl + dr)
        ckv = self._ckv(x, pos, kv0).view(B, N, -1).contiguous()
        self._tk = ckv
        if not hasattr(ctx, "_anc"):
            ctx._anc = _anc_bits(ctx)
        if self.ix and self.ix.get("own"):
            qi, ki, wi = self._ix_qkw(x, qr, pos, ki0, wi0)
            self._tki = ki.view(B, N, -1)
        if not self.sparse:
            o_lat = mla_attend(qa, self.cache, ckv, ctx._anc, ctx.lens, N, self.scale, self.dl, self.dr, self.smax)
        else:
            o_lat = self._sparse_tree(qa, ckv, ctx, (qi, ki, wi) if self.ix.get("own") else None)
        o = torch.einsum("rhl,hvl->rhv", o_lat, self.wuv).to(Bk.ACT)
        return self._out(o, x)

    def _sparse_tree(self, qa, ckv, ctx, ixq):
        B, N = ctx.B, ctx.N
        R = B * N
        S = self.smax
        dev = qa.device
        jj = torch.arange(N, device=dev)
        anc = ((ctx._anc.view(B, N, 1).long() >> jj.view(1, 1, N)) & 1).bool()  # (B, N, N) visible tree keys
        valid_c = (torch.arange(S, device=dev)[None] < ctx.lens.long()[:, None])  # (B, S)
        if ixq is not None:
            qi, ki, wi = ixq
            Di = self.ix["dim"]
            qi4 = qi.view(B, N, -1, Di)
            sc_c = torch.einsum("bnhd,bsd->bnhs", qi4.float(), self.kcache.float()) * (Di ** -0.5)
            sc_c = torch.einsum("bnh,bnhs->bns", wi.view(B, N, -1), F.relu(sc_c))
            sc_t = torch.einsum("bnhd,bmd->bnhm", qi4.float(), self._tki.float()) * (Di ** -0.5)
            sc_t = torch.einsum("bnh,bnhm->bnm", wi.view(B, N, -1), F.relu(sc_t))
            sc = torch.cat([sc_c.masked_fill(~valid_c[:, None], float("-inf")),
                            sc_t.masked_fill(~anc, float("-inf"))], -1)  # (B, N, S + N)
            top = sc.topk(self.ix["topk"], -1).indices
            ctx.__dict__.setdefault("_topk", {})["cur"] = top
        top = ctx._topk["cur"]  # (B, N, K) into [cache S | tree N] (own, or the previous indexer layer's)
        vis = torch.cat([valid_c[:, None].expand(B, N, S), anc], -1).gather(2, top)  # (B, N, K)
        allk = torch.cat([self.cache, ckv], 1)  # (B, S + N, dl + dr)
        bi = torch.arange(B, device=dev)[:, None, None]
        kv = allk[bi, top]  # (B, N, K, dl + dr)
        qa4 = qa.view(B, N, self.H, -1).float()
        s = torch.einsum("bnhd,bnkd->bnhk", qa4, kv.float()) * self.scale
        s = s.masked_fill(~vis[:, :, None], float("-inf"))
        p = torch.softmax(s, -1)
        o = torch.einsum("bnhk,bnkd->bnhd", p, kv[..., :self.dl].float())
        return o.reshape(R, self.H, self.dl)

    def commit(self, ctx):
        B, ML = ctx.acc_path.shape
        bi = torch.arange(B, device=DEV)[:, None].expand(B, ML)
        dst = (ctx.lens.long()[:, None] + torch.arange(ML, device=DEV)[None]).clamp_(max=self.smax - 1)
        src = ctx.acc_path.long()
        self.cache[bi, dst] = self._tk[bi, src]
        if hasattr(self, "kcache"):
            self.kcache[bi, dst] = self._tki[bi, src]


def _anc_bits(ctx):
    """(B*N,) int64: bit j set iff tree row j is an ancestor-or-self of the row (N <= 63)."""
    B, N = ctx.B, ctx.N
    assert N <= 63
    P = ctx.paths.long()  # (B, N, MAXL)
    bits = torch.zeros(B, N, dtype=torch.long, device=P.device)
    ML = P.shape[-1]
    for j in range(ML):
        valid = j < ctx.plen.long()
        bits = bits | torch.where(valid, 1 << P[..., j], torch.zeros_like(bits))
    return bits.reshape(-1)


MLA_CH = 512


def mla_attend_torch(qa, cache, tk, anc, lens, N, scale, dl, dr):
    """reference: N tree rows per user over the committed latent cache (< lens) + their ancestor tree keys, fp32."""
    B, S, D = cache.shape
    R, H, _ = qa.shape
    q = qa.view(B, N, H, -1).float()
    valid = torch.arange(S, device=qa.device)[None] < lens.long()[:, None]
    sc = (torch.einsum("bnhd,bsd->bnhs", q, cache.float()) * scale).masked_fill(~valid[:, None, None], float("-inf"))
    jj = torch.arange(N, device=qa.device)
    am = ((anc.view(B, N, 1).long() >> jj.view(1, 1, N)) & 1).bool()
    st = (torch.einsum("bnhd,bmd->bnhm", q, tk.float()) * scale).masked_fill(~am[:, :, None], float("-inf"))
    p = torch.softmax(torch.cat([sc, st], -1), -1)
    kv = torch.cat([cache[..., :dl], tk[..., :dl]], 1).float()
    return torch.einsum("bnhk,bkd->bnhd", p, kv).reshape(R, H, dl)


def mla_attend(qa, cache, tk, anc, lens, N, scale, dl, dr, smax):
    if not qa.is_cuda or cache.dtype == torch.float32:  # f32a: fp32 latent cache -> torch path (kernel is bf16)
        return mla_attend_torch(qa, cache, tk, anc, lens, N, scale, dl, dr)
    R, H, _ = qa.shape
    NS = triton.cdiv(smax, MLA_CH)
    op = torch.empty(R, H, NS, dl, dtype=torch.float32, device=qa.device)
    lp = torch.empty(R, H, NS, dtype=torch.float32, device=qa.device)
    HB = max(16, triton.next_power_of_2(H))
    _mla_dec_k[(R, NS)](qa, cache, tk, anc, lens, op, lp, N, scale, MLA_CH,
                        qa.stride(0), qa.stride(1), cache.stride(0), cache.stride(1), tk.stride(0), tk.stride(1),
                        op.stride(0), op.stride(1), op.stride(2), 0, NS,
                        H=H, HB=HB, DL=dl, DR=dr, BS=32, num_warps=4 if HB <= 16 else 8)
    m = lp.max(-1, keepdim=True).values
    w = torch.exp(lp - m)
    w = torch.where(torch.isfinite(lp), w, torch.zeros_like(w))
    return (op * w[..., None]).sum(2) / w.sum(-1, keepdim=True)


# ----------------------------------------------------------------------------------------------- MoE
_route_c = None


def _route_fn(x, wr, bias, k: int, sigmoid: bool, renorm: bool, rscale: float, n_group: int, topk_group: int):
    """router: fp32 logits, sigmoid/softmax scores, + correction bias for the choice only, (group-limited) top-k,
    renormalise, routed scaling -- the reference's order of operations."""
    z = F.linear(x.float(), wr)  # (R, E) fp32
    if x.is_cuda and n_group == 1:
        from kernels import moe_router
        return moe_router(z, k, sigmoid, bias, renorm and k > 1, rscale)
    sc = torch.sigmoid(z) if sigmoid else torch.softmax(z, -1)
    ch = sc + bias[None] if bias is not None else sc
    E = wr.shape[0]
    if n_group > 1 and n_group > topk_group:
        R = ch.shape[0]
        gs = ch.view(R, n_group, -1).topk(2, -1)[0].sum(-1)
        gi = gs.topk(topk_group, -1, sorted=False)[1]
        gm = torch.zeros_like(gs).scatter_(1, gi, 1.0)
        ch = ch.masked_fill(~gm[:, :, None].expand(R, n_group, E // n_group).reshape(R, -1).bool(), float("-inf"))
    idx = ch.topk(k, -1, sorted=False)[1]
    w = sc.gather(1, idx)
    if k > 1 and renorm:
        w = w / (w.sum(-1, keepdim=True) + 1e-20)
    return idx, w * rscale


class Experts:
    """Routed expert weights in their published code (bf16 / mxfp4 / fp8-block), stacked (E_local, N, K...).
    TP mode: every rank holds all experts, intermediate dim sharded.  EP mode: rank holds experts
    [e0, e0+E_local) whole."""

    def __init__(self, s, W, t, mode):
        p = s["prefix"]
        E = s["n_experts"]
        self.mode = mode
        if mode == "ep":
            assert E % t["world"] == 0
            self.El = E // t["world"]
            self.e0 = t["rank"] * self.El
            ish = None
        else:
            self.El, self.e0 = E, 0
            ish = t
        names = s["expert_names"]  # gate, up, down
        self.fmt = s["expert_format"]
        def one(e):
            ep = f"{p}{s['experts_key']}.{e}."
            return self._load(W, ep, names[0], names[1], ish, "rows"), self._load(W, ep, names[2], None, ish, "cols")
        res = pmap(one, range(self.e0, self.e0 + self.El))
        g13, d2 = [r[0] for r in res], [r[1] for r in res]
        if self.fmt == "fp8blk":
            self.w13 = torch.stack([torch.cat([a[0].segs[0][1], a[1].segs[0][1]], 0) for a in g13])
            self.s13 = torch.stack([torch.cat([a[0].segs[0][2], a[1].segs[0][2]], 0) for a in g13])
            self.w2 = torch.stack([a.segs[0][1] for a in d2])
            self.s2 = torch.stack([a.segs[0][2] for a in d2])
            self.inter = self.w2.shape[2]
        elif self.fmt == "mxfp4":
            self.w13p = torch.stack([a[0] for a in g13])
            self.w13s = torch.stack([a[1] for a in g13])
            self.w2p = torch.stack([a[0] for a in d2])
            self.w2s = torch.stack([a[1] for a in d2])
            self.inter = self.w2p.shape[2] * 2
        else:
            self.w13 = torch.stack(g13)
            self.w2 = torch.stack(d2)
            self.inter = self.w2.shape[2]

    def _load(self, W, ep, a, b, t, how):
        """returns (packed, scale) for mxfp4 or a bf16 tensor; rows: cat(a, b) row-sharded; cols: a col-sharded."""
        if self.fmt == "mxfp4":
            def g(n, part):
                key = ep + n + "." + part
                if t is None or t["world"] == 1:
                    return full_w(W, key)
                return (shard_rows if how == "rows" else shard_cols)(W, key, t)
            if how == "rows":
                return (torch.cat([g(a, "weight_packed"), g(b, "weight_packed")], 0),
                        torch.cat([g(a, "weight_scale"), g(b, "weight_scale")], 0))
            return g(a, "weight_packed").contiguous(), g(a, "weight_scale").contiguous()
        if self.fmt == "fp8blk":  # (gate, up) QWeights or down QWeight; TP slices block-aligned
            tt = t or {"world": 1, "rank": 0}
            if how == "rows":
                return (shard_rows(W, ep + a + ".weight", tt), shard_rows(W, ep + b + ".weight", tt))
            return shard_cols(W, ep + a + ".weight", tt)
        if how == "rows":
            if t is None or t["world"] == 1:
                return torch.cat([full_w(W, ep + a + ".weight"), full_w(W, ep + b + ".weight")], 0)
            return torch.cat([shard_rows(W, ep + a + ".weight", t), shard_rows(W, ep + b + ".weight", t)], 0)
        return full_w(W, ep + a + ".weight") if (t is None or t["world"] == 1) else shard_cols(W, ep + a + ".weight", t)

    def ep_to_tp(self, t):
        """Generic EP -> TP re-layout over NVLink (all-to-all): experts are LOADED whole (contiguous reads, each
        byte read once from storage) and then every rank keeps a 1/world slice of the intermediate dim of ALL
        experts, so a decode step reads 1/world of each active expert on every rank (balanced) instead of whole
        experts on the ranks that own them.  Block-fp8 slices stay block aligned (asserted)."""
        import torch.distributed as dist
        W, r = t["world"], t["rank"]
        assert self.mode == "ep" and self.fmt == "fp8blk"
        I = self.inter
        c = I // W
        qn, qk = QBLOCK["qn"], QBLOCK["qk"]
        assert c % qn == 0 and c % qk == 0, (I, W, qn, qk)

        def a2a(x, piece):
            """x (El, ...) -> list over destination ranks q of piece(x, q); exchange; returns (E, ...) ordered."""
            send = torch.stack([piece(x, q) for q in range(W)])  # (W, El, ...)
            recv = torch.empty_like(send)
            dist.all_to_all_single(recv.view(W, -1), send.view(W, -1).contiguous(), group=t["group"])
            return recv.reshape(W * self.El, *send.shape[2:])  # rank-major = expert order
        cs, cqs = c, c // qn
        g13 = lambda x, q: torch.cat([x[:, q * cs:(q + 1) * cs], x[:, I + q * cs:I + (q + 1) * cs]], 1).contiguous()
        g13s = lambda x, q: torch.cat([x[:, q * cqs:(q + 1) * cqs], x[:, I // qn + q * cqs:I // qn + (q + 1) * cqs]],
                                      1).contiguous()
        cks = c // qk
        g2 = lambda x, q: x[:, :, q * cs:(q + 1) * cs].contiguous()
        g2s = lambda x, q: x[:, :, q * cks:(q + 1) * cks].contiguous()
        self.w13 = a2a(self.w13.view(torch.uint8), g13).view(torch.float8_e4m3fn)
        self.s13 = a2a(self.s13, g13s)
        self.w2 = a2a(self.w2.view(torch.uint8), g2).view(torch.float8_e4m3fn)
        self.s2 = a2a(self.s2, g2s)
        self.El, self.e0, self.mode = W * self.El, 0, "tp"
        self.inter = c

    def nbytes(self):
        if self.fmt == "fp8blk":
            return sum(x.numel() * x.element_size() for x in (self.w13, self.s13, self.w2, self.s2))
        if self.fmt == "mxfp4":
            return sum(x.numel() for x in (self.w13p, self.w13s, self.w2p, self.w2s))
        return 2 * (self.w13.numel() + self.w2.numel())


@register("moe")
class MoE:
    def __init__(self, s, W, g):
        t = tp_of(g)
        self.t, self.g = t, g
        p = s["prefix"]
        self.k = s["top_k"]
        self.E = s["n_experts"]
        self.score = s["score"]  # sigmoid | softmax
        self.renorm = s["renorm"]
        self.rscale = s["routed_scale"]
        self.n_group, self.topk_group = s.get("n_group", 1), s.get("topk_group", 1)
        self.wr = full_w(W, p + s["router"] + ".weight").float()  # replicated, fp32 (reference computes in fp32)
        bn = p + (s.get("router_bias_name") or s["router"] + ".e_score_correction_bias")
        self.bias = full_w(W, bn).float() if s.get("router_bias") else None
        self.act = tuple(s["act"])
        self.mode = s.get("shard", "tp") if t["world"] > 1 else "tp"
        self._pending_tp = None
        if self.mode == "ep_tp":  # load as EP (contiguous reads); re-layout to TP over NVLink later, in layer order
            self.ex = Experts(s, W, t, "ep")
            self._pending_tp = t
        else:
            self.ex = Experts(s, W, t, self.mode)
        self.latent = s.get("latent")
        if self.latent:
            self.wld = shard_rows(W, p + self.latent["down"], t)  # column-parallel -> all-gather
            self.ln = full_w(W, p + self.latent["norm"]) if self.latent.get("norm") else None
            self.wlu = shard_cols(W, p + self.latent["up"], t)  # row-parallel -> partial
            self.eps = s["eps"]
        self.shared = None
        if s.get("shared"):
            sh = s["shared"]
            self.shared = DenseGLUAct({"prefix": p + sh["prefix"], "gate": sh["gate"], "up": sh["up"],
                                       "down": sh["down"], "act": s["act"]}, W, g)
            self.shared_gate = full_w(W, p + sh["gate_w"]) if sh.get("gate_w") else None
        self.n_shared = 1
        self.BM = 16

    def weights(self):
        w = {}
        if self.latent:
            w.update(wld=self.wld, wlu=self.wlu)
        return w

    def route(self, x):
        global _route_c
        if _route_c is None:
            _route_c = _maybe_compile(_route_fn)
        return _route_c(x, self.wr, self.bias, self.k, self.score == "sigmoid", self.renorm, self.rscale,
                        self.n_group, self.topk_group)

    def _experts(self, xe, idx, w):
        """xe (R, Din) bf16 -> sum_k w_k expert_k(xe) (R, Dout) fp32 PARTIAL (TP: intermediate shard; EP: local)."""
        R = xe.shape[0]
        ex = self.ex
        if not xe.is_cuda or (ex.fmt == "bf16" and not (xe.dtype == ex.w13.dtype == torch.bfloat16 and MOE_BF16_GROUPED)):
            return self._experts_loop(xe, idx, w)
        small_fp8 = False  # CUDA-core small-row fp8 was exact but slower than tensor cores on H100 microbench
        BM = 16 if R * self.k <= 4 * ex.El else 64  # static per shape (graph-safe); big blocks for prefill
        pr, be, po = Q.moe_align(idx, ex.El, ex.e0, BM)
        pr2 = torch.where(pr >= 0, torch.arange(pr.shape[0], device=pr.device, dtype=pr.dtype), pr)  # slot rows
        if ex.fmt == "fp8blk":
            qn, qk = QBLOCK["qn"], QBLOCK["qk"]
            gv = (1 if R == 1 else BM) if small_fp8 else False
            gemm = Q.moe_fp8a8_gemm if MOE_FP8A8 else Q.moe_fp8_gemm
            if False and not MOE_FP8A8 and self.act[0] == "silu" and ex.w13.shape[1] == 2 * ex.inter and ex.inter % qn == 0 and ex.inter % 64 == 0 and ex.w13.shape[2] % qk == 0:
                a = Q.moe_fp8glu_gemm(xe, ex.w13, ex.s13, qn, qk, pr, be, BM, ex.inter)
            else:
                h = gemm(xe, ex.w13, ex.s13, qn, qk, pr, be, BM, gemv1=gv) if not MOE_FP8A8 else gemm(xe, ex.w13, ex.s13, qn, qk, pr, be, BM)
                a = act_glu(h, ex.inter, self.act)
            y = (gemm(a, ex.w2, ex.s2, qn, qk, pr2, be, BM, out_dtype=torch.float32, gemv1=gv) if not MOE_FP8A8
                 else gemm(a, ex.w2, ex.s2, qn, qk, pr2, be, BM, out_dtype=torch.float32))
        elif ex.fmt == "mxfp4":
            h = Q.moe_fp4_gemm(xe, ex.w13p, ex.w13s, pr, be, BM)
            a = act_glu(h, ex.inter, self.act)
            y = Q.moe_fp4_gemm(a, ex.w2p, ex.w2s, pr2, be, BM, out_dtype=torch.float32)
        else:  # bf16: expert outputs rounded to bf16 (= _experts_loop), weighted sum in fp32
            h = Q.moe_bf16_gemm(xe, ex.w13, pr, be, BM)
            a = act_glu(h, ex.inter, self.act)
            y = Q.moe_bf16_gemm(a.to(torch.bfloat16), ex.w2, pr2, be, BM).float()
        # fused expert gather + routed-weight sum (same fp32 arithmetic, without materialising/gathering all pairs)
        return Q.moe_combine(y, po, w, R, self.k)

    def _expert_w(self, e):
        """local expert e -> (w13 (2I, K), w2 (D, I)) as plain tensors (dequantised fp32 for coded formats)."""
        ex = self.ex
        if ex.fmt == "fp8blk":
            qn, qk = QBLOCK["qn"], QBLOCK["qk"]
            return (Q.fp8blk_dequant(ex.w13[e], ex.s13[e], torch.float32, qn, qk),
                    Q.fp8blk_dequant(ex.w2[e], ex.s2[e], torch.float32, qn, qk))
        if ex.fmt == "mxfp4":
            return Q.mxfp4_dequant(ex.w13p[e], ex.w13s[e]), Q.mxfp4_dequant(ex.w2p[e], ex.w2s[e])
        return ex.w13[e], ex.w2[e]

    def _experts_loop(self, xe, idx, w):
        """exact per-expert dispatch in torch (CPU reference, and bf16 checkpoints): only the routed rows of each
        active local expert are computed; expert outputs rounded to bf16, weighted sum in fp32 (reference order).
        Host-synchronising (not CUDA-graph capturable)."""
        ex = self.ex
        out = torch.zeros(xe.shape[0], self._dout(), dtype=torch.float32, device=xe.device)
        loc = idx - ex.e0
        cap = xe.is_cuda and torch.cuda.is_current_stream_capturing()
        if xe.is_cuda and ex.fmt == "bf16" and (cap or loc.numel() <= ex.El):
            return self._experts_batched(xe, loc, w)
        if cap:  # graph-capturable: every local expert over all rows, unrouted rows weighted 0 (no host sync)
            for e in range(ex.El):
                we = (w.float() * (loc == e)).sum(1)
                w13, w2 = self._expert_w(e)
                wd = torch.float32 if torch.float32 in (xe.dtype, w13.dtype) else w13.dtype
                h = F.linear(xe.to(wd), w13.to(wd)).to(xe.dtype)
                y = F.linear(_act_glu(h, ex.inter, self.act).to(wd), w2.to(wd)).to(xe.dtype).float()
                out += y * we[:, None]
            return out
        for e in torch.unique(loc).tolist():
            if e < 0 or e >= ex.El:
                continue
            rows, kk = torch.nonzero(loc == e, as_tuple=True)
            w13, w2 = self._expert_w(e)
            xr = xe[rows]
            wd = torch.float32 if torch.float32 in (xe.dtype, w13.dtype) else w13.dtype
            h = F.linear(xr.to(wd), w13.to(wd)).to(xe.dtype)
            a = _act_glu(h, ex.inter, self.act)
            y = F.linear(a.to(wd), w2.to(wd)).to(xe.dtype).float()
            out.index_add_(0, rows, y * w[rows, kk, None].float())
        return out

    def _experts_batched(self, xe, loc, w):
        """graph-capturable stacked-expert dispatch (no host sync, a handful of kernels per layer): R*k routed
        (row, slot) pairs <= local experts -> gather each pair's expert and batch-GEMM (reads only the routed
        experts); otherwise one batched GEMM over every local expert (reads each expert once).  Same rounding
        points as _experts_loop: expert output rounded to the activation dtype, weighted sum in fp32."""
        ex = self.ex
        R, k = loc.shape
        ok = (loc >= 0) & (loc < ex.El)
        wf = w.float() * ok
        lc = loc.clamp(0, ex.El - 1)
        wd = torch.float32 if torch.float32 in (xe.dtype, ex.w13.dtype) else ex.w13.dtype
        if R * k <= ex.El:
            li = lc.reshape(-1)
            xr = xe.to(wd).repeat_interleave(k, 0)[:, :, None]  # (Rk, K, 1)
            h = torch.bmm(ex.w13[li].to(wd), xr)[:, :, 0].to(xe.dtype)  # (Rk, 2I)
            a = _act_glu(h, ex.inter, self.act).to(wd)
            y = torch.bmm(ex.w2[li].to(wd), a[:, :, None])[:, :, 0].to(xe.dtype).float()  # (Rk, D)
            return (y.view(R, k, -1) * wf[:, :, None]).sum(1)
        El = ex.El
        we = torch.zeros(R, El, dtype=torch.float32, device=xe.device).scatter_add_(1, lc, wf)
        rc = max(1, (1 << 26) // (El * max(ex.w13.shape[1], ex.w2.shape[1])))  # static row chunk: bounded workspace
        outs = []
        for r0 in range(0, R, rc):
            xc = xe[r0:r0 + rc]
            n = xc.shape[0]
            h = torch.matmul(xc.to(wd)[None], ex.w13.to(wd).transpose(1, 2)).to(xe.dtype)  # (El, n, 2I)
            a = _act_glu(h.reshape(El * n, -1), ex.inter, self.act).view(El, n, -1).to(wd)
            y = torch.bmm(a, ex.w2.to(wd).transpose(1, 2)).to(xe.dtype).float()  # (El, n, D)
            outs.append(torch.einsum("erd,re->rd", y, we[r0:r0 + rc]))
        return torch.cat(outs, 0)

    def _dout(self):
        ex = self.ex
        if ex.fmt == "mxfp4":
            return ex.w2p.shape[1]
        return ex.w2.shape[1]

    def __call__(self, x):
        idx, w = self.route(x)
        if self.latent:
            xe = all_gather_last(LINEAR(x, self.wld), self.g)
        else:
            xe = x
        y = self._experts(xe, idx, w)  # fp32 partial
        if self.latent:
            y = all_reduce(y, self.g).to(x.dtype)
            if self.ln is not None:
                y = rms(y, self.ln, self.eps, self.g["norm_offset"])
            out = LINEAR(y, self.wlu)  # partial over the latent shard
        else:
            out = y.to(x.dtype)  # partial (TP or EP); the wiring all-reduces
        if self.shared is not None:
            sh = self.shared(x)
            if self.shared_gate is not None:
                sh = sh * torch.sigmoid(LINEAR(x, self.shared_gate))
            out = out + sh
        return out
