"""Generic kernels of the engine core (model-agnostic).

  gdn_paths     gated delta rule along arbitrary token paths (tree verify, commit, plain decode): one program per
                (user, path, value head, value block) walks its path from the committed fp32 state S0 in registers.
                No per-node state is ever materialised: a tree of N nodes forks the recurrent state N times for free
                (each fork lives only in registers), and the accepted path is committed by re-walking it with STORE.
  tree_attn_merge   ancestor-masked attention of N tree rows over the N tree keys, merged exactly (log-sum-exp) with
                the flash-attention partial over the committed cache (copied from exp_z1_fixedpoint/qengine.py).
"""
import torch
try:
    import triton
    import triton.language as tl
    try:
        from triton.language.extra import libdevice
    except ImportError:
        from triton.language.extra.cuda import libdevice
    HAVE_TRITON = True
except ImportError:  # CPU-only installs: kernels are never launched there; give @triton.jit a harmless stub
    import types as _types

    def _jit(fn=None, **kw):
        return fn if fn is not None else (lambda f: f)

    def _cdiv(a, b):
        return -(-a // b)

    def _np2(n):
        return 1 << max(int(n) - 1, 0).bit_length()
    triton = _types.SimpleNamespace(jit=_jit, cdiv=_cdiv, next_power_of_2=_np2)
    tl = _types.SimpleNamespace(constexpr=object)
    HAVE_TRITON = False


@triton.jit
def _gdn_paths_k(Q, K, V, G, BETA, S0, PATH, PLEN, OROW, O,
                 R, sq, sk, sv, so, P,
                 HK: tl.constexpr, HV: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, BV: tl.constexpr,
                 MAXL: tl.constexpr, STORE: tl.constexpr, OUT: tl.constexpr, NORM: tl.constexpr,
                 GVEC: tl.constexpr, EMIT: tl.constexpr, UNROLL: tl.constexpr):
    """Q,K: (B*R, HK*DK) rows (row stride sq/sk), V: (B*R, HV*DV) (stride sv), G,BETA: (B*R, HV) fp32.
    S0: (B, HV, DK, DV) fp32.  PATH: (B, P, MAXL) int32 row indices within user b (local, < R), PLEN (B, P).
    OROW (B, P): row whose output o = S^T q is written (O (B*R, HV*DV), stride so).  STORE: write final S to S0."""
    pid = tl.program_id(0)
    h = tl.program_id(1)
    vb = tl.program_id(2)
    b = pid // P
    p = pid % P
    kh = h // (HV // HK)
    dk = tl.arange(0, DK)
    dv = vb * BV + tl.arange(0, BV)
    sbase = S0 + ((b * HV + h) * DK) * DV
    S = tl.load(sbase + dk[:, None] * DV + dv[None, :])
    n = tl.load(PLEN + b * P + p)
    scale = 1.0 / tl.sqrt(DK * 1.0)
    if UNROLL:
        for j in tl.static_range(MAXL):  # unrolled: loads of step j+1 can be issued before step j's math
            if j < n:
                r = tl.load(PATH + (b * P + p) * MAXL + j)
                row = b * R + r
                kk = tl.load(K + row * sk + kh * DK + dk).to(tl.float32)
                if NORM:
                    kk = kk / tl.sqrt(tl.sum(kk * kk, 0) + 1e-6)
                vv = tl.load(V + row * sv + h * DV + dv).to(tl.float32)
                bb = tl.load(BETA + row * HV + h)
                if GVEC:  # per-key-channel decay (Kimi Delta Attention): G (rows, HV, DK)
                    gv = tl.load(G + (row * HV + h) * DK + dk)
                    S = S * tl.exp(gv)[:, None]
                else:
                    gg = tl.load(G + row * HV + h)
                    S = S * tl.exp(gg)
                u = (vv - tl.sum(S * kk[:, None], 0)) * bb
                S = S + kk[:, None] * u[None, :]
                if EMIT:  # output at every node of the path (one program per root->leaf branch)
                    qe = tl.load(Q + row * sq + kh * DK + dk).to(tl.float32)
                    if NORM:
                        qe = qe / tl.sqrt(tl.sum(qe * qe, 0) + 1e-6)
                    qe = qe * scale
                    tl.store(O + row * so + h * DV + dv, tl.sum(S * qe[:, None], 0).to(O.dtype.element_ty))

    else:
        for j in range(0, n):
            r = tl.load(PATH + (b * P + p) * MAXL + j)
            row = b * R + r
            kk = tl.load(K + row * sk + kh * DK + dk).to(tl.float32)
            if NORM:
                kk = kk / tl.sqrt(tl.sum(kk * kk, 0) + 1e-6)
            vv = tl.load(V + row * sv + h * DV + dv).to(tl.float32)
            bb = tl.load(BETA + row * HV + h)
            if GVEC:  # per-key-channel decay (Kimi Delta Attention): G (rows, HV, DK)
                gv = tl.load(G + (row * HV + h) * DK + dk)
                S = S * tl.exp(gv)[:, None]
            else:
                gg = tl.load(G + row * HV + h)
                S = S * tl.exp(gg)
            u = (vv - tl.sum(S * kk[:, None], 0)) * bb
            S = S + kk[:, None] * u[None, :]
            if EMIT:  # output at every node of the path (one program per root->leaf branch)
                qe = tl.load(Q + row * sq + kh * DK + dk).to(tl.float32)
                if NORM:
                    qe = qe / tl.sqrt(tl.sum(qe * qe, 0) + 1e-6)
                qe = qe * scale
                tl.store(O + row * so + h * DV + dv, tl.sum(S * qe[:, None], 0).to(O.dtype.element_ty))
    if OUT:
        orow = tl.load(OROW + b * P + p)
        row = b * R + orow
        qq = tl.load(Q + row * sq + kh * DK + dk).to(tl.float32)
        if NORM:
            qq = qq / tl.sqrt(tl.sum(qq * qq, 0) + 1e-6)
        qq = qq * scale
        o = tl.sum(S * qq[:, None], 0)
        tl.store(O + row * so + h * DV + dv, o.to(O.dtype.element_ty))
    if STORE:
        tl.store(sbase + dk[:, None] * DV + dv[None, :], S)


def _gdn_paths_torch(q, k, v, g, beta, S0, path, plen, orow, o, R, hk, hv, dk, dv, store, out, norm, emit):
    """CPU / reference path of gdn_paths (same math, fp32, one path at a time)."""
    B, P, MAXL = path.shape
    rep = hv // hk
    scale = dk ** -0.5

    def nrm(x):
        return x / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6) if norm else x
    for b in range(B):
        for p in range(P):
            S = S0[b].clone().float()  # (hv, dk, dv)
            n = int(plen[b, p])
            for j in range(n):
                row = b * R + int(path[b, p, j])
                kk = nrm(k[row].float().view(hk, dk)).repeat_interleave(rep, 0)  # (hv, dk)
                vv = v[row].float().view(hv, dv)
                gg = g[row].float()
                S = S * (gg.exp()[:, :, None] if gg.dim() == 2 else gg.exp()[:, None, None])
                u = (vv - (S * kk[:, :, None]).sum(1)) * beta[row].float()[:, None]
                S = S + kk[:, :, None] * u[:, None, :]
                if emit:
                    qq = nrm(q[row].float().view(hk, dk)).repeat_interleave(rep, 0) * scale
                    o[row] = (S * qq[:, :, None]).sum(1).reshape(-1).to(o.dtype)
            if out:
                row = b * R + int(orow[b, p])
                qq = nrm(q[row].float().view(hk, dk)).repeat_interleave(rep, 0) * scale
                o[row] = (S * qq[:, :, None]).sum(1).reshape(-1).to(o.dtype)
            if store:
                S0[b].copy_(S)


def gdn_paths(q, k, v, g, beta, S0, path, plen, orow, o, R, hk, hv, dk, dv, store, out, norm=True, BV=32,
              emit=False):
    """g: (rows, hv) scalar log-decay per head (Gated DeltaNet) or (rows, hv, dk) per-key-channel (KDA)."""
    if not q.is_cuda:
        return _gdn_paths_torch(q, k, v, g, beta, S0, path, plen, orow, o, R, hk, hv, dk, dv, store, out, norm, emit)
    B, P, MAXL = path.shape
    _gdn_paths_k[(B * P, hv, dv // BV)](q, k, v, g, beta, S0, path, plen, orow, o if o is not None else q,
                                          R, q.stride(0), k.stride(0), v.stride(0), o.stride(0) if o is not None else 0,
                                          P, HK=hk, HV=hv, DK=dk, DV=dv, BV=BV, MAXL=MAXL, STORE=store, OUT=out,
                                          NORM=norm, GVEC=(g.dim() == 3), EMIT=emit, UNROLL=MAXL <= 64,
                                          num_warps=4)


@triton.jit
def _tree_attn_k(Q, K, V, PAR, OC, LC, O, N, sm_scale, sq, sk, sv, lb, lh,
                 NH: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr, BN: tl.constexpr, MAXD: tl.constexpr,
                 BQ: tl.constexpr):
    """One program per (user b, query head h, query block): ancestors-only attention of the N tree rows over the N
    tree keys, exact lse merge with the committed-cache partial (OC, LC).  FA2 lse=+inf (empty set) -> weight 0."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    kvh = h // (NH // NKV)
    qi = tl.program_id(2) * BQ + tl.arange(0, BQ)
    ki = tl.arange(0, BN)
    dd = tl.arange(0, HD)
    qm = qi < N
    km = ki < N
    rows = b * N + qi
    krow = b * N + ki
    q = tl.load(Q + rows[:, None] * sq + h * HD + dd[None, :], mask=qm[:, None], other=0.0)
    k = tl.load(K + krow[:, None] * sk + kvh * HD + dd[None, :], mask=km[:, None], other=0.0)
    v = tl.load(V + krow[:, None] * sv + kvh * HD + dd[None, :], mask=km[:, None], other=0.0)
    s = tl.dot(q, tl.trans(k)) * sm_scale
    cur = qi
    anc = cur[:, None] == ki[None, :]
    for _ in tl.static_range(MAXD):
        p = tl.load(PAR + b * N + cur, mask=qm, other=-1)
        cur = tl.where(p >= 0, p, cur)
        anc = anc | (cur[:, None] == ki[None, :])
    ok = (anc & km[None, :]) | (qi[:, None] == ki[None, :])
    s = tl.where(ok, s, float("-inf"))
    m = tl.max(s, 1)
    pe = tl.exp(s - m[:, None])
    l = tl.sum(pe, 1)
    ot = tl.dot(pe.to(tl.bfloat16), v) / l[:, None]
    lt = m + tl.log(l)
    lc = tl.load(LC + b * lb + h * lh + qi, mask=qm, other=0.0)
    lc = tl.where(lc == float("inf"), float("-inf"), lc)
    oc = tl.load(OC + rows[:, None] * (NH * HD) + h * HD + dd[None, :], mask=qm[:, None], other=0.0).to(tl.float32)
    mx = tl.maximum(lc, lt)
    wc = tl.exp(lc - mx)
    wt = tl.exp(lt - mx)
    o = (oc * wc[:, None] + ot * wt[:, None]) / (wc + wt)[:, None]
    tl.store(O + rows[:, None] * (NH * HD) + h * HD + dd[None, :], o.to(tl.bfloat16), mask=qm[:, None])


def tree_attn_merge(q, k, v, par, oc, lc, B, N, maxd, nh, nkv, hd, sm_scale):
    """q (B*N, nh*hd) [row stride any], k/v (B*N, nkv*hd) [row stride any], oc (B*N, nh*hd) contiguous,
    lc (B, nh, N) contiguous fp32 lse of the cache partial.  Returns o (B*N, nh*hd) bf16."""
    o = torch.empty(B * N, nh * hd, device=q.device, dtype=torch.bfloat16)
    BN = max(16, triton.next_power_of_2(N))
    BQ = 16
    _tree_attn_k[(B, nh, triton.cdiv(N, BQ))](q, k, v, par, oc, lc, o, N, sm_scale, q.stride(0), k.stride(0),
                                               v.stride(0), lc.stride(0), lc.stride(1), NH=nh, NKV=nkv, HD=hd, BN=BN,
                                               MAXD=maxd, BQ=BQ, num_warps=4 if hd <= 128 else 8)
    return o


@triton.jit
def _rms_k(X, Y, W, OUT, R, D, eps, off, sx, sy, HAS_Y: tl.constexpr, OFFSET: tl.constexpr, BD: tl.constexpr,
           ROUND: tl.constexpr):
    """row r: s = x (+ y) [bf16 add, stored to X if HAS_Y]; out = rms_norm(s) * w with the HF rounding of the
    variant: OFFSET (Qwen3.5/Gemma): (s_n * (off + w)).bf16 ; else (Llama): w * s_n.bf16."""
    r = tl.program_id(0)
    c = tl.arange(0, BD)
    m = c < D
    x = tl.load(X + r * sx + c, mask=m, other=0.0)
    if HAS_Y:
        y = tl.load(Y + r * sy + c, mask=m, other=0.0)
        x = (x.to(tl.float32) + y.to(tl.float32)).to(X.dtype.element_ty)
        tl.store(X + r * sx + c, x, mask=m)
    xf = x.to(tl.float32)
    var = tl.sum(xf * xf, 0) / D
    xn = xf * tl.rsqrt(var + eps)
    w = tl.load(W + c, mask=m, other=0.0).to(tl.float32)
    if OFFSET:
        o = xn * (off + w)
    else:
        if ROUND:
            o = w * xn.to(tl.bfloat16).to(tl.float32)
        else:
            o = w * xn
    tl.store(OUT + r * D + c, o.to(OUT.dtype.element_ty), mask=m)


def rms_fused(x, w, eps, offset, y=None):
    """x (R, D) bf16 [updated in place to x + y when y is given], returns rms(x) (R, D) bf16."""
    R, D = x.shape
    out = torch.empty_like(x)
    _rms_k[(R,)](x, y if y is not None else x, w, out, R, D, eps, float(offset), x.stride(0),
                 y.stride(0) if y is not None else 0, HAS_Y=y is not None, OFFSET=bool(offset),
                 BD=triton.next_power_of_2(D), ROUND=x.dtype == torch.bfloat16, num_warps=8 if D >= 4096 else 4)
    return out


@triton.jit
def _conv_tree_k(Y, sy, CS, CIDX, W, OUT, N, C, K: tl.constexpr, BC: tl.constexpr, ROUND: tl.constexpr):
    """Depthwise causal conv (width K) + SiLU along each tree row's root path.  Y (B*N, >=C) pre-conv rows (row
    stride sy), CS (B, K-1, C) committed conv state, CIDX (N, K) window indices into [CS | tree rows], W (C, K)."""
    r = tl.program_id(0)
    cb = tl.program_id(1)
    b = r // N
    i = r % N
    c = cb * BC + tl.arange(0, BC)
    m = c < C
    acc = tl.zeros([BC], tl.float32)
    for j in tl.static_range(K):
        idx = tl.load(CIDX + i * K + j)
        if idx < K - 1:
            x = tl.load(CS + (b * (K - 1) + idx) * C + c, mask=m, other=0.0)
        else:
            x = tl.load(Y + (b * N + idx - (K - 1)) * sy + c, mask=m, other=0.0)
        w = tl.load(W + c * K + j, mask=m, other=0.0)
        acc += x.to(tl.float32) * w.to(tl.float32)
    if ROUND:
        acc = acc.to(tl.bfloat16).to(tl.float32)  # bf16 conv output (as F.conv1d in bf16), then SiLU
    o = acc / (1.0 + tl.exp(-acc))
    tl.store(OUT + r * C + c, o.to(OUT.dtype.element_ty), mask=m)


def conv_tree(y, cs, cidx, w, B, N, C, K):
    out = torch.empty(B * N, C, dtype=y.dtype, device=y.device)
    BC = 1024
    _conv_tree_k[(B * N, triton.cdiv(C, BC))](y, y.stride(0), cs, cidx, w, out, N, C, K=K, BC=BC,
                                              ROUND=y.dtype == torch.bfloat16, num_warps=4)
    return out


@triton.jit
def _gdn_gate_k(Y, sy, ob, oa, A, DTB, G, BETA, HV: tl.constexpr, BH: tl.constexpr):
    """beta = sigmoid(b), g = A * softplus(a + dt_bias) (fp32), per row."""
    r = tl.program_id(0)
    h = tl.arange(0, BH)
    m = h < HV
    bb = tl.load(Y + r * sy + ob + h, mask=m, other=0.0).to(tl.float32)
    aa = tl.load(Y + r * sy + oa + h, mask=m, other=0.0).to(tl.float32)
    a_ = tl.load(A + h, mask=m, other=0.0)
    d_ = tl.load(DTB + h, mask=m, other=0.0)
    x = aa + d_
    sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    tl.store(G + r * HV + h, a_ * sp, mask=m)
    tl.store(BETA + r * HV + h, 1.0 / (1.0 + tl.exp(-bb)), mask=m)


def gdn_gate(y, ob, oa, A, dtb, HV):
    R = y.shape[0]
    g = torch.empty(R, HV, dtype=torch.float32, device=y.device)
    beta = torch.empty_like(g)
    _gdn_gate_k[(R,)](y, y.stride(0), ob, oa, A, dtb, g, beta, HV=HV, BH=triton.next_power_of_2(HV), num_warps=1)
    return g, beta


@triton.jit
def _gated_rms_k(O, Z, sz, W, OUT, HV, eps, DV: tl.constexpr, ROUND: tl.constexpr):
    """per (row, head): out = (w * rmsnorm(o).bf16) * silu(z) -> bf16 (Qwen3.5 RMSNormGated rounding)."""
    r = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, DV)
    o = tl.load(O + (r * HV + h) * DV + d).to(tl.float32)
    var = tl.sum(o * o, 0) / DV
    on = o * tl.rsqrt(var + eps)
    if ROUND:
        on = on.to(tl.bfloat16).to(tl.float32)
    w = tl.load(W + d).to(tl.float32)
    x = w * on
    if ROUND:
        x = x.to(tl.bfloat16).to(tl.float32)
    z = tl.load(Z + r * sz + h * DV + d).to(tl.float32)
    y = x * (z / (1.0 + tl.exp(-z)))
    tl.store(OUT + (r * HV + h) * DV + d, y.to(OUT.dtype.element_ty))


def gated_rms(o, z, w, HV, DV, eps):
    R = o.shape[0]
    if not o.is_cuda:  # reference path (HF Qwen3.5 RMSNormGated roundings when o is bf16)
        of = o.view(R, HV, DV).float()
        on = of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + eps)
        rnd = o.dtype == torch.bfloat16
        if rnd:
            on = on.to(o.dtype).float()
        x = w.float() * on
        if rnd:
            x = x.to(o.dtype).float()
        zz = z.reshape(R, HV, DV).float()
        return (x * (zz * torch.sigmoid(zz))).reshape(R, -1).to(o.dtype)
    out = torch.empty(R, HV * DV, dtype=o.dtype, device=o.device)
    _gated_rms_k[(R, HV)](o, z, z.stride(0), w, out, HV, eps, DV=DV, ROUND=o.dtype == torch.bfloat16, num_warps=1)
    return out


@triton.jit
def _qk_norm_rope_k(Y, sy, QW, KW, COS, SIN, POS, QO, KO, eps, off, NH: tl.constexpr, NKV: tl.constexpr,
                    HD: tl.constexpr, QSTRIDE: tl.constexpr, KOFF, ROT: tl.constexpr, NORM: tl.constexpr,
                    OFFSET: tl.constexpr, ROUND: tl.constexpr):
    """per (row, head): optional per-head RMSNorm (HF rounding of the variant) then RoPE (rotate_half on the first
    ROT dims, bf16 products as in HF).  q heads at Y[r, h*QSTRIDE ...], k heads at Y[r, KOFF + h*HD ...]."""
    r = tl.program_id(0)
    hh = tl.program_id(1)
    d = tl.arange(0, HD)
    isq = hh < NH
    if isq:
        base = Y + r * sy + hh * QSTRIDE
        Wt = QW
        out = QO + (r * NH + hh) * HD
    else:
        base = Y + r * sy + KOFF + (hh - NH) * HD
        Wt = KW
        out = KO + (r * NKV + hh - NH) * HD
    half: tl.constexpr = ROT // 2
    perm = tl.where(d < half, d + half, tl.where(d < ROT, d - half, d))
    x = tl.load(base + d).to(tl.float32)
    xp = tl.load(base + perm).to(tl.float32)
    if NORM:
        rs = tl.rsqrt(tl.sum(x * x, 0) / HD + eps)
        w = tl.load(Wt + d).to(tl.float32)
        wp = tl.load(Wt + perm).to(tl.float32)
        if ROUND:
            if OFFSET:
                x = (x * rs * (off + w)).to(tl.bfloat16).to(tl.float32)
                xp = (xp * rs * (off + wp)).to(tl.bfloat16).to(tl.float32)
            else:
                x = (w * (x * rs).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
                xp = (wp * (xp * rs).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        else:
            if OFFSET:
                x = x * rs * (off + w)
                xp = xp * rs * (off + wp)
            else:
                x = w * (x * rs)
                xp = wp * (xp * rs)
    p = tl.load(POS + r)
    dm = d < ROT
    c = tl.load(COS + p * ROT + d, mask=dm, other=1.0).to(tl.float32)
    s = tl.load(SIN + p * ROT + d, mask=dm, other=0.0).to(tl.float32)
    rh = tl.where(d < half, -xp, xp)
    if ROUND:
        a = (x * c).to(tl.bfloat16).to(tl.float32)
        bq = (rh * s).to(tl.bfloat16).to(tl.float32)
    else:
        a = x * c
        bq = rh * s
    y = tl.where(dm, a + bq, x)
    tl.store(out + d, y.to(QO.dtype.element_ty))


def qk_norm_rope(y, qw, kw, cos, sin, pos, nh, nkv, hd, qstride, koff, rot, eps, off):
    R = y.shape[0]
    q = torch.empty(R, nh, hd, dtype=y.dtype, device=y.device)
    k = torch.empty(R, nkv, hd, dtype=y.dtype, device=y.device)
    norm = qw is not None
    _qk_norm_rope_k[(R, nh + nkv)](y, y.stride(0), qw if norm else y, kw if norm else y, cos, sin, pos, q, k, eps,
                                   float(off), NH=nh, NKV=nkv, HD=hd, QSTRIDE=qstride, KOFF=koff, ROT=rot,
                                   NORM=norm, OFFSET=bool(off), ROUND=y.dtype == torch.bfloat16, num_warps=2)
    return q, k


@triton.jit
def _mm_f32o_k(A, W, P, M, N, K, KS, sa, sw, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """partial[s] = A[:, ks:ks+KS] @ W[n-tile, ks:ks+KS]^T, bf16 tensor-core products, fp32 accumulate/store."""
    pn = tl.program_id(0)
    ps = tl.program_id(1)
    rm = tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    acc = tl.zeros([BM, BN], tl.float32)
    k0 = ps * KS
    for kk in range(k0, k0 + KS, BK):
        rk = kk + tl.arange(0, BK)
        a = tl.load(A + rm[:, None] * sa + rk[None, :], mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
        w = tl.load(W + rn[:, None] * sw + rk[None, :], mask=(rn[:, None] < N) & (rk[None, :] < K), other=0.0)
        acc += tl.dot(a, tl.trans(w))
    tl.store(P + (ps * M + rm[:, None]) * N + rn[None, :], acc, mask=(rm[:, None] < M) & (rn[None, :] < N))


def mm_f32out(a, w):
    """a (M, K) bf16, w (N, K) bf16 -> (M, N) fp32 = exact-product fp32-accumulated GEMM (deterministic split-K)."""
    M, K = a.shape
    N = w.shape[0]
    BM = max(16, triton.next_power_of_2(M))
    assert BM <= 128
    BN, BK = 64, 128
    nt = triton.cdiv(N, BN)
    S = max(1, min(16, (264 + nt - 1) // nt))
    KS = triton.cdiv(triton.cdiv(K, S), BK) * BK
    S = triton.cdiv(K, KS)
    P = torch.empty(S, M, N, dtype=torch.float32, device=a.device)
    _mm_f32o_k[(nt, S)](a, w, P, M, N, K, KS, a.stride(0), w.stride(0), BM=BM, BN=BN, BK=BK, num_warps=4,
                        num_stages=3)
    return P.sum(0) if S > 1 else P[0]


@triton.jit
def _split_k(X, O, R, K, sx, BK: tl.constexpr):
    """O[r] = bf16(x), O[R + r] = bf16(x - bf16(x)) for one row block (x fp32)."""
    r = tl.program_id(0)
    c = tl.program_id(1) * BK + tl.arange(0, BK)
    m = c < K
    x = tl.load(X + r * sx + c, mask=m, other=0.0)
    hi = x.to(tl.bfloat16)
    lo = (x - hi.to(tl.float32)).to(tl.bfloat16)
    tl.store(O + r * K + c, hi, mask=m)
    tl.store(O + (R + r) * K + c, lo, mask=m)


def split_hilo(x):
    R, K = x.shape
    o = torch.empty(2 * R, K, dtype=torch.bfloat16, device=x.device)
    BK = 2048
    _split_k[(R, triton.cdiv(K, BK))](x, o, R, K, x.stride(0), BK=BK, num_warps=4)
    return o


@triton.jit
def _attn32_part_k(Q, KC, VC, LENS, M, L, A, N, sm_scale, skb, skh, sks,
                   NH: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                   CH: tl.constexpr, S: tl.constexpr, BQ: tl.constexpr, NQB: tl.constexpr):
    """fp32 flash-decoding partial over the committed cache: program (user b, query head h, key chunk s x query
    block of BQ tree rows) handles
    keys [s*CH, min((s+1)*CH, lens[b])) for the N tree rows; writes running max M, sum L, unnormalised acc A.
    Dots in tf32x3 (fp32-accurate on tensor cores).  (A GQA-packed variant -- one program per KV head and query
    block -- was measured slower here: fewer programs, longer serial loops.)"""
    b = tl.program_id(0)
    h = tl.program_id(1)
    sq = tl.program_id(2)
    s = sq // NQB
    qb = sq % NQB
    kvh = h // (NH // NKV)
    qi = qb * BQ + tl.arange(0, BQ)
    dd = tl.arange(0, HD)
    qm = qi < N
    q = tl.load(Q + (b * N + qi)[:, None] * (NH * HD) + h * HD + dd[None, :], mask=qm[:, None], other=0.0)
    Lb = tl.load(LENS + b)
    c0 = s * CH
    c1 = tl.minimum(c0 + CH, Lb)
    m_i = tl.full([BQ], float("-inf"), tl.float32)
    l_i = tl.zeros([BQ], tl.float32)
    acc = tl.zeros([BQ, HD], tl.float32)
    base = KC + b * skb + kvh * skh
    vbase = VC + b * skb + kvh * skh
    for start in range(c0, c1, BK):
        kk = start + tl.arange(0, BK)
        km = kk < c1
        k = tl.load(base + kk[:, None] * sks + dd[None, :], mask=km[:, None], other=0.0)
        v = tl.load(vbase + kk[:, None] * sks + dd[None, :], mask=km[:, None], other=0.0)
        sc = tl.dot(q, tl.trans(k), input_precision="tf32x3") * sm_scale
        sc = tl.where(km[None, :], sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        alpha = tl.where(m_new == float("-inf"), 1.0, tl.exp(m_i - m_new))
        p = tl.where(m_new[:, None] == float("-inf"), 0.0, tl.exp(sc - m_new[:, None]))
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="tf32x3")
        m_i = m_new
    o = ((b * NH + h) * S + s) * BN + qi
    tl.store(M + o, m_i, mask=qm)
    tl.store(L + o, l_i, mask=qm)
    tl.store(A + o[:, None] * HD + dd[None, :], acc, mask=qm[:, None])


def attn32_cache_partials(q, kc, vc, lens, B, N, nh, nkv, hd, sm_scale, CH=1024, BK=32):
    """q (B*N, nh*hd) fp32; kc/vc (B, nkv, smax, hd) fp32 head-major.  Returns (M, L, A) with shapes
    (B, nh, S, BN), (B, nh, S, BN), (B, nh, S, BN, hd); rows >= N are padding."""
    smax = kc.shape[2]
    S = triton.cdiv(smax, CH)
    BQ = 16 if N <= 16 else 32  # query rows per program (32 x 256 fp32 q + acc tiles fit; 64 do not)
    NQB = triton.cdiv(N, BQ)
    BN = NQB * BQ
    M = torch.empty(B, nh, S, BN, device=q.device, dtype=torch.float32)
    Lb = torch.empty_like(M)
    A = torch.empty(B, nh, S, BN, hd, device=q.device, dtype=torch.float32)
    _attn32_part_k[(B, nh, S * NQB)](q, kc, vc, lens, M, Lb, A, N, sm_scale, kc.stride(0), kc.stride(1),
                                     kc.stride(2), NH=nh, NKV=nkv, HD=hd, BN=BN, BK=BK, CH=CH, S=S, BQ=BQ, NQB=NQB,
                                     num_warps=8, num_stages=2)
    return M, Lb, A


@triton.jit
def _attnhl_part_k(Q, KH, KL, VH, VL, LENS, M, L, A, N, sm_scale, skb, skh, sks,
                   NH: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                   CH: tl.constexpr, S: tl.constexpr, BQ: tl.constexpr, NQB: tl.constexpr):
    """fp32-faithful flash-decoding over a cache stored as exact bf16 pairs (k = k_hi + k_lo, |k - k_hi - k_lo| <=
    2^-16 |k|): scores q.k = q_h.k_h + q_h.k_l + q_l.k_h and p.v likewise, bf16 tensor-core products with fp32
    accumulation.  GQA-packed: one program per (user, KV head, key chunk x block of BQ (query head, row) pairs),
    so each K/V byte of a chunk is read once per block instead of once per query head."""
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    sq = tl.program_id(2)
    s = sq // NQB
    qb = sq % NQB
    REP: tl.constexpr = NH // NKV
    r = qb * BQ + tl.arange(0, BQ)
    rm = r < REP * N
    j = r // N
    n = r % N
    h = kvh * REP + j
    dd = tl.arange(0, HD)
    q = tl.load(Q + (b * N + n)[:, None] * (NH * HD) + h[:, None] * HD + dd[None, :], mask=rm[:, None], other=0.0)
    qh = q.to(tl.bfloat16)
    ql = (q - qh.to(tl.float32)).to(tl.bfloat16)
    Lb = tl.load(LENS + b)
    c0 = s * CH
    c1 = tl.minimum(c0 + CH, Lb)
    m_i = tl.full([BQ], float("-inf"), tl.float32)
    l_i = tl.zeros([BQ], tl.float32)
    acc = tl.zeros([BQ, HD], tl.float32)
    off = b * skb + kvh * skh
    for start in range(c0, c1, BK):
        kk = start + tl.arange(0, BK)
        km = kk < c1
        p_ = off + kk[:, None] * sks + dd[None, :]
        kh = tl.load(KH + p_, mask=km[:, None], other=0.0)
        kl = tl.load(KL + p_, mask=km[:, None], other=0.0)
        sc = tl.dot(qh, tl.trans(kh)) + tl.dot(qh, tl.trans(kl)) + tl.dot(ql, tl.trans(kh))
        sc = sc * sm_scale
        sc = tl.where(km[None, :], sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        alpha = tl.where(m_new == float("-inf"), 1.0, tl.exp(m_i - m_new))
        p = tl.where(m_new[:, None] == float("-inf"), 0.0, tl.exp(sc - m_new[:, None]))
        l_i = l_i * alpha + tl.sum(p, 1)
        ph = p.to(tl.bfloat16)
        pl = (p - ph.to(tl.float32)).to(tl.bfloat16)
        vh = tl.load(VH + p_, mask=km[:, None], other=0.0)
        vl = tl.load(VL + p_, mask=km[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(ph, vh) + tl.dot(ph, vl) + tl.dot(pl, vh)
        m_i = m_new
    o = ((b * NH + h) * S + s) * BN + n
    tl.store(M + o, m_i, mask=rm)
    tl.store(L + o, l_i, mask=rm)
    tl.store(A + o[:, None] * HD + dd[None, :], acc, mask=rm[:, None])


def attnhl_cache_partials(q, kh, kl, vh, vl, lens, B, N, nh, nkv, hd, sm_scale, CH=1024, BK=32, BQ=32):
    """Same outputs as attn32_cache_partials, from a hi/lo bf16 cache (B, nkv, smax, hd) x 4."""
    smax = kh.shape[2]
    S = triton.cdiv(smax, CH)
    BN = max(16, triton.next_power_of_2(N))
    NQB = triton.cdiv((nh // nkv) * N, BQ)
    M = torch.empty(B, nh, S, BN, device=q.device, dtype=torch.float32)
    Lb = torch.empty_like(M)
    A = torch.empty(B, nh, S, BN, hd, device=q.device, dtype=torch.float32)
    _attnhl_part_k[(B, nkv, S * NQB)](q, kh, kl, vh, vl, lens, M, Lb, A, N, sm_scale, kh.stride(0), kh.stride(1),
                                      kh.stride(2), NH=nh, NKV=nkv, HD=hd, BN=BN, BK=BK, CH=CH, S=S, BQ=BQ, NQB=NQB,
                                      num_warps=8, num_stages=2)
    return M, Lb, A


MOE_TILE = [32, 128, 4, 3]  # grouped expert GEMM (BN, BK, num_warps, num_stages): gate/up (GLU) GEMM
MOE_TILE_DN = None  # second (down) GEMM; None = MOE_TILE


MOE_ALIGN_FUSED = True  # one-kernel dispatch on CUDA (the torch path is ~20 small launches per MoE layer)


@triton.jit
def _moe_align_k(TI, PAIR_ROW, BLK_EXP, PAIR_OF, SCR, P, NSLOT, NBLK, K: tl.constexpr, BM: tl.constexpr,
                 PB: tl.constexpr, QB: tl.constexpr, SB: tl.constexpr):
    """single-CTA moe_align: slot of pair p = BM * (blocks of all lower experts) + (# earlier pairs of its expert);
    identical to the stable expert sort of the torch path.  SCR = [lead blocks (PB) | slot expert (NSLOT)]."""
    p = tl.arange(0, PB)
    pm = p < P
    ep = tl.load(TI + p, mask=pm, other=-1).to(tl.int64)
    cnt = tl.zeros([PB], tl.int32)
    rank = tl.zeros([PB], tl.int32)
    for q0 in range(0, P, QB):
        q = q0 + tl.arange(0, QB)
        eq = tl.load(TI + q, mask=q < P, other=-2).to(tl.int64)
        same = ep[:, None] == eq[None, :]
        cnt += tl.sum(same.to(tl.int32), 1)
        rank += tl.sum((same & (q[None, :] < p[:, None])).to(tl.int32), 1)
    lead = tl.where(rank == 0, (cnt + BM - 1) // BM, 0)
    tl.store(SCR + p, lead.to(tl.int64), mask=pm)
    for s0 in range(0, NSLOT, SB):
        s = s0 + tl.arange(0, SB)
        tl.store(PAIR_ROW + s, tl.full([SB], -1, tl.int32), mask=s < NSLOT)
        tl.store(SCR + PB + s, tl.full([SB], -1, tl.int64), mask=s < NSLOT)
    tl.debug_barrier()
    start = tl.zeros([PB], tl.int64)
    for q0 in range(0, P, QB):
        q = q0 + tl.arange(0, QB)
        eq = tl.load(TI + q, mask=q < P, other=1 << 30).to(tl.int64)
        lq = tl.load(SCR + q, mask=q < P, other=0)
        start += tl.sum(tl.where(eq[None, :] < ep[:, None], lq[None, :], 0), 1)
    slot = start * BM + rank
    tl.store(PAIR_ROW + slot, (p // K).to(tl.int32), mask=pm)
    tl.store(SCR + PB + slot, ep, mask=pm)
    tl.store(PAIR_OF + p, slot, mask=pm)
    tl.debug_barrier()
    for b0 in range(0, NBLK, SB):
        b = b0 + tl.arange(0, SB)
        bm = b < NBLK
        tl.store(BLK_EXP + b, tl.load(SCR + PB + b * BM, mask=bm, other=-1).to(tl.int32), mask=bm)


def moe_align(ti, E, BM):
    R, k = ti.shape
    P = R * k
    if MOE_ALIGN_FUSED and ti.is_cuda and HAVE_TRITON and P <= 2048:
        nblk = min(E, P) + (P + BM - 1) // BM
        NS = nblk * BM
        PB = max(16, triton.next_power_of_2(P))
        dev = ti.device
        pair_row = torch.empty(NS, dtype=torch.int32, device=dev)
        blk_exp = torch.empty(nblk, dtype=torch.int32, device=dev)
        pair_of = torch.empty(P, dtype=torch.long, device=dev)
        scr = torch.empty(PB + NS, dtype=torch.long, device=dev)
        _moe_align_k[(1,)](ti.contiguous(), pair_row, blk_exp, pair_of, scr, P, NS, nblk, K=k, BM=BM, PB=PB,
                           QB=16 if PB >= 1024 else 32, SB=256, num_warps=8 if PB >= 512 else 4)
        return pair_row, blk_exp, pair_of
    return moe_align_torch(ti, E, BM)


if HAVE_TRITON:
    @triton.jit
    def _router_k(LG, RB, TI, WT, E, K: tl.constexpr, BE: tl.constexpr, BK: tl.constexpr, SIG: tl.constexpr,
                  HAS_B: tl.constexpr, NORM: tl.constexpr, SCALE: tl.constexpr = 1.0):
        r = tl.program_id(0).to(tl.int64)
        e = tl.arange(0, BE)
        em = e < E
        x = tl.load(LG + r * E + e, mask=em, other=-float("inf"))
        if SIG:
            p = tl.math.div_rn(1.0, 1.0 + libdevice.exp(-x))
        else:
            ex = libdevice.exp(x - tl.max(x, 0))
            p = tl.math.div_rn(ex, tl.sum(tl.where(em, ex, 0.0), 0))
        p = tl.where(em, p, 0.0)
        sc = p + tl.load(RB + e, mask=em, other=0.0) if HAS_B else p
        sc = tl.where(em, sc, -float("inf"))
        kk = tl.arange(0, BK)
        ti = tl.zeros([BK], tl.int64)
        w = tl.zeros([BK], tl.float32)
        for j in tl.static_range(K):  # descending, ties -> lowest expert id (row-independent)
            mx = tl.max(sc, 0)
            i = tl.min(tl.where(sc == mx, e, BE), 0)
            ti = tl.where(kk == j, i.to(tl.int64), ti)
            w = tl.where(kk == j, tl.sum(tl.where(e == i, p, 0.0), 0), w)
            sc = tl.where(e == i, -float("inf"), sc)
        if NORM:
            w = tl.math.div_rn(w, tl.sum(w, 0))
        w = w * SCALE
        tl.store(TI + r * K + kk, ti, mask=kk < K)
        tl.store(WT + r * K + kk, w, mask=kk < K)


def moe_router(lg, k, sig=False, rb=None, norm=True, scale=1.0):
    """fp32 router logits (R, E) -> (top-k expert ids (R, k) long, weights (R, k) fp32) in one kernel: softmax or
    sigmoid, + choice-only correction bias, top-k, optional renorm (MoEFused.__call__ routing)."""
    R, E = lg.shape
    ti = torch.empty(R, k, dtype=torch.long, device=lg.device)
    w = torch.empty(R, k, dtype=torch.float32, device=lg.device)
    _router_k[(R,)](lg.contiguous(), rb if rb is not None else lg, ti, w, E, K=k, BE=triton.next_power_of_2(E),
                    BK=max(2, triton.next_power_of_2(k)), SIG=sig, HAS_B=rb is not None, NORM=norm,
                    SCALE=scale, num_warps=4 if E > 256 else 2)
    return ti, w


def moe_align_torch(ti, E, BM):
    """capacity-free exact expert dispatch, graph-safe (static shapes, no host sync).  ti (R, k) expert ids ->
    pair_row (P_pad,) int32 activation row of each expert-sorted padded slot (-1 = padding), blk_exp (P_pad/BM,)
    int32 expert of each BM-block (-1 = empty), pair_of (R*k,) long slot of each (row, k) pair."""
    R, k = ti.shape
    P = R * k
    dev = ti.device
    key = ti.reshape(-1).long()
    ar = torch.arange(P, device=dev)
    order = torch.argsort(key * P + ar)
    sk = key[order]
    cnt = torch.zeros(E, dtype=torch.long, device=dev).scatter_add_(0, key, torch.ones_like(key))
    first = torch.cumsum(cnt, 0) - cnt
    pad = (cnt + BM - 1) // BM * BM
    endp = torch.cumsum(pad, 0)
    start = endp - pad
    nblk = min(E, P) + (P + BM - 1) // BM
    P_pad = nblk * BM
    pos = start[sk] + (ar - first[sk])
    pair_row = torch.full((P_pad,), -1, dtype=torch.int32, device=dev)
    pair_row.scatter_(0, pos, (order // k).to(torch.int32))
    pair_of = torch.empty(P, dtype=torch.long, device=dev)
    pair_of.scatter_(0, order, pos)
    be = torch.searchsorted(endp, torch.arange(nblk, device=dev) * BM, right=True)
    blk_exp = torch.where(be < E, be, torch.full_like(be, -1)).to(torch.int32)
    return pair_row, blk_exp, pair_of


@triton.jit
def _moe_bf16_k(A, W, C, PAIR_ROW, BLK_EXP, N, K, sa, swe, swn, sc,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SLOT_ROWS: tl.constexpr,
                GLU: tl.constexpr = False):
    """grouped bf16 GEMM over expert-sorted padded slots: each routed expert's weights are read once per pass,
    however many tree rows chose it.  SLOT_ROWS: A is indexed by slot (second GEMM) instead of activation row."""
    blk = tl.program_id(0)
    nb = tl.program_id(1)
    e = tl.load(BLK_EXP + blk).to(tl.int64)
    if e < 0:
        return
    rows = blk * BM + tl.arange(0, BM)
    arow = tl.load(PAIR_ROW + rows).to(tl.int64)
    valid = arow >= 0
    if SLOT_ROWS:
        arow = rows.to(tl.int64)
    arow = tl.where(valid, arow, 0)
    n = nb * BN + tl.arange(0, BN)
    nm = n < N
    kk0 = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    acu = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + kk0
        km = kk[None, :] < K
        a = tl.load(A + arow[:, None] * sa + kk[None, :], mask=valid[:, None] & km, other=0.0).to(tl.bfloat16)
        w = tl.load(W + e * swe + n[:, None] * swn + kk[None, :], mask=nm[:, None] & km, other=0.0)
        acc += tl.dot(a, tl.trans(w.to(tl.bfloat16)))
        if GLU:  # up rows N + n of the same expert
            u = tl.load(W + e * swe + (n[:, None] + N) * swn + kk[None, :], mask=nm[:, None] & km, other=0.0)
            acu += tl.dot(a, tl.trans(u.to(tl.bfloat16)))
    if GLU:  # == F.silu(gate_bf16) * up_bf16 with torch's bf16 roundings (IEEE exp/div)
        g = acc.to(tl.bfloat16).to(tl.float32)
        sg = tl.math.div_rn(g, 1.0 + libdevice.exp(-g)).to(tl.bfloat16).to(tl.float32)
        acc = sg * acu.to(tl.bfloat16).to(tl.float32)
    tl.store(C + rows[:, None] * sc + n[None, :], acc.to(C.dtype.element_ty), mask=valid[:, None] & nm[None, :])


@triton.jit
def _moe_combine_k(Y, PO, WT, OUT, SH, GL, D, sy, rs, KT: tl.constexpr, BN: tl.constexpr, FINAL: tl.constexpr,
                   SCALE: tl.constexpr, HAS_SH: tl.constexpr, HAS_SG: tl.constexpr):
    """acc[r] = sum_j fp32(bf16(fp32(y[slot(r, j)]) * w[r, j])), j ascending (= the torch combine).  FINAL: the
    MoEFused tail bf16(acc) [* rs] + [sigmoid gate] * shared, each op rounded to bf16 like torch."""
    r = tl.program_id(0).to(tl.int64)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    nm = n < D
    acc = tl.zeros((BN,), dtype=tl.float32)
    for j in tl.static_range(KT):
        sl = tl.load(PO + r * KT + j)
        wj = tl.load(WT + r * KT + j)
        y = tl.load(Y + sl * sy + n, mask=nm, other=0.0).to(tl.float32)
        acc += (y * wj).to(tl.bfloat16).to(tl.float32)
    if FINAL:
        o = acc.to(tl.bfloat16).to(tl.float32)
        if SCALE:
            o = (o * rs).to(tl.bfloat16).to(tl.float32)
        if HAS_SH:
            sh = tl.load(SH + r * D + n, mask=nm, other=0.0).to(tl.float32)
            if HAS_SG:  # GL = torch.sigmoid(gate logit), bf16 (R, 1)
                sh = (tl.load(GL + r).to(tl.float32) * sh).to(tl.bfloat16).to(tl.float32)
            o = (o + sh).to(tl.bfloat16).to(tl.float32)
        tl.store(OUT + r * D + n, o.to(OUT.dtype.element_ty), mask=nm)
    else:
        tl.store(OUT + r * D + n, acc, mask=nm)


def moe_combine(y, pair_of, w, final=False, rs=1.0, sh=None, gl=None):
    """y (P_pad, D) bf16 expert outputs by slot, pair_of (R*k,), w (R, k) fp32 -> (R, D) fp32 weighted sum, or
    (final) the bf16 layer output with routed scale rs, shared expert sh (R, D) and its sigmoid gate gl (R, 1)."""
    R, k = w.shape
    D = y.shape[1]
    out = torch.empty(R, D, dtype=y.dtype if final else torch.float32, device=y.device)
    BN = 1024
    shc = sh.contiguous() if sh is not None else y
    glc = gl.contiguous() if gl is not None else y
    _moe_combine_k[(R, triton.cdiv(D, BN))](y, pair_of, w.float().contiguous(), out, shc, glc, D, y.stride(0),
                                            float(rs), KT=k, BN=BN, FINAL=final, SCALE=final and rs != 1.0,
                                            HAS_SH=sh is not None, HAS_SG=gl is not None, num_warps=4)
    return out


def moe_bf16_gemm(a, w, pair_row, blk_exp, BM, slot_rows=False, BN=None, BK=None, nw=None, glu=False, ns=None):
    """a (R or P_pad, K) bf16; w (E, N, K) bf16 -> C (P_pad, N) bf16 (padding slots unwritten).
    glu: w rows are [gate | up] halves, C = silu(gate) * up (P_pad, N/2)."""
    P = pair_row.shape[0]
    E, N, K = w.shape
    if glu:
        N //= 2
    t = MOE_TILE_DN if slot_rows and MOE_TILE_DN else MOE_TILE
    BN, BK, nw, ns = BN or t[0], BK or t[1], nw or t[2], ns or (t[3] if len(t) > 3 else 3)
    c = torch.empty(P, N, dtype=torch.bfloat16, device=a.device)
    _moe_bf16_k[(P // BM, triton.cdiv(N, BN))](a, w, c, pair_row, blk_exp, N, K, a.stride(0), w.stride(0),
                                                w.stride(1), c.stride(0), BM=BM, BN=BN, BK=BK,
                                                SLOT_ROWS=slot_rows, GLU=glu, num_warps=nw, num_stages=ns)
    return c
