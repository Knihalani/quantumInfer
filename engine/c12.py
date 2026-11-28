# COPIED UNCHANGED from gpu/exp_o3_latency (lane O3, round 6); used by wcode.py as the lossless weight-code feature.
"""C12: a lossless 12-bit weight format read directly by the verify GEMM (lane O3).

bf16 bits = [sign | e7..e1 | e0 m6..m0] = hi byte | lo byte.  The lo byte is stored raw (8 bits).  The hi byte = sign
plus the top 7 exponent bits; inside a (row, 128-column) group the top exponent bits span only a few values (the
exponent carries ~2.7 bits of entropy, lane R1), so hi = sign<<7 | (base + c) with a 3-bit offset c: 4 bits per weight.
Total 8 + 4 + 8/128 = 12.06 bits (75.4% of bf16).  Weights whose top exponent bits fall below the 8-value window
(|w| < ~2^-14 of the group max; 0.016% of Qwen3-8B's weights) are OUTLIERS: their slot decodes to v = 2^(2 base - 127)
and the GEMM epilogue adds x*(-v) + x*w_true from a per-row list (both products exact in fp32).  So every output is the
fp32 accumulation of exact products of x with the TRUE bf16 weights (lossless up to accumulation order, like any GEMM
kernel choice).

Decode is SWAR inline PTX: 4 weights per 32-bit register, ~2 instructions per weight (and/add/shl/or + 2 prmt), right
before the tensor-core dot.  No extra memory: the C12 planes REPLACE the bf16 weights (12 GB instead of 16 GB for 8B)."""
import torch
import triton
import triton.language as tl

DEV = "cuda"
BF = torch.bfloat16
G = 128
H = 64


def encode(w):
    """w (N, K) bf16 -> dict(lo (N,K) u8, ex (N,K/2) u8, base (N,K/128) u8, roff/rcnt (N,) i32, ok (n_out,) i32,
    oa/ob (n_out,) f32, maxc int)."""
    N, K = w.shape
    assert K % G == 0
    b = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    lo = (b & 0xFF).to(torch.uint8)
    hi = b >> 8
    sign = hi >> 7
    eh = hi & 0x7F
    base = (eh.view(N, K // G, G).amax(-1) - 7).clamp(min=0)  # (N, K/G)
    bb = base.repeat_interleave(G, 1)
    off = eh - bb
    out = off < 0
    code = torch.where(out, torch.zeros_like(off), (sign << 3) | off)
    lo = torch.where(out, torch.zeros_like(lo), lo)
    cv = code.view(N, K // G, 2, H)
    ex = (cv[:, :, 0] | (cv[:, :, 1] << 4)).reshape(N, K // 2).to(torch.uint8)
    # outliers: slot decodes to v = bits(base << 8); correction x*(-v) + x*w
    r, k = out.nonzero(as_tuple=True)
    vbits = (bb[r, k] << 8)
    v = (vbits - ((vbits >> 15) << 16)).to(torch.int16).view(BF).float()
    wt = w[r, k].float()
    cnt = torch.bincount(r, minlength=N).to(torch.int32)
    roff = (torch.cumsum(cnt, 0) - cnt).to(torch.int32)
    order = torch.argsort(r, stable=True)
    C = dict(lo=lo.contiguous(), ex=ex.contiguous(), base=base.to(torch.uint8).contiguous(), roff=roff, rcnt=cnt,
             ok=k[order].to(torch.int32).contiguous(), oa=(-v[order]).contiguous(), ob=wt[order].contiguous(),
             maxc=int(cnt.max()) if N else 0, N=N, K=K)
    if C["ok"].numel() == 0:  # keep valid pointers
        C["ok"] = torch.zeros(1, dtype=torch.int32, device=w.device)
        C["oa"] = torch.zeros(1, dtype=torch.float32, device=w.device)
        C["ob"] = torch.zeros(1, dtype=torch.float32, device=w.device)
    return C


def decode(C):
    """Reference decode to bf16 (for checks and for prefill of long prompts)."""
    N, K = C["N"], C["K"]
    lo = C["lo"].to(torch.int32)
    exv = C["ex"].to(torch.int32).view(N, K // G, H)
    code = torch.stack([exv & 15, exv >> 4], 2).reshape(N, K)
    bb = C["base"].to(torch.int32).repeat_interleave(G, 1)
    hi = ((code & 7) + bb) | ((code & 8) << 4)
    bits = (hi << 8) | lo
    w = (bits - ((bits >> 15) << 16)).to(torch.int16).view(BF).clone()
    if C["rcnt"].sum() > 0:
        r = torch.repeat_interleave(torch.arange(N, device=lo.device), C["rcnt"].long())
        w[r, C["ok"].long()] = C["ob"].to(BF)
    return w


def nbytes(C):
    return sum(C[k].numel() * C[k].element_size() for k in ("lo", "ex", "base", "roff", "rcnt", "ok", "oa", "ob"))


_ASM_LO = """
{
.reg .b32 c, t, s, h;
and.b32 c, $3, 0x0F0F0F0F;
and.b32 t, c, 0x07070707;
add.u32 t, t, $4;
and.b32 s, c, 0x08080808;
shl.b32 s, s, 4;
or.b32 h, t, s;
prmt.b32 $0, $2, h, 0x5140;
prmt.b32 $1, $2, h, 0x7362;
}
"""
_ASM_HI = """
{
.reg .b32 c, t, s, h;
shr.b32 c, $3, 4;
and.b32 c, c, 0x0F0F0F0F;
and.b32 t, c, 0x07070707;
add.u32 t, t, $4;
and.b32 s, c, 0x08080808;
shl.b32 s, s, 4;
or.b32 h, t, s;
prmt.b32 $0, $2, h, 0x5140;
prmt.b32 $1, $2, h, 0x7362;
}
"""


@triton.jit
def _c12_kernel(X, LO, EX, BASE, ROFF, RCNT, OK, OA, OB, Y, RES, M, N, K, sxm, sym, srm, KSPL, MAXC,
                BM: tl.constexpr, BN: tl.constexpr, ATOMIC: tl.constexpr, HASRES: tl.constexpr):
    pn = tl.program_id(0)
    pk = tl.program_id(1)
    rm = tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rh = tl.arange(0, 64)
    mm = rm[:, None] < M
    acc = tl.zeros([BM, BN], tl.float32)
    k0 = pk * KSPL
    KG = K // 128
    for k in range(k0, k0 + KSPL, 128):
        xl = tl.load(X + rm[:, None] * sxm + (k + rh)[None, :], mask=mm, other=0.0)
        xh = tl.load(X + rm[:, None] * sxm + (k + 64 + rh)[None, :], mask=mm, other=0.0)
        ll = tl.load(LO + rn[:, None] * K + (k + rh)[None, :])
        lh = tl.load(LO + rn[:, None] * K + (k + 64 + rh)[None, :])
        ex = tl.load(EX + rn[:, None] * (K // 2) + (k // 2 + rh)[None, :])
        b = tl.broadcast_to(tl.load(BASE + rn * KG + k // 128)[:, None], [BN, 64])
        wl = tl.inline_asm_elementwise(_ASM_LO_C, "=r,=r,r,r,r", [ll, ex, b], dtype=tl.bfloat16, is_pure=True, pack=4)
        wh = tl.inline_asm_elementwise(_ASM_HI_C, "=r,=r,r,r,r", [lh, ex, b], dtype=tl.bfloat16, is_pure=True, pack=4)
        acc += tl.dot(xl, tl.trans(wl))
        acc += tl.dot(xh, tl.trans(wh))
    if pk == 0:  # outlier corrections (exact products with the true weights)
        ro = tl.load(ROFF + rn)
        rc = tl.load(RCNT + rn)
        for c in range(0, MAXC):
            val = c < rc
            idx = ro + c
            kk = tl.load(OK + idx, mask=val, other=0)
            a = tl.load(OA + idx, mask=val, other=0.0)
            bb = tl.load(OB + idx, mask=val, other=0.0)
            xv = tl.load(X + rm[:, None] * sxm + kk[None, :], mask=mm & val[None, :], other=0.0).to(tl.float32)
            acc += xv * a[None, :]
            acc += xv * bb[None, :]
    msk = mm & (rn[None, :] < N)
    if HASRES:
        if pk == 0:
            acc += tl.load(RES + rm[:, None] * srm + rn[None, :], mask=msk, other=0.0).to(tl.float32)
    if ATOMIC:
        tl.atomic_add(Y + rm[:, None] * sym + rn[None, :], acc, mask=msk)
    else:
        tl.store(Y + rm[:, None] * sym + rn[None, :], acc.to(Y.dtype.element_ty), mask=msk)


_ASM_LO_C = tl.constexpr(_ASM_LO)
_ASM_HI_C = tl.constexpr(_ASM_HI)

CFG = {}  # (N, K, Mbucket) -> (BN, split, warps, stages)


def mbucket(M):
    return max(16, triton.next_power_of_2(M))


def mm(x, C, res=None, cfg=None, out_dtype=BF):
    """y = x @ W^T (+ res).  x (M, K) bf16 contiguous rows."""
    M, K = x.shape
    N = C["N"]
    BM = mbucket(M)
    BN, split, warps, stages = cfg or CFG.get((N, K, BM), (64, 1, 4, 3))
    if split > 1:
        y = torch.zeros(M, N, device=x.device, dtype=torch.float32)
    else:
        y = torch.empty(M, N, device=x.device, dtype=out_dtype)
    r = res if res is not None else y
    _c12_kernel[(triton.cdiv(N, BN), split)](
        x, C["lo"], C["ex"], C["base"], C["roff"], C["rcnt"], C["ok"], C["oa"], C["ob"], y, r, M, N, K,
        x.stride(0), y.stride(0), r.stride(0), K // split, C["maxc"],
        BM=BM, BN=BN, ATOMIC=split > 1, HASRES=res is not None, num_warps=warps, num_stages=stages)
    return y if split == 1 else y.to(out_dtype)


def encode_chunked(w, rows=8192):
    if w.shape[0] <= rows:
        return encode(w)
    parts = [encode(w[i:i + rows]) for i in range(0, w.shape[0], rows)]
    C = dict(N=w.shape[0], K=w.shape[1])
    for k in ("lo", "ex", "base", "rcnt"):
        C[k] = torch.cat([p[k] for p in parts]).contiguous()
    tot, ok, oa, ob, roff = 0, [], [], [], []
    for p in parts:
        n_o = int(p["rcnt"].sum())
        roff.append(p["roff"] + tot)
        ok.append(p["ok"][:n_o])
        oa.append(p["oa"][:n_o])
        ob.append(p["ob"][:n_o])
        tot += n_o
    C["roff"] = torch.cat(roff).to(torch.int32).contiguous()
    C["ok"] = torch.cat(ok).contiguous() if tot else torch.zeros(1, dtype=torch.int32, device=w.device)
    C["oa"] = torch.cat(oa).contiguous() if tot else torch.zeros(1, dtype=torch.float32, device=w.device)
    C["ob"] = torch.cat(ob).contiguous() if tot else torch.zeros(1, dtype=torch.float32, device=w.device)
    C["maxc"] = int(C["rcnt"].max())
    return C


# ----------------------------------------------------------------------------- v3: explicit register prefetch
@triton.jit
def _ldg(LO, EX, BASE, rn, k, K, rh, ok):
    m2 = ok & (rn[:, None] >= 0)
    ll = tl.load(LO + rn[:, None] * K + (k + rh)[None, :], mask=m2, other=0)
    lh = tl.load(LO + rn[:, None] * K + (k + 64 + rh)[None, :], mask=m2, other=0)
    ex = tl.load(EX + rn[:, None] * (K // 2) + (k // 2 + rh)[None, :], mask=m2, other=0)
    b = tl.load(BASE + rn * (K // 128) + k // 128, mask=ok & (rn >= 0), other=0)
    return ll, lh, ex, b


@triton.jit
def _c12_pf(X, LO, EX, BASE, ROFF, RCNT, OK, OA, OB, Y, M, N, K, sxm, sym, KSPL, MAXC,
            BM: tl.constexpr, BN: tl.constexpr, ATOMIC: tl.constexpr, PF: tl.constexpr):
    pn = tl.program_id(0)
    pk = tl.program_id(1)
    rm = tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rh = tl.arange(0, 64)
    mm = rm[:, None] < M
    acc = tl.zeros([BM, BN], tl.float32)
    k0 = pk * KSPL
    kend = k0 + KSPL
    a_ll, a_lh, a_ex, a_b = _ldg(LO, EX, BASE, rn, k0, K, rh, k0 < kend)
    if PF == 2:
        b_ll, b_lh, b_ex, b_b = _ldg(LO, EX, BASE, rn, k0 + 128, K, rh, k0 + 128 < kend)
    for k in range(k0, kend, 128):
        if PF == 2:
            c_ll, c_lh, c_ex, c_b = _ldg(LO, EX, BASE, rn, k + 256, K, rh, k + 256 < kend)
        else:
            c_ll, c_lh, c_ex, c_b = _ldg(LO, EX, BASE, rn, k + 128, K, rh, k + 128 < kend)
        xl = tl.load(X + rm[:, None] * sxm + (k + rh)[None, :], mask=mm, other=0.0)
        xh = tl.load(X + rm[:, None] * sxm + (k + 64 + rh)[None, :], mask=mm, other=0.0)
        bb = tl.broadcast_to(a_b[:, None], [BN, 64])
        wl = tl.inline_asm_elementwise(_ASM_LO_C, "=r,=r,r,r,r", [a_ll, a_ex, bb], dtype=tl.bfloat16, is_pure=True,
                                       pack=4)
        wh = tl.inline_asm_elementwise(_ASM_HI_C, "=r,=r,r,r,r", [a_lh, a_ex, bb], dtype=tl.bfloat16, is_pure=True,
                                       pack=4)
        acc += tl.dot(xl, tl.trans(wl))
        acc += tl.dot(xh, tl.trans(wh))
        if PF == 2:
            a_ll, a_lh, a_ex, a_b = b_ll, b_lh, b_ex, b_b
            b_ll, b_lh, b_ex, b_b = c_ll, c_lh, c_ex, c_b
        else:
            a_ll, a_lh, a_ex, a_b = c_ll, c_lh, c_ex, c_b
    if pk == 0:
        ro = tl.load(ROFF + rn)
        rc = tl.load(RCNT + rn)
        for c in range(0, MAXC):
            val = c < rc
            idx = ro + c
            kk = tl.load(OK + idx, mask=val, other=0)
            a = tl.load(OA + idx, mask=val, other=0.0)
            b2 = tl.load(OB + idx, mask=val, other=0.0)
            xv = tl.load(X + rm[:, None] * sxm + kk[None, :], mask=mm & val[None, :], other=0.0).to(tl.float32)
            acc += xv * a[None, :]
            acc += xv * b2[None, :]
    msk = mm & (rn[None, :] < N)
    if ATOMIC:
        tl.atomic_add(Y + rm[:, None] * sym + rn[None, :], acc, mask=msk)
    else:
        tl.store(Y + rm[:, None] * sym + rn[None, :], acc.to(Y.dtype.element_ty), mask=msk)


def mm_pf(x, C, cfg, out_dtype=BF):
    """cfg = (BN, split, warps, PF)."""
    M, K = x.shape
    N = C["N"]
    BM = mbucket(M)
    BN, split, warps, pf = cfg
    if split > 1:
        y = torch.zeros(M, N, device=x.device, dtype=torch.float32)
    else:
        y = torch.empty(M, N, device=x.device, dtype=out_dtype)
    _c12_pf[(triton.cdiv(N, BN), split)](
        x, C["lo"], C["ex"], C["base"], C["roff"], C["rcnt"], C["ok"], C["oa"], C["ob"], y, M, N, K,
        x.stride(0), y.stride(0), K // split, C["maxc"], BM=BM, BN=BN, ATOMIC=split > 1, PF=pf,
        num_warps=warps, num_stages=1)
    return y if split == 1 else y.to(out_dtype)


# ----------------------------------------------------------------------------- torch op wrapper (opaque to inductor)
@torch.library.custom_op("o3::c12mm", mutates_args=())
def c12mm_op(x: torch.Tensor, lo: torch.Tensor, ex: torch.Tensor, base: torch.Tensor, roff: torch.Tensor,
             rcnt: torch.Tensor, ok: torch.Tensor, oa: torch.Tensor, ob: torch.Tensor, maxc: int, BN: int, split: int,
             warps: int, pf: int) -> torch.Tensor:
    C = dict(lo=lo, ex=ex, base=base, roff=roff, rcnt=rcnt, ok=ok, oa=oa, ob=ob, maxc=maxc, N=lo.shape[0],
             K=lo.shape[1])
    return mm_pf(x.contiguous(), C, (BN, split, warps, pf))


@c12mm_op.register_fake
def _c12mm_fake(x, lo, ex, base, roff, rcnt, ok, oa, ob, maxc, BN, split, warps, pf):
    return x.new_empty(x.shape[0], lo.shape[0])


PFCFG = {}  # (N, K, BM) -> (BN, split, warps, pf)


def lin(x, w):
    """F.linear for a bf16 weight or a C12 dict."""
    if isinstance(w, dict) and w.get("core"):
        import c12w
        x2 = x.reshape(-1, x.shape[-1])
        if x2.shape[0] > 64:
            return torch.nn.functional.linear(x, c12w.decode(w))
        return c12w.lin(x, w)
    if isinstance(w, dict) and w.get("frag"):
        import c12cu
        return c12cu.lin(x, w)
    if isinstance(w, dict):
        x2 = x.reshape(-1, x.shape[-1])
        if x2.shape[0] > 64:  # prefill of long prompts: decode this matrix (exact bf16) and use cuBLAS
            return torch.nn.functional.linear(x, decode(w))
        cfg = PFCFG.get((w["N"], w["K"], mbucket(x2.shape[0])), (32, 2, 4, 2))
        y = c12mm_op(x2, w["lo"], w["ex"], w["base"], w["roff"], w["rcnt"], w["ok"], w["oa"], w["ob"], w["maxc"],
                     *cfg)
        return y.view(*x.shape[:-1], w["N"])
    return torch.nn.functional.linear(x, w)
