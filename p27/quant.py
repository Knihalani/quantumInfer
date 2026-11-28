"""Exact weight codecs for published low-bit checkpoints (generic: chosen from the checkpoint's own tensors /
quantization_config, never from a model name).

  mxfp4   compressed-tensors "mxfp4-pack-quantized": weight_packed uint8 (N, K/2), two e2m1 codes per byte (low
          nibble = even k), weight_scale uint8 (N, K/32) E8M0 (2^(s-127)).  Every decoded value e2m1 * 2^(s-127) is
          exactly representable in bf16 and in fp32, so decoding is lossless: the engine's GEMM and the fp32
          reference multiply by the same numbers.
  fp8blk  e4m3 weight (N, K) + weight_scale_inv fp32 (N/128, K/128): W = w8 * s.  The block-scaled GEMM applies s to
          each 128x128 block's fp32 partial (y = sum_kb s[nb,kb] (x_kb . w8_kb)), i.e. the exact dequantised matrix;
          the fp32 reference uses w8.float() * s.

QWeight objects stand in for a weight tensor: F.linear(x, qw) dispatches here through __torch_function__, so block
code written against plain tensors runs unchanged on quantised checkpoints.
"""
import torch
import torch.nn.functional as F
try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs: Triton kernels are never launched; torch reference paths run instead
    from kernels import triton, tl

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def e8m0_to_f32(s):
    """uint8 E8M0 -> fp32 2^(s-127) exactly (s=0 -> 2^-127, a subnormal; 255 = NaN by OCP spec)."""
    s = s.to(torch.int32)
    bits = torch.where(s > 0, s << 23, torch.full_like(s, 0x00400000))
    return bits.view(torch.float32)


def mxfp4_dequant(packed, scale, dtype=torch.float32):
    """Reference decode (torch): packed (..., N, K/2) uint8, scale (..., N, K/32) uint8 -> (..., N, K) dtype."""
    lut = E2M1.to(packed.device)
    lo = lut[(packed & 0xF).long()]
    hi = lut[(packed >> 4).long()]
    v = torch.stack([lo, hi], -1).flatten(-2)  # (..., N, K)
    sc = e8m0_to_f32(scale).repeat_interleave(32, -1)
    return (v * sc).to(dtype)


def fp8blk_dequant(w8, s, dtype=torch.float32, qn=None, qk=None):
    """block size inferred from the scale grid when not given (ceil(N / rows), ceil(K / cols))."""
    N, K = w8.shape
    qn = qn or -(-N // s.shape[0])
    qk = qk or -(-K // s.shape[1])
    sf = s.float().repeat_interleave(qn, 0)[:N].repeat_interleave(qk, 1)[:, :K]
    return (w8.float() * sf).to(dtype)


# ------------------------------------------------------------------------------------------- Triton GEMMs
@triton.jit
def _fp4_vals(c):
    """e2m1 code (int32 0..15) -> fp32 value."""
    e = (c >> 1) & 3
    m = (c & 1).to(tl.float32)
    mag = tl.where(e == 0, m * 0.5, (1.0 + 0.5 * m) * tl.exp2((e - 1).to(tl.float32)))
    return tl.where((c & 8) != 0, -mag, mag)


@triton.jit
def _e8m0(s):
    s = s.to(tl.int32)
    bits = tl.where(s > 0, s << 23, 0x00400000)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _moe_fp4_k(A, WP, WS, C, PAIR_ROW, BLK_EXP, NPAIR,
               N, K, sa, swe, swn, sse, ssn, sc,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Grouped MXFP4 GEMM.  Pairs are sorted by expert and padded so every BM-block has one expert (BLK_EXP[blk],
    -1 = empty).  Row r of block blk: pair index p = blk*BM + r (p < NPAIR valid), activation row PAIR_ROW[p].
    C[p, n] = sum_k A[PAIR_ROW[p], k] * W[e, n, k]."""
    blk = tl.program_id(0)
    nb = tl.program_id(1)
    e = tl.load(BLK_EXP + blk)
    if e < 0:
        return
    rows = blk * BM + tl.arange(0, BM)
    arow = tl.load(PAIR_ROW + rows)
    valid = arow >= 0
    arow = tl.where(valid, arow, 0)
    n = nb * BN + tl.arange(0, BN)
    nm = n < N
    j = tl.arange(0, BK // 2)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        ke = k0 + 2 * j
        a_e = tl.load(A + arow[:, None] * sa + ke[None, :], mask=valid[:, None], other=0.0)
        a_o = tl.load(A + arow[:, None] * sa + ke[None, :] + 1, mask=valid[:, None], other=0.0)
        b = tl.load(WP + e * swe + n[:, None] * swn + (k0 // 2 + j)[None, :], mask=nm[:, None], other=0).to(tl.int32)
        sc_ = _e8m0(tl.load(WS + e * sse + n[:, None] * ssn + ((k0 + 2 * j) // 32)[None, :], mask=nm[:, None],
                            other=127))
        w_lo = (_fp4_vals(b & 15) * sc_).to(tl.bfloat16)
        w_hi = (_fp4_vals(b >> 4) * sc_).to(tl.bfloat16)
        acc += tl.dot(a_e.to(tl.bfloat16), tl.trans(w_lo))
        acc += tl.dot(a_o.to(tl.bfloat16), tl.trans(w_hi))
    tl.store(C + rows[:, None] * sc + n[None, :], acc.to(C.dtype.element_ty), mask=valid[:, None] & nm[None, :])


@triton.jit
def _align_k(IDS, PR, BE, PO, P, E, e0, k, P_pad, nblk,
             BP: tl.constexpr, BE_: tl.constexpr, BB: tl.constexpr, BM: tl.constexpr, BF_: tl.constexpr):
    """one-program capacity-free dispatch for small pair counts (decode / verify): same outputs as the torch path."""
    i = tl.arange(0, BP)
    im = i < P
    loc = tl.load(IDS + i, mask=im, other=0).to(tl.int32) - e0
    ok = im & (loc >= 0) & (loc < E)
    loc = tl.where(ok, loc, -1)
    e = tl.arange(0, BE_)
    oh = (loc[:, None] == e[None, :]) & ok[:, None]  # (BP, BE)
    cnt = tl.sum(oh.to(tl.int32), 0)  # (BE,)
    pad = (cnt + BM - 1) // BM * BM
    endp = tl.cumsum(pad, 0)
    start = endp - pad
    same = (loc[:, None] == loc[None, :]) & (i[None, :] < i[:, None]) & ok[None, :]  # earlier pairs, same expert
    within = tl.sum(same.to(tl.int32), 1)
    st_i = tl.sum(tl.where(oh, start[None, :], 0), 1)
    slot = st_i + within
    for f0 in range(0, P_pad, BF_):
        f = f0 + tl.arange(0, BF_)
        tl.store(PR + f, tl.full((BF_,), -1, tl.int32), mask=f < P_pad)
    tl.debug_barrier()
    tl.store(PR + slot, (i // k).to(tl.int32), mask=ok)
    tl.store(PO + i, tl.where(ok, slot, -1).to(tl.int64), mask=im)
    b = tl.arange(0, BB)
    bs = b * BM
    inr = (bs[:, None] >= start[None, :]) & (bs[:, None] < endp[None, :]) & (e[None, :] < E)
    be = tl.sum(tl.where(inr, e[None, :], 0), 1)
    anyr = tl.sum(inr.to(tl.int32), 1) > 0
    tl.store(BE + b, tl.where(anyr, be, -1).to(tl.int32), mask=b < nblk)


@triton.jit
def _alcnt_k(IDS, CNT, P, e0, k, BP: tl.constexpr):
    e = tl.program_id(0)
    i = tl.arange(0, BP)
    loc = tl.load(IDS + i, mask=i < P, other=-1).to(tl.int32) - e0
    tl.store(CNT + e, tl.sum((loc == e).to(tl.int32), 0))


@triton.jit
def _alpre_k(CNT, START, END, E, BM: tl.constexpr, BE: tl.constexpr):
    e = tl.arange(0, BE)
    cnt = tl.load(CNT + e, mask=e < E, other=0)
    pad = (cnt + BM - 1) // BM * BM
    end = tl.cumsum(pad, 0)
    tl.store(START + e, end - pad, mask=e < E)
    tl.store(END + e, end, mask=e < E)


@triton.jit
def _alslot_k(IDS, START, PR, PO, P, E, e0, k, P_pad, BP: tl.constexpr, BF: tl.constexpr):
    i = tl.arange(0, BP)
    im = i < P
    loc = tl.load(IDS + i, mask=im, other=-1).to(tl.int32) - e0
    ok = im & (loc >= 0) & (loc < E)
    same = (loc[:, None] == loc[None, :]) & (i[None, :] < i[:, None]) & ok[None, :]
    within = tl.sum(same.to(tl.int32), 1)
    st = tl.load(START + loc, mask=ok, other=0)
    slot = st + within
    for f0 in range(0, P_pad, BF):
        f = f0 + tl.arange(0, BF)
        tl.store(PR + f, tl.full((BF,), -1, tl.int32), mask=f < P_pad)
    tl.debug_barrier()
    tl.store(PR + slot, (i // k).to(tl.int32), mask=ok)
    tl.store(PO + i, tl.where(ok, slot, -1).to(tl.int64), mask=im)


@triton.jit
def _alblk_k(END, BE, E, ebase, BM: tl.constexpr, BE_: tl.constexpr):
    b = tl.program_id(0) + ebase
    pos = b * BM
    e = tl.arange(0, BE_)
    end = tl.load(END + e, mask=e < E, other=2147483647)
    cnt = tl.sum(((end <= pos) & (e < E)).to(tl.int32), 0)
    tl.store(BE + b, tl.where(cnt < E, cnt, -1).to(tl.int32))


@triton.jit
def _alfill_k(PR, P_pad, BF: tl.constexpr):
    f = tl.program_id(0) * BF + tl.arange(0, BF)
    tl.store(PR + f, tl.full((BF,), -1, tl.int32), mask=f < P_pad)


@triton.jit
def _alslotp_k(IDS, START, PR, PO, P, E, e0, k, BP: tl.constexpr, BPB: tl.constexpr):
    ii = tl.program_id(0) * BPB + tl.arange(0, BPB)
    im = ii < P
    loc = tl.load(IDS + ii, mask=im, other=-1).to(tl.int32) - e0
    ok = im & (loc >= 0) & (loc < E)
    j = tl.arange(0, BP)
    jm = j < P
    jl = tl.load(IDS + j, mask=jm, other=-1).to(tl.int32) - e0
    jok = jm & (jl >= 0) & (jl < E)
    same = (jl[None, :] == loc[:, None]) & (j[None, :] < ii[:, None]) & jok[None, :]
    within = tl.sum(same.to(tl.int32), 1)
    st = tl.load(START + loc, mask=ok, other=0)
    slot = st + within
    tl.store(PR + slot, (ii // k).to(tl.int32), mask=ok)
    tl.store(PO + ii, tl.where(ok, slot, -1).to(tl.int64), mask=im)


def moe_align_fast(topk_ids, n_exp_local, e0, BM):
    """Capacity-free exact dispatch in four small parallel kernels; same outputs as moe_align_torch, without the
    one-SM O(PxE) dispatch kernel that dominates decode passes."""
    R, k = topk_ids.shape
    P = R * k
    E = n_exp_local
    nblk = min(E, P) + (P + BM - 1) // BM
    P_pad = nblk * BM
    dev = topk_ids.device
    cnt = torch.empty(E, dtype=torch.int32, device=dev)
    start = torch.empty(E, dtype=torch.int32, device=dev)
    endp = torch.empty(E, dtype=torch.int32, device=dev)
    pr = torch.empty(P_pad, dtype=torch.int32, device=dev)
    be = torch.empty(nblk, dtype=torch.int32, device=dev)
    po = torch.empty(P, dtype=torch.long, device=dev)
    BP = max(16, triton.next_power_of_2(P))
    BE_ = max(16, triton.next_power_of_2(E))
    ids = topk_ids.reshape(-1).contiguous()
    _alcnt_k[(E,)](ids, cnt, P, e0, k, BP=BP, num_warps=1)
    _alpre_k[(1,)](cnt, start, endp, E, BM=BM, BE=BE_, num_warps=1)
    if P <= 128:
        _alslot_k[(1,)](ids, start, pr, po, P, E, e0, k, P_pad, BP=BP, BF=1024, num_warps=4)
    else:
        BPB = 16
        _alfill_k[(triton.cdiv(P_pad, 1024),)](pr, P_pad, BF=1024, num_warps=4)
        _alslotp_k[(triton.cdiv(P, BPB),)](ids, start, pr, po, P, E, e0, k, BP=BP, BPB=BPB, num_warps=4)
    _alblk_k[(nblk,)](endp, be, E, 0, BM=BM, BE_=BE_, num_warps=1)
    return pr, be, po


ALIGN_TRITON = False  # single-program dispatch kernel
ALIGN_FAST = True  # parallel four-kernel dispatch; exact, 9us inside decode CUDA graphs on H100 (vs ~50us)


def moe_align(topk_ids, n_exp_local, e0, BM):
    R, k = topk_ids.shape
    P = R * k
    E = n_exp_local
    nblk = min(E, P) + (P + BM - 1) // BM
    if ALIGN_FAST and P <= 512 and E <= 512 and nblk <= 512:
        return moe_align_fast(topk_ids, n_exp_local, e0, BM)
    if ALIGN_TRITON and P <= 256 and E <= 512 and nblk <= 512:
        dev = topk_ids.device
        P_pad = nblk * BM
        pr = torch.empty(P_pad, dtype=torch.int32, device=dev)
        be = torch.empty(nblk, dtype=torch.int32, device=dev)
        po = torch.empty(P, dtype=torch.long, device=dev)
        _align_k[(1,)](topk_ids.reshape(-1).contiguous(), pr, be, po, P, E, e0, k, P_pad, nblk,
                       BP=max(16, triton.next_power_of_2(P)), BE_=max(16, triton.next_power_of_2(E)),
                       BB=max(16, triton.next_power_of_2(nblk)), BM=BM, BF_=1024, num_warps=8)
        return pr, be, po
    return moe_align_torch(topk_ids, n_exp_local, e0, BM)


def moe_align_torch(topk_ids, n_exp_local, e0, BM):
    """Capacity-free exact dispatch, graph-safe (static shapes, no host sync).
    topk_ids (R, k) global expert ids; this rank owns experts [e0, e0 + n_exp_local).
    Returns pair_row (P_pad,) int32 activation row of each padded pair slot (-1 = padding),
            blk_exp (P_pad/BM,) int32 local expert of each BM-block (-1 = empty),
            pair_of (R*k,) long slot of each (row, k) pair, -1 if its expert is not local.
    Every (row, expert) pair routed to a local expert gets a slot: nothing is dropped."""
    R, k = topk_ids.shape
    P = R * k
    E = n_exp_local
    dev = topk_ids.device
    loc = topk_ids.reshape(-1).long() - e0
    key = torch.where((loc >= 0) & (loc < E), loc, torch.full_like(loc, E))
    ar = torch.arange(P, device=dev)
    order = torch.argsort(key * P + ar)
    sk = key[order]
    cnt = torch.zeros(E + 1, dtype=torch.long, device=dev).scatter_add_(0, key, torch.ones_like(key))
    first = torch.cumsum(cnt, 0) - cnt
    pad = (cnt[:E] + BM - 1) // BM * BM
    endp = torch.cumsum(pad, 0)
    start = endp - pad
    nblk = min(E, P) + (P + BM - 1) // BM
    P_pad = nblk * BM
    skc = sk.clamp(max=E - 1)
    pos = torch.where(sk < E, start[skc] + (ar - first[sk]), torch.full_like(sk, P_pad))
    pair_row = torch.full((P_pad + 1,), -1, dtype=torch.int32, device=dev)
    pair_row.scatter_(0, pos, (order // k).to(torch.int32))
    pair_row = pair_row[:P_pad].contiguous()
    pair_of = torch.empty(P, dtype=torch.long, device=dev)
    pair_of.scatter_(0, order, torch.where(pos < P_pad, pos, torch.full_like(pos, -1)))
    be = torch.searchsorted(endp, torch.arange(nblk, device=dev) * BM, right=True)
    blk_exp = torch.where(be < E, be, torch.full_like(be, -1)).to(torch.int32)
    return pair_row, blk_exp, pair_of


def moe_fp4_gemm(a, wp, ws, pair_row, blk_exp, BM, out_dtype=torch.bfloat16, BN=64, BK=128):
    """a (R, K) bf16; wp (E, N, K/2) uint8; ws (E, N, K/32) uint8 -> C (P_pad, N)."""
    P = pair_row.shape[0]
    E, N, K2 = wp.shape
    K = 2 * K2
    assert K % BK == 0
    c = torch.empty(P, N, dtype=out_dtype, device=a.device)
    grid = (P // BM, triton.cdiv(N, BN))
    _moe_fp4_k[grid](a, wp, ws, c, pair_row, blk_exp, P, N, K, a.stride(0), wp.stride(0), wp.stride(1),
                     ws.stride(0), ws.stride(1), c.stride(0), BM=BM, BN=BN, BK=BK, num_warps=4)
    return c


@triton.jit
def _fp8blk_k(X, W, S, Y, M, N, K, sx, sw, ss, sy, nkb,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, QN: tl.constexpr):
    """y = x @ (w8 * s)^T with s per (QN rows x BK cols) block: each BK slice's fp32 partial is scaled exactly."""
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    m = pm * BM + tl.arange(0, BM)
    n = pn * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kb in range(0, nkb):
        kk = kb * BK + k
        x = tl.load(X + m[:, None] * sx + kk[None, :], mask=(m[:, None] < M) & (kk[None, :] < K), other=0.0)
        w = tl.load(W + n[:, None] * sw + kk[None, :], mask=(n[:, None] < N) & (kk[None, :] < K), other=0.0)
        part = tl.dot(x.to(tl.bfloat16), tl.trans(w.to(tl.bfloat16)))
        s = tl.load(S + (n // QN) * ss + kb, mask=n < N, other=0.0)
        acc += part * s[None, :]
    tl.store(Y + m[:, None] * sy + n[None, :], acc.to(Y.dtype.element_ty), mask=(m[:, None] < M) & (n[None, :] < N))


@triton.jit
def _fp8blke_k(X, W, S, Y, M, N, K, sx, sw, ss, sy, nkb,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, QN: tl.constexpr):
    """_fp8blk_k specialised for K % BK == 0 and N % BN == 0: unmasked contiguous weight loads vectorise."""
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    m = pm * BM + tl.arange(0, BM)
    n = pn * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    vm = m < M
    for kb in range(0, nkb):
        kk = kb * BK + k
        x = tl.load(X + m[:, None] * sx + kk[None, :], mask=vm[:, None], other=0.0)
        w = tl.load(W + n[:, None] * sw + kk[None, :])
        part = tl.dot(x.to(tl.bfloat16), tl.trans(w.to(tl.bfloat16)))
        sc = tl.load(S + (n // QN) * ss + kb)
        acc += part * sc[None, :]
    tl.store(Y + m[:, None] * sy + n[None, :], acc.to(Y.dtype.element_ty), mask=vm[:, None])


def fp8blke_linear(x, w8, s, qn, qk, out_dtype=None, BN=32, nw=4):
    sh = x.shape
    x2 = x.reshape(-1, sh[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    M, K = x2.shape
    N = w8.shape[0]
    assert K % qk == 0 and N % BN == 0
    y = torch.empty(M, N, dtype=out_dtype or x.dtype, device=x.device)
    BM = 16 if M <= 16 else (32 if M <= 64 else 64)
    _fp8blke_k[(triton.cdiv(M, BM), triton.cdiv(N, BN))](x2, w8, s, y, M, N, K, x2.stride(0), w8.stride(0),
                                                         s.stride(0), y.stride(0), triton.cdiv(K, qk),
                                                         BM=BM, BN=BN, BK=qk, QN=qn, num_warps=nw)
    return y.reshape(*sh[:-1], N)


@triton.jit
def _fp8blk_sk_k(X, W, S, P, M, N, K, sx, sw, ss, spz, spm, nkb, nkc,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, QN: tl.constexpr):
    """split-K partials for _fp8blk_k; each program covers nkc whole quant blocks."""
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    pz = tl.program_id(2)
    m = pm * BM + tl.arange(0, BM)
    n = pn * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    vm = m < M
    nm = n < N
    kb0 = pz * nkc
    kb1 = tl.minimum(kb0 + nkc, nkb)
    for kb in range(kb0, kb1):
        kk = kb * BK + k
        x = tl.load(X + m[:, None] * sx + kk[None, :], mask=vm[:, None] & (kk[None, :] < K), other=0.0)
        w = tl.load(W + n[:, None] * sw + kk[None, :], mask=nm[:, None] & (kk[None, :] < K), other=0.0)
        part = tl.dot(x.to(tl.bfloat16), tl.trans(w.to(tl.bfloat16)))
        sc = tl.load(S + (n // QN) * ss + kb, mask=nm, other=0.0)
        acc += part * sc[None, :]
    tl.store(P + pz * spz + m[:, None] * spm + n[None, :], acc, mask=vm[:, None] & nm[None, :])


@triton.jit
def _fp8skred_k(P, Y, total, N, spz, spm, sy, SK: tl.constexpr, BLK: tl.constexpr):
    pid = tl.program_id(0)
    o = pid * BLK + tl.arange(0, BLK)
    msk = o < total
    m = o // N
    n = o - m * N
    acc = tl.zeros((BLK,), dtype=tl.float32)
    for z in tl.static_range(SK):
        acc += tl.load(P + z * spz + m * spm + n, mask=msk, other=0.0)
    tl.store(Y + m * sy + n, acc.to(Y.dtype.element_ty), mask=msk)


@triton.jit
def _fp8skred_k(P, Y, M, N, spz, spm, sy, SK: tl.constexpr, BN: tl.constexpr):
    r = tl.program_id(0)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    nm = n < N
    acc = tl.zeros((BN,), dtype=tl.float32)
    for z in tl.static_range(SK):
        acc += tl.load(P + z * spz + r * spm + n, mask=nm, other=0.0)
    tl.store(Y + r * sy + n, acc.to(Y.dtype.element_ty), mask=nm)


def fp8blk_sk_linear(x, w8, s, qn, qk, out_dtype=None, BN=64, nw=4, SK=4):
    """split-K block-fp8 linear for small decode row counts: more CTAs and a much shorter serial K loop."""
    sh = x.shape
    x2 = x.reshape(-1, sh[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    M, K = x2.shape
    N = w8.shape[0]
    nkb = triton.cdiv(K, qk)
    nkc = triton.cdiv(nkb, SK)
    BM = 16 if M <= 16 else (32 if M <= 64 else 64)
    part = torch.empty(SK, BM * triton.cdiv(M, BM), N, dtype=torch.float32, device=x.device)
    _fp8blk_sk_k[(triton.cdiv(M, BM), triton.cdiv(N, BN), SK)](x2, w8, s, part, M, N, K, x2.stride(0),
        w8.stride(0), s.stride(0), part.stride(0), part.stride(1), nkb, nkc,
        BM=BM, BN=BN, BK=qk, QN=qn, num_warps=nw)
    mp = BM * triton.cdiv(M, BM)
    y = torch.empty(M, N, dtype=out_dtype or x.dtype, device=x.device)
    _fp8skred_k[(M, triton.cdiv(N, 128))](part, y, M, N, part.stride(0), part.stride(1), y.stride(0), SK=SK, BN=128, num_warps=4)
    return y.reshape(*sh[:-1], N)


def fp8blk_linear(x, w8, s, qn, qk, out_dtype=None):
    sh = x.shape
    x2 = x.reshape(-1, sh[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    M, K = x2.shape
    N = w8.shape[0]
    if not x2.is_cuda:  # torch reference: exact dequantised matrix, fp32 accumulation
        y = F.linear(x2.float(), fp8blk_dequant(w8, s, torch.float32, qn, qk)).to(out_dtype or x.dtype)
        return y.reshape(*sh[:-1], N)
    if M <= 64 and K // qk >= 16:
        sk = 8 if K // qk >= 32 else 4  # decode tiles are latency-bound; long-K projections want more split-K parallelism
        bn = 32 if M <= 16 else 64  # wider trees need larger N tiles; single chains want more split-K CTAs
        return fp8blk_sk_linear(x2, w8, s, qn, qk, out_dtype=out_dtype, BN=bn, nw=4, SK=sk).reshape(*sh[:-1], N)
    y = torch.empty(M, N, dtype=out_dtype or x.dtype, device=x.device)
    BM = 16 if M <= 16 else (32 if M <= 64 else 64)
    BN = 64 if M <= 64 else 128
    _fp8blk_k[(triton.cdiv(M, BM), triton.cdiv(N, BN))](x2, w8, s, y, M, N, K, x2.stride(0), w8.stride(0),
                                                       s.stride(0), y.stride(0), triton.cdiv(K, qk),
                                                       BM=BM, BN=BN, BK=qk, QN=qn, num_warps=4)
    return y.reshape(*sh[:-1], N)


@triton.jit
def _moe_fp8_k(A, W, S, C, PAIR_ROW, BLK_EXP, N, K, sa, swe, swn, sse, ssn, sc, nkb,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, QN: tl.constexpr):
    """Grouped block-fp8 GEMM over expert-sorted padded pairs (see moe_align)."""
    blk = tl.program_id(0)
    nb = tl.program_id(1)
    e = tl.load(BLK_EXP + blk)
    if e < 0:
        return
    rows = blk * BM + tl.arange(0, BM)
    arow = tl.load(PAIR_ROW + rows)
    valid = arow >= 0
    arow = tl.where(valid, arow, 0)
    n = nb * BN + tl.arange(0, BN)
    nm = n < N
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kb in range(0, nkb):
        kk = kb * BK + k
        a = tl.load(A + arow[:, None] * sa + kk[None, :], mask=valid[:, None] & (kk[None, :] < K), other=0.0)
        w = tl.load(W + e * swe + n[:, None] * swn + kk[None, :], mask=nm[:, None] & (kk[None, :] < K), other=0.0)
        part = tl.dot(a.to(tl.bfloat16), tl.trans(w.to(tl.bfloat16)))
        s = tl.load(S + e * sse + (n // QN) * ssn + kb, mask=nm, other=0.0)
        acc += part * s[None, :]
    tl.store(C + rows[:, None] * sc + n[None, :], acc.to(C.dtype.element_ty), mask=valid[:, None] & nm[None, :])


@triton.jit
def _moe_bf16_k(A, W, C, PAIR_ROW, BLK_EXP, N, K, sa, swe, swn, sc,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Grouped bf16 GEMM over expert-sorted padded pairs (see moe_align): each routed expert's weights are read
    once per pass however many tree rows chose it."""
    blk = tl.program_id(0)
    nb = tl.program_id(1)
    e = tl.load(BLK_EXP + blk).to(tl.int64)
    if e < 0:
        return
    rows = blk * BM + tl.arange(0, BM)
    arow = tl.load(PAIR_ROW + rows).to(tl.int64)
    valid = arow >= 0
    arow = tl.where(valid, arow, 0)
    n = nb * BN + tl.arange(0, BN)
    nm = n < N
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + k
        a = tl.load(A + arow[:, None] * sa + kk[None, :], mask=valid[:, None] & (kk[None, :] < K), other=0.0)
        w = tl.load(W + e * swe + n[:, None] * swn + kk[None, :], mask=nm[:, None] & (kk[None, :] < K), other=0.0)
        acc += tl.dot(a.to(tl.bfloat16), tl.trans(w.to(tl.bfloat16)))
    tl.store(C + rows[:, None] * sc + n[None, :], acc.to(C.dtype.element_ty), mask=valid[:, None] & nm[None, :])


def moe_bf16_gemm(a, w, pair_row, blk_exp, BM, out_dtype=torch.bfloat16, BN=64, BK=64):
    """a (R, K) bf16; w (E, N, K) bf16 -> C (P_pad, N); rows of padding slots are left unwritten."""
    P = pair_row.shape[0]
    E, N, K = w.shape
    c = torch.empty(P, N, dtype=out_dtype, device=a.device)
    _moe_bf16_k[(P // BM, triton.cdiv(N, BN))](a, w, c, pair_row, blk_exp, N, K, a.stride(0), w.stride(0),
                                                w.stride(1), c.stride(0), BM=BM, BN=BN, BK=BK, num_warps=4)
    return c


@triton.jit
def _moe_fp8v1_k(A, W, S, C, PAIR_ROW, BLK_EXP, N, K, sa, swe, swn, sse, ssn, sc, nkb,
                 BM: tl.constexpr, RV: tl.constexpr, BN: tl.constexpr, QK: tl.constexpr, QN: tl.constexpr):
    """Small-row grouped block-fp8 CUDA-core GEMM.  The tensor-core kernel always pays a 16-row padded tile;
    decode trees and small batches have only a few rows per expert, so computing exactly RV rows is much cheaper
    while the many output tiles keep every SM busy.  Correct for any occupancy: dispatch blocks hold <= BM rows."""
    blk = tl.program_id(0)
    nb = tl.program_id(1)
    e = tl.load(BLK_EXP + blk).to(tl.int64)
    if e < 0:
        return
    rows = blk * BM + tl.arange(0, RV)
    arow = tl.load(PAIR_ROW + rows).to(tl.int64)
    valid = arow >= 0
    arow = tl.where(valid, arow, 0)
    n = nb * BN + tl.arange(0, BN)
    nm = n < N
    k = tl.arange(0, QK)
    acc = tl.zeros((RV, BN), dtype=tl.float32)
    for kb in range(0, nkb):
        kk = kb * QK + k
        av = tl.load(A + arow[:, None] * sa + kk[None, :], mask=valid[:, None] & (kk[None, :] < K),
                     other=0.0).to(tl.float32)
        wv = tl.load(W + e * swe + n[:, None] * swn + kk[None, :], mask=nm[:, None] & (kk[None, :] < K),
                     other=0.0).to(tl.float32)
        sv = tl.load(S + e * sse + (n // QN) * ssn + kb, mask=nm, other=0.0)
        acc += tl.sum(av[:, None, :] * wv[None, :, :], 2) * sv[None, :]
    tl.store(C + rows[:, None] * sc + n[None, :], acc.to(C.dtype.element_ty), mask=valid[:, None] & nm[None, :])


@triton.jit
def _moe_fp8e_k(A, W, S, C, PAIR_ROW, BLK_EXP, N, K, sa, swe, swn, sse, ssn, sc, nkb,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, QN: tl.constexpr):
    """Grouped block-fp8 tensor-core GEMM specialised for dimensions divisible by the tile/quantum: unmasked
    contiguous weight loads vectorise to whole cache lines, unlike the generic masked kernel."""
    blk = tl.program_id(0)
    nb = tl.program_id(1)
    e = tl.load(BLK_EXP + blk)
    if e < 0:
        return
    rows = blk * BM + tl.arange(0, BM)
    arow = tl.load(PAIR_ROW + rows).to(tl.int64)
    valid = arow >= 0
    arow = tl.where(valid, arow, 0)
    n = nb * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kb in range(0, nkb):
        kk = kb * BK + k
        a = tl.load(A + arow[:, None] * sa + kk[None, :], mask=valid[:, None], other=0.0)
        w = tl.load(W + e * swe + n[:, None] * swn + kk[None, :])
        part = tl.dot(a.to(tl.bfloat16), tl.trans(w.to(tl.bfloat16)))
        sv = tl.load(S + e * sse + (n // QN) * ssn + kb)
        acc += part * sv[None, :]
    tl.store(C + rows[:, None] * sc + n[None, :], acc.to(C.dtype.element_ty), mask=valid[:, None])


def moe_fp8e_gemm(a, w8, s, qn, qk, pair_row, blk_exp, BM, out_dtype=torch.bfloat16, BN=64, nw=4):
    """moe_fp8_gemm fast path for GLM-style multiples (K % qk == 0, N % BN == 0)."""
    P = pair_row.shape[0]
    E, N, K = w8.shape
    assert K % qk == 0 and N % BN == 0 and N % qn == 0
    c = torch.empty(P, N, dtype=out_dtype, device=a.device)
    _moe_fp8e_k[(P // BM, triton.cdiv(N, BN))](a, w8, s, c, pair_row, blk_exp, N, K, a.stride(0), w8.stride(0),
                                               w8.stride(1), s.stride(0), s.stride(1), c.stride(0),
                                               triton.cdiv(K, qk), BM=BM, BN=BN, BK=qk, QN=qn, num_warps=nw)
    return c


@triton.jit
def _moe_fp8glu_k(A, W, S, C, PAIR_ROW, BLK_EXP, I, K, sa, swe, swn, sse, ssn, sc, nkb,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, QN: tl.constexpr):
    """grouped block-fp8 gate/up GEMM with the silu GLU epilogue: one activation tile reads both matching gate/up
    weight tiles and never materialises the 2I projection."""
    blk = tl.program_id(0)
    nb = tl.program_id(1)
    e = tl.load(BLK_EXP + blk)
    if e < 0:
        return
    rows = blk * BM + tl.arange(0, BM)
    arow = tl.load(PAIR_ROW + rows)
    valid = arow >= 0
    arow = tl.where(valid, arow, 0)
    n = nb * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    ag = tl.zeros((BM, BN), dtype=tl.float32)
    au = tl.zeros((BM, BN), dtype=tl.float32)
    for kb in range(0, nkb):
        kk = kb * BK + k
        a = tl.load(A + arow[:, None] * sa + kk[None, :], mask=valid[:, None], other=0.0)
        wg = tl.load(W + e * swe + n[:, None] * swn + kk[None, :])
        wu = tl.load(W + e * swe + (I + n[:, None]) * swn + kk[None, :])
        sg = tl.load(S + e * sse + (n // QN) * ssn + kb)
        su = tl.load(S + e * sse + ((I + n) // QN) * ssn + kb)
        aa = a.to(tl.bfloat16)
        ag += tl.dot(aa, tl.trans(wg.to(tl.bfloat16))) * sg[None, :]
        au += tl.dot(aa, tl.trans(wu.to(tl.bfloat16))) * su[None, :]
    g = ag.to(tl.bfloat16).to(tl.float32)
    u = au.to(tl.bfloat16).to(tl.float32)
    y = (g * tl.sigmoid(g) * u).to(tl.bfloat16)
    tl.store(C + rows[:, None] * sc + n[None, :], y, mask=valid[:, None])


def moe_fp8glu_gemm(a, w8, s, qn, qk, pair_row, blk_exp, BM, inter, nw=4, BN=64):
    """moe_fp8_gemm specialised for [gate|up] + silu, returning the activation directly (P_pad, inter) bf16."""
    P = pair_row.shape[0]
    E, N, K = w8.shape
    assert N == 2 * inter and inter % qn == 0 and inter % 64 == 0 and K % qk == 0
    c = torch.empty(P, inter, dtype=torch.bfloat16, device=a.device)
    _moe_fp8glu_k[(P // BM, triton.cdiv(inter, BN))](a, w8, s, c, pair_row, blk_exp, inter, K, a.stride(0),
        w8.stride(0), w8.stride(1), s.stride(0), s.stride(1), c.stride(0), triton.cdiv(K, qk),
        BM=BM, BN=BN, BK=qk, QN=qn, num_warps=nw)
    return c


@triton.jit
def _moe_fp8a8_k(A, XS, W, S, C, PAIR_ROW, BLK_EXP, N, K, sa, swe, swn, sse, ssn, sc, nkb,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, QN: tl.constexpr):
    """Grouped block-fp8 GEMM with dynamically fp8-quantised activations: fp8 x fp8 tensor-core dots, then the
    exact outer scale product (per-row activation scale x per-output-block weight scale) on each BK partial."""
    blk = tl.program_id(0)
    nb = tl.program_id(1)
    e = tl.load(BLK_EXP + blk)
    if e < 0:
        return
    rows = blk * BM + tl.arange(0, BM)
    arow = tl.load(PAIR_ROW + rows).to(tl.int64)
    valid = arow >= 0
    arow = tl.where(valid, arow, 0)
    sx = tl.load(XS + arow, mask=valid, other=0.0)
    n = nb * BN + tl.arange(0, BN)
    nm = n < N
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kb in range(0, nkb):
        kk = kb * BK + k
        a = tl.load(A + arow[:, None] * sa + kk[None, :], mask=valid[:, None] & (kk[None, :] < K), other=0.0)
        w = tl.load(W + e * swe + n[:, None] * swn + kk[None, :], mask=nm[:, None] & (kk[None, :] < K), other=0.0)
        part = tl.dot(a, tl.trans(w))
        sv = tl.load(S + e * sse + (n // QN) * ssn + kb, mask=nm, other=0.0)
        acc += part * (sx[:, None] * sv[None, :])
    tl.store(C + rows[:, None] * sc + n[None, :], acc.to(C.dtype.element_ty), mask=valid[:, None] & nm[None, :])


def fp8act(x):
    """dynamic per-row e4m3 activation quantisation, x (R,K) -> (x8, scale); y ~= (x8 * scale) @ w."""
    xf = x.float()
    sc = (xf.abs().amax(-1) / 448.0).clamp_min(1e-12)
    return (xf / sc[:, None]).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn), sc


def moe_fp8a8_gemm(a, w8, s, qn, qk, pair_row, blk_exp, BM, out_dtype=torch.bfloat16, BN=64):
    """moe_fp8_gemm with dynamic fp8 activations (the checkpoint's published activation_scheme)."""
    a8, asc = fp8act(a)
    P = pair_row.shape[0]
    E, N, K = w8.shape
    c = torch.empty(P, N, dtype=out_dtype, device=a.device)
    _moe_fp8a8_k[(P // BM, triton.cdiv(N, BN))](a8, asc, w8, s, c, pair_row, blk_exp, N, K, a8.stride(0),
                                                w8.stride(0), w8.stride(1), s.stride(0), s.stride(1), c.stride(0),
                                                triton.cdiv(K, qk), BM=BM, BN=BN, BK=qk, QN=qn, num_warps=4)
    return c


def moe_fp8_gemm(a, w8, s, qn, qk, pair_row, blk_exp, BM, out_dtype=torch.bfloat16, BN=64, gemv1=False):
    """a (R, K) bf16; w8 (E, N, K) e4m3; s (E, N/qn, K/qk) fp32 -> C (P_pad, N)."""
    P = pair_row.shape[0]
    E, N, K = w8.shape
    if not gemv1 and K % qk == 0 and N % qn == 0 and N % BN == 0:
        return moe_fp8e_gemm(a, w8, s, qn, qk, pair_row, blk_exp, BM, out_dtype=out_dtype, BN=BN)
    c = torch.empty(P, N, dtype=out_dtype, device=a.device)
    if gemv1:
        BNV = 8
        RV = 1 if gemv1 is True else int(gemv1)
        _moe_fp8v1_k[(P // BM, triton.cdiv(N, BNV))](a, w8, s, c, pair_row, blk_exp, N, K, a.stride(0),
                                                     w8.stride(0), w8.stride(1), s.stride(0), s.stride(1),
                                                     c.stride(0), triton.cdiv(K, qk), BM=BM, RV=RV, BN=BNV,
                                                     QK=qk, QN=qn, num_warps=4)
        return c
    _moe_fp8_k[(P // BM, triton.cdiv(N, BN))](a, w8, s, c, pair_row, blk_exp, N, K, a.stride(0), w8.stride(0),
                                               w8.stride(1), s.stride(0), s.stride(1), c.stride(0),
                                               triton.cdiv(K, qk), BM=BM, BN=BN, BK=qk, QN=qn, num_warps=4)
    return c


@triton.jit
def _router8_k(X, W, B, IDX, OUT, K, sx, sw, E: tl.constexpr, BK: tl.constexpr, KTOP: tl.constexpr, RSCALE: tl.constexpr):
    """fused sigmoid router for E<=256, top-k<=8: bf16 tensor-core x@w^T, fp32 logits/scores, correction-bias
    selection, renormalised routed weights.  One program per row."""
    r = tl.program_id(0)
    e = tl.arange(0, E)
    k = tl.arange(0, BK)
    acc = tl.zeros((E,), dtype=tl.float32)
    for k0 in range(0, K, BK):
        xv = tl.load(X + r * sx + k0 + k, mask=(k0 + k) < K, other=0.0).to(tl.bfloat16)
        wv = tl.load(W + e[:, None] * sw + (k0 + k)[None, :], mask=((k0 + k)[None, :] < K), other=0.0).to(tl.bfloat16)
        # E x BK times BK x 1 is below tensor-core tile width; use an explicit fp32 sum (the router is weight-bandwidth bound)
        acc += tl.sum(xv[None, :] * wv, 1)
    sc = tl.sigmoid(acc)
    ch = sc + tl.load(B + e)
    live = e < E
    wsum = 0.0
    for j in tl.static_range(KTOP):
        v = tl.where(live, ch, -float("inf"))
        mx = tl.max(v, 0)
        ii = tl.sum(tl.where(v == mx, e, 0), 0)
        ws = tl.sum(tl.where(e == ii, sc, 0.0), 0)
        tl.store(IDX + r * KTOP + j, ii.to(tl.int64))
        tl.store(OUT + r * KTOP + j, ws)
        wsum += ws
        live = live & (e != ii)
    for j in tl.static_range(KTOP):
        ws = tl.load(OUT + r * KTOP + j)
        tl.store(OUT + r * KTOP + j, ws / (wsum + 1e-20) * RSCALE)


def router8(x, wr, bias, k, rscale):
    """fused GLM-style sigmoid router (n_group=1): returns idx (R,k) long and renormalised weights fp32."""
    R, K = x.shape
    E = wr.shape[0]
    idx = torch.empty(R, k, dtype=torch.long, device=x.device)
    out = torch.empty(R, k, dtype=torch.float32, device=x.device)
    _router8_k[(R,)](x, wr, bias, idx, out, K, x.stride(0), wr.stride(0), E=triton.next_power_of_2(E),
                     BK=128, KTOP=k, RSCALE=rscale, num_warps=8)
    return idx, out


@triton.jit
def _moecomb_k(Y, PO, W, OUT, D, sy, k, BD: tl.constexpr, KTOP: tl.constexpr):
    r = tl.program_id(0)
    nb = tl.program_id(1)
    n = nb * BD + tl.arange(0, BD)
    nm = n < D
    acc = tl.zeros((BD,), dtype=tl.float32)
    for j in tl.static_range(KTOP):
        slot = tl.load(PO + r * KTOP + j)
        wt = tl.load(W + r * KTOP + j).to(tl.float32)
        v = tl.load(Y + slot * sy + n, mask=(slot >= 0) & nm, other=0.0)
        acc += wt * v
    tl.store(OUT + r * D + n, acc, mask=nm)


def moe_combine(y, po, w, R, k):
    """fused capacity-free expert gather + routed-weight sum: out[r] = sum_j w[r,j] y[po[r,j]]."""
    D = y.shape[1]
    out = torch.empty(R, D, dtype=torch.float32, device=y.device)
    BD = 512 if D >= 512 else triton.next_power_of_2(D)
    _moecomb_k[(R, triton.cdiv(D, BD))](y, po, w.reshape(-1).contiguous(), out, D, y.stride(0), k,
                                        BD=BD, KTOP=k, num_warps=4)
    return out


class QWeight:
    """A quantised (N, K) weight for blocks.LINEAR (core hook: w.lin(x)).  segs: list of ("bf16", t) or
    ("fp8blk", w8, s, qn, qk); several segments = row-concatenated (fused projections)."""

    def __init__(self, segs):
        self.segs = segs
        self.shape = torch.Size([sum(g[1].shape[0] for g in segs), segs[0][1].shape[1]])

    def lin(self, x):
        outs = [_lin(x, g) for g in self.segs]
        return outs[0] if len(outs) == 1 else torch.cat(outs, -1)

    def nbytes(self):
        return sum(t.numel() * t.element_size() for g in self.segs for t in g[1:] if isinstance(t, torch.Tensor))

    def numel(self):
        return self.nbytes()

    def element_size(self):
        return 1

    def dequant(self, dtype=torch.float32):
        return torch.cat([g[1].to(dtype) if g[0] == "bf16" else
                          (g[1].float() * g[2].float().repeat_interleave(g[3], 0)[:g[1].shape[0]]
                           .repeat_interleave(g[4], 1)[:, :g[1].shape[1]]).to(dtype) for g in self.segs], 0)


def pad_fp8_rows(w8, s, qn):
    """zero-pad a block-fp8 weight to a whole row tile so row-concatenation preserves the scale grid."""
    N, K = w8.shape
    pad = (-N) % qn
    if not pad:
        return w8
    return torch.cat([w8, torch.zeros(pad, K, dtype=w8.dtype, device=w8.device)], 0).contiguous()


def cat_rows_fp8_padded(ws):
    """row-concatenate single-segment block-fp8 QWeights, zero-padding each to its quantum tile; returns
    (fused QWeight, unpadded row counts), or None if any input is another format."""
    parts = []
    for w in ws:
        if not isinstance(w, QWeight) or len(w.segs) != 1 or w.segs[0][0] != "fp8blk":
            return None
        parts.append(w.segs[0])
    qn, qk = parts[0][3], parts[0][4]
    if any(p[3:] != (qn, qk) for p in parts):
        return None
    ws2 = [pad_fp8_rows(p[1], p[2], qn) for p in parts]
    ss2 = [p[2] for p in parts]
    return QWeight([("fp8blk", torch.cat(ws2, 0).contiguous(), torch.cat(ss2, 0).contiguous(), qn, qk)]), [p[1].shape[0] for p in parts]


def cat_rows(ws):
    """row-concatenate weights (tensors and/or QWeights) into one fused weight."""
    if all(isinstance(w, torch.Tensor) for w in ws):
        return torch.cat(ws, 0).contiguous()
    segs = []
    for w in ws:
        segs += w.segs if isinstance(w, QWeight) else [("bf16", w)]
    # merge runs of block-fp8 segments with the same tile whose row counts are tile multiples: one GEMM instead of
    # several + a concat (the scale grid concatenates exactly)
    out = []
    for g in segs:
        p = out[-1] if out else None
        if (p is not None and p[0] == "fp8blk" and g[0] == "fp8blk" and p[3:] == g[3:]
                and p[1].shape[0] % p[3] == 0 and p[1].shape[1] == g[1].shape[1]):
            out[-1] = ("fp8blk", torch.cat([p[1], g[1]], 0).contiguous(), torch.cat([p[2], g[2]], 0).contiguous(),
                       p[3], p[4])
        else:
            out.append(g)
    return QWeight(out)


def _lin(x, g):
    if g[0] == "bf16":
        return F.linear(x, g[1])
    if g[0] == "fp8blk":
        return fp8blk_linear(x, g[1], g[2], g[3], g[4])
    raise NotImplementedError(g[0])
