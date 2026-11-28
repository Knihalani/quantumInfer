"""Measurement record (hash copied from gpu/exp_quantum/qengine.py; uniform fixed to 23 bits): G(rid, token) i.i.d. Gumbel,
rid = (seq mod 2^11) * 2^21 + absolute position of the token being sampled (alias-free for positions < 2^21 = 2,097,152;
T27 BUG-004: the old seq*65536 aliased (seq, pos >= 65536) with (seq + 1, pos - 65536)).  Token = argmax(z/T + G) -> exact softmax(z/T) sample."""
import torch

RID_POS_BITS = 21
RID_SEQ_BITS = 32 - RID_POS_BITS
RID_MULT = 1 << RID_POS_BITS
RID_SEQ_MASK = (1 << RID_SEQ_BITS) - 1


def rid_of(seq, pos):
    """record id of the token sampled at absolute position pos of sequence seq (ints or tensors)."""
    return (seq & RID_SEQ_MASK) * RID_MULT + pos
try:
    import triton
    import triton.language as tl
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


@triton.jit
def _fmix(x):
    x ^= x >> 16
    x *= 0x85EBCA6B
    x ^= x >> 13
    x *= 0xC2B2AE35
    x ^= x >> 16
    return x


@triton.jit
def _gumbel(rid, vid):
    x = _fmix(rid.to(tl.uint32) * 0x9E3779B1)
    x = _fmix(x ^ (vid.to(tl.uint32) * 0x7FEB352D + 0x68E31DA4))
    x = _fmix(x + rid.to(tl.uint32))
    # 23-bit uniform: (k + 0.5) is exact in fp32 for k < 2^23, so u < 1 always (the exp_quantum version used 24 bits:
    # (2^24 - 1) + 0.5 rounds to 2^24 in fp32 -> u = 1 -> G = +inf on ~0.9% of 152k-token rows; see FINDINGS)
    u = ((x >> 9).to(tl.float32) + 0.5) * (1.0 / 8388608.0)
    return -tl.log(-tl.log(u))


@triton.jit
def _gargmax_k(Z, RID, OV, OI, V, sz, invT, NCH, GREEDY: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    c = tl.program_id(1)
    offs = c * BLOCK + tl.arange(0, BLOCK)
    msk = offs < V
    z = tl.load(Z + r * sz + offs, mask=msk, other=0.0).to(tl.float32)
    rid = tl.load(RID + r)
    if GREEDY:
        s = z
    else:
        s = z * invT + _gumbel(rid, offs)
    s = tl.where(msk, s, float("-inf"))
    m = tl.max(s, 0)
    i = tl.argmax(s, 0)
    tl.store(OV + r * NCH + c, m)
    tl.store(OI + r * NCH + c, i + c * BLOCK)


GB = 4096


def gumbel_argmax(z, rid, T=1.0):
    """z (R, V) any float dtype; rid (R,) int32.  T=0 -> greedy argmax."""
    R, V = z.shape
    nch = triton.cdiv(V, GB)
    ov = torch.empty(R, nch, device=z.device, dtype=torch.float32)
    oi = torch.empty(R, nch, device=z.device, dtype=torch.int32)
    _gargmax_k[(R, nch)](z, rid, ov, oi, V, z.stride(0), 1.0 / max(T, 1e-6), nch, GREEDY=(T == 0), BLOCK=GB)
    return oi.gather(1, ov.argmax(1, keepdim=True))[:, 0].long()




@triton.jit
def _gtopk_k(Z, RID, OV, OI, V, sz, invT, NCH, GREEDY: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    c = tl.program_id(1)
    offs = c * BLOCK + tl.arange(0, BLOCK)
    msk = offs < V
    z = tl.load(Z + r * sz + offs, mask=msk, other=0.0).to(tl.float32)
    rid = tl.load(RID + r)
    if GREEDY:
        s = z
    else:
        s = z * invT + _gumbel(rid, offs)
    s = tl.where(msk, s, float("-inf"))
    lane = tl.arange(0, BLOCK)
    for j in tl.static_range(K):
        m = tl.max(s, 0)
        i = tl.argmax(s, 0)
        tl.store(OV + (r * NCH + c) * K + j, m)
        tl.store(OI + (r * NCH + c) * K + j, i + c * BLOCK)
        s = tl.where(lane == i, float("-inf"), s)


def gumbel_topk(z, rid, T=1.0, k=1):
    """top-k tokens of z/T + deterministic Gumbel without materialising the (R, V) score field."""
    R, V = z.shape
    nch = triton.cdiv(V, GB)
    ov = torch.empty(R, nch * k, device=z.device, dtype=torch.float32)
    oi = torch.empty(R, nch * k, device=z.device, dtype=torch.int32)
    _gtopk_k[(R, nch)](z, rid, ov, oi, V, z.stride(0), 1.0 / max(T, 1e-6), nch,
                       GREEDY=(T == 0), K=k, BLOCK=GB)
    tk = ov.topk(k, 1).indices
    return oi.gather(1, tk).long()


def _fmix_t(x):
    M = 0xFFFFFFFF
    x = x ^ (x >> 16)
    x = (x * 0x85EBCA6B) & M
    x = x ^ (x >> 13)
    x = (x * 0xC2B2AE35) & M
    return x ^ (x >> 16)


def gumbel_ref(rid, vid):
    """float64 torch reference of the same field (rid scalar or tensor broadcast against vid)."""
    M = 0xFFFFFFFF
    rid = torch.as_tensor(rid, device=vid.device).long() & M
    vid = vid.long() & M
    x = _fmix_t((rid * 0x9E3779B1) & M)
    x = _fmix_t(x ^ ((vid * 0x7FEB352D + 0x68E31DA4) & M))
    x = _fmix_t((x + rid) & M)
    u = ((x >> 9).double() + 0.5) / 8388608.0
    return -torch.log(-torch.log(u))
