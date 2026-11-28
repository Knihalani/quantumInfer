# COPIED from gpu/exp_o3_latency (lane O3, round 6); ONE FIX by S27: decode_frag stacked the nibbles on dim 3 (kt = 2j + e,
# wrong weights for M > 64 rows and for checks) -> dim 4.  The CUDA kernel itself was correct.  Used by wcode.py.
"""C12 GEMM in CUDA (lane O3): tensor-core mma.m16n8k16 with the B operand (weights) decoded from the lossless
12-bit planes straight into mma fragments in registers (no shared memory for weights).  Planes are stored in
FRAGMENT ORDER so each lane loads its own 16-byte lo word + 8-byte code word per 64 columns per 8-row tile, with an
8-deep register prefetch ring (two 512-column X chunks in flight).  X (M <= 64 rows) is staged in shared memory per
512-column chunk and read with ldmatrix.  fp32 accumulate; outliers corrected exactly in the epilogue."""
import os

import torch

import c12

DEV = "cuda"
BF = torch.bfloat16

SRC = r"""
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>


__device__ __forceinline__ uint4 ldnc4(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint2 ldnc2(const uint2* p) {
  uint2 r;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}
__device__ __forceinline__ void dec(uint32_t lo, uint32_t c, uint32_t base4, uint32_t& b0, uint32_t& b1) {
  uint32_t t = (c & 0x07070707u) + base4;
  uint32_t s = (c & 0x08080808u) << 4;
  uint32_t h = t | s;
  asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(b0) : "r"(lo), "r"(h));
  asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(b1) : "r"(lo), "r"(h));
}
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int MT, int NTW, int NWARP, int PD>
__global__ void __launch_bounds__(NWARP * 32) c12k(const __nv_bfloat16* __restrict__ X, int M, int K, int sxm,
    const uint4* __restrict__ LOF, const uint2* __restrict__ COF, const uint8_t* __restrict__ BASEF,
    const int* __restrict__ ROFF, const int* __restrict__ RCNT, const int* __restrict__ OK,
    const float* __restrict__ OA, const float* __restrict__ OB, int maxc,
    __nv_bfloat16* __restrict__ Y, int N, int sym, const __nv_bfloat16* __restrict__ RES, int srm,
    float* __restrict__ WS, int* __restrict__ CNT, int dbg) {
  // dbg (timing only): 1 skip mma, 2 skip decode, 4 skip X staging + its barriers, 8 skip outliers, 16 skip split-K fixup
  constexpr int KC = PD * 64;
  constexpr int XS = KC + 8;
  extern __shared__ __align__(16) __nv_bfloat16 xs[];  // [2][MT*16][XS]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, cq = lane & 3;
  const int jt0 = (blockIdx.x * NWARP + warp) * NTW;
  const int NKB = K >> 6, NG = K >> 7;
  const int S = gridDim.y, Ks = K / S, kbeg = blockIdx.y * Ks, kb_end = (kbeg + Ks) >> 6;
  float acc[MT][NTW][4];
#pragma unroll
  for (int a = 0; a < MT; a++)
#pragma unroll
    for (int b = 0; b < NTW; b++)
#pragma unroll
      for (int c = 0; c < 4; c++) acc[a][b][c] = 0.f;
  uint4 L[PD][NTW];
  uint2 C[PD][NTW];
  uint32_t Bq[PD][NTW];
#pragma unroll
  for (int s = 0; s < PD; s++)
#pragma unroll
    for (int nt = 0; nt < NTW; nt++) {
      const int kb = (kbeg >> 6) + s;
      size_t idx = ((size_t)(jt0 + nt) * NKB + kb) * 32 + lane;
      L[s][nt] = ldnc4(LOF + idx);
      C[s][nt] = ldnc2(COF + idx);
      Bq[s][nt] = BASEF[((size_t)(jt0 + nt) * NG + (kb >> 1)) * 8 + g];
    }
  // X staging: double-buffered cp.async (zero-fill rows >= M)
  const int XBUF = MT * 16 * XS;
  auto stage = [&](int kc, int buf) {
    for (int i = threadIdx.x; i < MT * 16 * (KC / 8); i += NWARP * 32) {
      int r = i / (KC / 8), c8 = (i % (KC / 8)) * 8;
      int rr = r < M ? r : 0;
      const void* src = X + (size_t)rr * sxm + kc + c8;
      uint32_t dst = (uint32_t)__cvta_generic_to_shared(xs + buf * XBUF + r * XS + c8);
      int nb = r < M ? 16 : 0;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(nb));
    }
    asm volatile("cp.async.commit_group;");
  };
  if (!(dbg & 4)) stage(kbeg, 0);
  int buf = 0;
  for (int kc = kbeg; kc < kbeg + Ks; kc += KC, buf ^= 1) {
    if (!(dbg & 4)) {
      asm volatile("cp.async.wait_group 0;");
      __syncthreads();
      if (kc + KC < kbeg + Ks) stage(kc + KC, buf ^ 1);
    }
    const __nv_bfloat16* xb = xs + buf * XBUF;
#pragma unroll
    for (int s = 0; s < PD; s++) {
      const int kb = (kc >> 6) + s;
      uint4 lw[NTW];
      uint2 cw[NTW];
      uint32_t base4[NTW];
#pragma unroll
      for (int nt = 0; nt < NTW; nt++) {
        lw[nt] = L[s % PD][nt];
        cw[nt] = C[s % PD][nt];
        base4[nt] = Bq[s % PD][nt] * 0x01010101u;
        if (kb + PD < kb_end) {
          size_t idx = ((size_t)(jt0 + nt) * NKB + kb + PD) * 32 + lane;
          L[s % PD][nt] = ldnc4(LOF + idx);
          C[s % PD][nt] = ldnc2(COF + idx);
          Bq[s % PD][nt] = BASEF[((size_t)(jt0 + nt) * NG + ((kb + PD) >> 1)) * 8 + g];
        }
      }
#pragma unroll
      for (int kt = 0; kt < 4; kt++) {
        uint32_t a[MT][4];
        const int kcol = s * 64 + kt * 16;
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
          const __nv_bfloat16* p = xb + (mt * 16 + (lane & 15)) * XS + kcol + (lane >> 4) * 8;
          uint32_t sa = (uint32_t)__cvta_generic_to_shared(p);
          asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                       : "=r"(a[mt][0]), "=r"(a[mt][1]), "=r"(a[mt][2]), "=r"(a[mt][3]) : "r"(sa));
        }
#pragma unroll
        for (int nt = 0; nt < NTW; nt++) {
          uint32_t lo = (kt == 0) ? lw[nt].x : (kt == 1) ? lw[nt].y : (kt == 2) ? lw[nt].z : lw[nt].w;
          uint32_t cwrd = (kt < 2) ? cw[nt].x : cw[nt].y;
          uint32_t c = ((kt & 1) ? (cwrd >> 4) : cwrd) & 0x0F0F0F0Fu;
          uint32_t b0, b1;
          if (dbg & 2) { b0 = lo; b1 = c ^ base4[nt]; } else dec(lo, c, base4[nt], b0, b1);
          if (dbg & 1) { acc[0][nt][0] += __uint_as_float(b0 & 0x3F000000u) + __uint_as_float(b1 & 0x3F000000u) + __uint_as_float(a[0][0] & 0x3F000000u); }
          else {
#pragma unroll
          for (int mt = 0; mt < MT; mt++) mma(acc[mt][nt], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b0, b1);
          }
        }
      }
    }
    if (!(dbg & 4)) __syncthreads();
  }
  if (S > 1 && !(dbg & 16)) {  // serial split-K: partials to workspace, the last CTA of this n-group reduces in fixed order
    const int MP = MT * 16;
#pragma unroll
    for (int nt = 0; nt < NTW; nt++)
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int m = mt * 16 + g + 8 * h, n = (jt0 + nt) * 8 + 2 * cq;
          float2 v = make_float2(acc[mt][nt][2 * h], acc[mt][nt][2 * h + 1]);
          __stcg(reinterpret_cast<float2*>(WS + ((size_t)blockIdx.y * MP + m) * N + n), v);
        }
    __threadfence();
    __syncthreads();
    __shared__ int s_last;
    if (threadIdx.x == 0) s_last = (atomicAdd(CNT + blockIdx.x, 1) == S - 1);
    __syncthreads();
    if (!s_last) return;
    __threadfence();
#pragma unroll
    for (int nt = 0; nt < NTW; nt++)
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int m = mt * 16 + g + 8 * h, n = (jt0 + nt) * 8 + 2 * cq;
          float a0 = 0.f, a1 = 0.f;
          for (int ss = 0; ss < S; ss++) {
            float2 v = __ldcg(reinterpret_cast<const float2*>(WS + ((size_t)ss * MP + m) * N + n));
            a0 += v.x;
            a1 += v.y;
          }
          acc[mt][nt][2 * h] = a0;
          acc[mt][nt][2 * h + 1] = a1;
        }
    if (threadIdx.x == 0) CNT[blockIdx.x] = 0;
  }
  // epilogue: thread holds C[g][2cq..2cq+1] and C[g+8][2cq..] of each (mt, nt) tile
#pragma unroll
  for (int nt = 0; nt < NTW; nt++) {
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int n = (jt0 + nt) * 8 + 2 * cq + j;
      const int ro = ROFF[n], rc = (dbg & 8) ? 0 : RCNT[n];
      for (int o = 0; o < rc; o++) {
        const int k = OK[ro + o];
        const float fa = OA[ro + o], fb = OB[ro + o];
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
#pragma unroll
          for (int h = 0; h < 2; h++) {
            const int m = mt * 16 + g + 8 * h;
            if (m < M) {
              float xv = __bfloat162float(X[(size_t)m * sxm + k]);
              acc[mt][nt][2 * h + j] += xv * fa;
              acc[mt][nt][2 * h + j] += xv * fb;
            }
          }
        }
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int m = mt * 16 + g + 8 * h;
        const int n = (jt0 + nt) * 8 + 2 * cq;
        if (m < M) {
          float v0 = acc[mt][nt][2 * h], v1 = acc[mt][nt][2 * h + 1];
          if (RES != nullptr) {
            __nv_bfloat162 r = *reinterpret_cast<const __nv_bfloat162*>(RES + (size_t)m * srm + n);
            v0 += __bfloat162float(r.x);
            v1 += __bfloat162float(r.y);
          }
          *reinterpret_cast<__nv_bfloat162*>(Y + (size_t)m * sym + n) = __floats2bfloat162_rn(v0, v1);
        }
      }
    }
  }
}

template <int MT, int NTW, int NWARP, int PD>
void launch(torch::Tensor x, torch::Tensor lof, torch::Tensor cof, torch::Tensor basef, torch::Tensor roff,
            torch::Tensor rcnt, torch::Tensor ok, torch::Tensor oa, torch::Tensor ob, int maxc, torch::Tensor y,
            int N, torch::Tensor res, bool hasres, int S, torch::Tensor ws, torch::Tensor cnt, int dbg) {
  int M = x.size(0), K = x.size(1);
  int smem = 2 * MT * 16 * (PD * 64 + 8) * 2;
  auto kern = c12k<MT, NTW, NWARP, PD>;
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 140 * 1024); set = true; }
  dim3 grid(N / (8 * NWARP * NTW), S);
  kern<<<grid, NWARP * 32, smem, c10::cuda::getCurrentCUDAStream()>>>(
      (const __nv_bfloat16*)x.data_ptr(), M, K, x.stride(0), (const uint4*)lof.data_ptr(), (const uint2*)cof.data_ptr(),
      (const uint8_t*)basef.data_ptr(), roff.data_ptr<int>(), rcnt.data_ptr<int>(), ok.data_ptr<int>(),
      oa.data_ptr<float>(), ob.data_ptr<float>(), maxc, (__nv_bfloat16*)y.data_ptr(), N, y.stride(0),
      hasres ? (const __nv_bfloat16*)res.data_ptr() : nullptr, hasres ? res.stride(0) : 0,
      ws.data_ptr<float>(), cnt.data_ptr<int>(), dbg);
}


// ------------------------------------------------------------------------------------------------------------------
// c12p: the small-M (<= 16 rows) kernel for plain decoding.  Weight fragments stream through a DEEP per-warp smem ring
// filled by cp.async (each lane copies only its own fragment bytes, so the ring needs no __syncthreads), X fragments
// come straight from global/L1 (X is a few KB), so the main loop has no CTA-wide barrier at all.  Many CTAs per SM
// x DS k-blocks in flight keep the memory system full on every projection (the register ring of c12k could not).
template <int NTW, int NWARP, int DS>
__global__ void __launch_bounds__(NWARP * 32) c12p_k(const __nv_bfloat16* __restrict__ X, int M, int K, int sxm,
    const uint4* __restrict__ LOF, const uint2* __restrict__ COF, const uint8_t* __restrict__ BASEF,
    const int* __restrict__ ROFF, const int* __restrict__ RCNT, const int* __restrict__ OK,
    const float* __restrict__ OA, const float* __restrict__ OB,
    __nv_bfloat16* __restrict__ Y, int N, int sym, float* __restrict__ WS, int* __restrict__ CNT) {
  extern __shared__ __align__(16) uint8_t ring_raw[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, cq = lane & 3;
  const int jt0 = (blockIdx.x * NWARP + warp) * NTW;
  const int NKB = K >> 6, NG = K >> 7;
  const int S = gridDim.y, Ks = K / S, kb0 = (blockIdx.y * Ks) >> 6, nkb = Ks >> 6;
  constexpr int SLOTB = (NTW * 32 * 24 + NTW * 8 + 15) / 16 * 16;  // per warp per k-block: lo 16 B + code 8 B per lane per nt + bases (16 B aligned)
  uint8_t* ring = ring_raw + warp * DS * SLOTB;
  float acc[NTW][4];
#pragma unroll
  for (int b = 0; b < NTW; b++)
#pragma unroll
    for (int c = 0; c < 4; c++) acc[b][c] = 0.f;
  auto issue = [&](int i) {  // local k-block i -> slot i % DS
    if (i < nkb) {
      const int kb = kb0 + i;
      uint8_t* sl = ring + (i % DS) * SLOTB;
#pragma unroll
      for (int nt = 0; nt < NTW; nt++) {
        const size_t idx = ((size_t)(jt0 + nt) * NKB + kb) * 32 + lane;
        uint32_t d1 = (uint32_t)__cvta_generic_to_shared(sl + (nt * 32 + lane) * 16);
        uint32_t d2 = (uint32_t)__cvta_generic_to_shared(sl + NTW * 512 + (nt * 32 + lane) * 8);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d1), "l"(LOF + idx));
        if ((lane & 1) == 0) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d2), "l"(COF + idx));
        if (lane < 2) {
          uint32_t d3 = (uint32_t)__cvta_generic_to_shared(sl + NTW * 768 + nt * 8 + lane * 4);
          asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(d3),
                       "l"(BASEF + ((size_t)(jt0 + nt) * NG + (kb >> 1)) * 8 + lane * 4));
        }
      }
    }
    asm volatile("cp.async.commit_group;");
  };
#pragma unroll
  for (int i = 0; i < DS - 1; i++) issue(i);
  // A fragments (rows g and g + 8 of the 16-row tile; rows >= M are zero) for k-block i, k-tile kt
  const bool r0ok = g < M, r1ok = g + 8 < M;
  const __nv_bfloat16* x0 = X + (size_t)(r0ok ? g : 0) * sxm;
  const __nv_bfloat16* x1 = X + (size_t)(r1ok ? g + 8 : 0) * sxm;
  uint32_t an[4][4];
  auto lda = [&](int i) {
    const int kbase = (kb0 + i) * 64 + 2 * cq;
#pragma unroll
    for (int kt = 0; kt < 4; kt++) {
      const int k = kbase + kt * 16;
      an[kt][0] = r0ok ? __ldg(reinterpret_cast<const uint32_t*>(x0 + k)) : 0u;
      an[kt][1] = r1ok ? __ldg(reinterpret_cast<const uint32_t*>(x1 + k)) : 0u;
      an[kt][2] = r0ok ? __ldg(reinterpret_cast<const uint32_t*>(x0 + k + 8)) : 0u;
      an[kt][3] = r1ok ? __ldg(reinterpret_cast<const uint32_t*>(x1 + k + 8)) : 0u;
    }
  };
  lda(0);
  for (int i = 0; i < nkb; i++) {
    uint32_t a[4][4];
#pragma unroll
    for (int kt = 0; kt < 4; kt++)
#pragma unroll
      for (int q = 0; q < 4; q++) a[kt][q] = an[kt][q];
    if (i + 1 < nkb) lda(i + 1);
    asm volatile("cp.async.wait_group %0;" ::"n"(DS - 2) : "memory");
    __syncwarp();
    const uint8_t* sl = ring + (i % DS) * SLOTB;
    uint4 lw[NTW];
    uint2 cw[NTW];
    uint32_t base4[NTW];
#pragma unroll
    for (int nt = 0; nt < NTW; nt++) {
      lw[nt] = *reinterpret_cast<const uint4*>(sl + (nt * 32 + lane) * 16);
      cw[nt] = *reinterpret_cast<const uint2*>(sl + NTW * 512 + (nt * 32 + lane) * 8);
      base4[nt] = (uint32_t)sl[NTW * 768 + nt * 8 + g] * 0x01010101u;
    }
    __syncwarp();
    issue(i + DS - 1);  // refills slot (i - 1) % DS, already consumed by every lane of this warp
#pragma unroll
    for (int kt = 0; kt < 4; kt++)
#pragma unroll
      for (int nt = 0; nt < NTW; nt++) {
        uint32_t lo = (kt == 0) ? lw[nt].x : (kt == 1) ? lw[nt].y : (kt == 2) ? lw[nt].z : lw[nt].w;
        uint32_t cwrd = (kt < 2) ? cw[nt].x : cw[nt].y;
        uint32_t c = ((kt & 1) ? (cwrd >> 4) : cwrd) & 0x0F0F0F0Fu;
        uint32_t b0, b1;
        dec(lo, c, base4[nt], b0, b1);
        mma(acc[nt], a[kt][0], a[kt][1], a[kt][2], a[kt][3], b0, b1);
      }
  }
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  if (S > 1) {
#pragma unroll
    for (int nt = 0; nt < NTW; nt++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int m = g + 8 * h, n = (jt0 + nt) * 8 + 2 * cq;
        __stcg(reinterpret_cast<float2*>(WS + ((size_t)blockIdx.y * 16 + m) * N + n),
               make_float2(acc[nt][2 * h], acc[nt][2 * h + 1]));
      }
    __threadfence();
    __syncthreads();
    __shared__ int s_last;
    if (threadIdx.x == 0) s_last = (atomicAdd(CNT + blockIdx.x, 1) == S - 1);
    __syncthreads();
    if (!s_last) return;
    __threadfence();
#pragma unroll
    for (int nt = 0; nt < NTW; nt++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int m = g + 8 * h, n = (jt0 + nt) * 8 + 2 * cq;
        float a0 = 0.f, a1 = 0.f;
        for (int ss = 0; ss < S; ss++) {
          float2 v = __ldcg(reinterpret_cast<const float2*>(WS + ((size_t)ss * 16 + m) * N + n));
          a0 += v.x;
          a1 += v.y;
        }
        acc[nt][2 * h] = a0;
        acc[nt][2 * h + 1] = a1;
      }
    if (threadIdx.x == 0) CNT[blockIdx.x] = 0;
  }
#pragma unroll
  for (int nt = 0; nt < NTW; nt++) {
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int n = (jt0 + nt) * 8 + 2 * cq + j;
      const int ro = ROFF[n], rc = RCNT[n];
      for (int o = 0; o < rc; o++) {
        const int k = OK[ro + o];
        const float fa = OA[ro + o], fb = OB[ro + o];
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int m = g + 8 * h;
          if (m < M) {
            float xv = __bfloat162float(X[(size_t)m * sxm + k]);
            acc[nt][2 * h + j] += xv * fa;
            acc[nt][2 * h + j] += xv * fb;
          }
        }
      }
    }
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int m = g + 8 * h, n = (jt0 + nt) * 8 + 2 * cq;
      if (m < M)
        *reinterpret_cast<__nv_bfloat162*>(Y + (size_t)m * sym + n) =
            __floats2bfloat162_rn(acc[nt][2 * h], acc[nt][2 * h + 1]);
    }
  }
}

template <int NTW, int NWARP, int DS, int MTP>
__global__ void __launch_bounds__(NWARP * 32) c12q_k(const __nv_bfloat16* __restrict__ X, int M, int K, int sxm,
    const uint4* __restrict__ LOF, const uint2* __restrict__ COF, const uint8_t* __restrict__ BASEF,
    const int* __restrict__ ROFF, const int* __restrict__ RCNT, const int* __restrict__ OK,
    const float* __restrict__ OA, const float* __restrict__ OB,
    __nv_bfloat16* __restrict__ Y, int N, int sym, float* __restrict__ WS, int* __restrict__ CNT) {
  extern __shared__ __align__(16) uint8_t ring_raw[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, cq = lane & 3;
  const int jt0 = (blockIdx.x * NWARP + warp) * NTW;
  const int NKB = K >> 6, NG = K >> 7;
  const int S = gridDim.y, Ks = K / S, kb0 = (blockIdx.y * Ks) >> 6, nkb = Ks >> 6;
  constexpr int SLOTB = (NTW * 32 * 24 + NTW * 8 + 15) / 16 * 16;  // per warp per k-block: lo 16 B + code 8 B per lane per nt + bases (16 B aligned)
  uint8_t* ring = ring_raw + warp * DS * SLOTB;
  float acc[MTP][NTW][4];
#pragma unroll
  for (int a_ = 0; a_ < MTP; a_++)
#pragma unroll
    for (int b = 0; b < NTW; b++)
#pragma unroll
      for (int c = 0; c < 4; c++) acc[a_][b][c] = 0.f;
  auto issue = [&](int i) {  // local k-block i -> slot i % DS
    if (i < nkb) {
      const int kb = kb0 + i;
      uint8_t* sl = ring + (i % DS) * SLOTB;
#pragma unroll
      for (int nt = 0; nt < NTW; nt++) {
        const size_t idx = ((size_t)(jt0 + nt) * NKB + kb) * 32 + lane;
        uint32_t d1 = (uint32_t)__cvta_generic_to_shared(sl + (nt * 32 + lane) * 16);
        uint32_t d2 = (uint32_t)__cvta_generic_to_shared(sl + NTW * 512 + (nt * 32 + lane) * 8);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d1), "l"(LOF + idx));
        if ((lane & 1) == 0) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d2), "l"(COF + idx));
        if (lane < 2) {
          uint32_t d3 = (uint32_t)__cvta_generic_to_shared(sl + NTW * 768 + nt * 8 + lane * 4);
          asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(d3),
                       "l"(BASEF + ((size_t)(jt0 + nt) * NG + (kb >> 1)) * 8 + lane * 4));
        }
      }
    }
    asm volatile("cp.async.commit_group;");
  };
#pragma unroll
  for (int i = 0; i < DS - 1; i++) issue(i);
  // A fragments (rows g and g + 8 of the 16-row tile; rows >= M are zero) for k-block i, k-tile kt
  bool rok[MTP][2];
  const __nv_bfloat16* xr[MTP][2];
#pragma unroll
  for (int mt = 0; mt < MTP; mt++)
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int r = mt * 16 + g + 8 * h;
      rok[mt][h] = r < M;
      xr[mt][h] = X + (size_t)(r < M ? r : 0) * sxm;
    }
  for (int i = 0; i < nkb; i++) {
    asm volatile("cp.async.wait_group %0;" ::"n"(DS - 2) : "memory");
    __syncwarp();
    const uint8_t* sl = ring + (i % DS) * SLOTB;
    const int kbase = (kb0 + i) * 64 + 2 * cq;
    uint32_t a[4][MTP][4];
#pragma unroll
    for (int kt = 0; kt < 4; kt++)
#pragma unroll
      for (int mt = 0; mt < MTP; mt++) {
        const int k = kbase + kt * 16;
        a[kt][mt][0] = rok[mt][0] ? __ldg(reinterpret_cast<const uint32_t*>(xr[mt][0] + k)) : 0u;
        a[kt][mt][1] = rok[mt][1] ? __ldg(reinterpret_cast<const uint32_t*>(xr[mt][1] + k)) : 0u;
        a[kt][mt][2] = rok[mt][0] ? __ldg(reinterpret_cast<const uint32_t*>(xr[mt][0] + k + 8)) : 0u;
        a[kt][mt][3] = rok[mt][1] ? __ldg(reinterpret_cast<const uint32_t*>(xr[mt][1] + k + 8)) : 0u;
      }
    uint4 lw[NTW];
    uint2 cw[NTW];
    uint32_t base4[NTW];
#pragma unroll
    for (int nt = 0; nt < NTW; nt++) {
      lw[nt] = *reinterpret_cast<const uint4*>(sl + (nt * 32 + lane) * 16);
      cw[nt] = *reinterpret_cast<const uint2*>(sl + NTW * 512 + (nt * 32 + lane) * 8);
      base4[nt] = (uint32_t)sl[NTW * 768 + nt * 8 + g] * 0x01010101u;
    }
    __syncwarp();
    issue(i + DS - 1);  // refills slot (i - 1) % DS, already consumed by every lane of this warp
#pragma unroll
    for (int kt = 0; kt < 4; kt++)
#pragma unroll
      for (int nt = 0; nt < NTW; nt++) {
        uint32_t lo = (kt == 0) ? lw[nt].x : (kt == 1) ? lw[nt].y : (kt == 2) ? lw[nt].z : lw[nt].w;
        uint32_t cwrd = (kt < 2) ? cw[nt].x : cw[nt].y;
        uint32_t c = ((kt & 1) ? (cwrd >> 4) : cwrd) & 0x0F0F0F0Fu;
        uint32_t b0, b1;
        dec(lo, c, base4[nt], b0, b1);
#pragma unroll
        for (int mt = 0; mt < MTP; mt++) mma(acc[mt][nt], a[kt][mt][0], a[kt][mt][1], a[kt][mt][2], a[kt][mt][3], b0, b1);
      }
  }
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  if (S > 1) {
#pragma unroll
    for (int mt = 0; mt < MTP; mt++)
#pragma unroll
    for (int nt = 0; nt < NTW; nt++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int m = mt * 16 + g + 8 * h, n = (jt0 + nt) * 8 + 2 * cq;
        __stcg(reinterpret_cast<float2*>(WS + ((size_t)blockIdx.y * 16 * MTP + m) * N + n),
               make_float2(acc[mt][nt][2 * h], acc[mt][nt][2 * h + 1]));
      }
    __threadfence();
    __syncthreads();
    __shared__ int s_last;
    if (threadIdx.x == 0) s_last = (atomicAdd(CNT + blockIdx.x, 1) == S - 1);
    __syncthreads();
    if (!s_last) return;
    __threadfence();
#pragma unroll
    for (int mt = 0; mt < MTP; mt++)
#pragma unroll
    for (int nt = 0; nt < NTW; nt++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int m = mt * 16 + g + 8 * h, n = (jt0 + nt) * 8 + 2 * cq;
        float a0 = 0.f, a1 = 0.f;
        for (int ss = 0; ss < S; ss++) {
          float2 v = __ldcg(reinterpret_cast<const float2*>(WS + ((size_t)ss * 16 * MTP + m) * N + n));
          a0 += v.x;
          a1 += v.y;
        }
        acc[mt][nt][2 * h] = a0;
        acc[mt][nt][2 * h + 1] = a1;
      }
    if (threadIdx.x == 0) CNT[blockIdx.x] = 0;
  }
#pragma unroll
  for (int nt = 0; nt < NTW; nt++) {
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int n = (jt0 + nt) * 8 + 2 * cq + j;
      const int ro = ROFF[n], rc = RCNT[n];
      for (int o = 0; o < rc; o++) {
        const int k = OK[ro + o];
        const float fa = OA[ro + o], fb = OB[ro + o];
#pragma unroll
        for (int mt = 0; mt < MTP; mt++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int m = mt * 16 + g + 8 * h;
          if (m < M) {
            float xv = __bfloat162float(X[(size_t)m * sxm + k]);
            acc[mt][nt][2 * h + j] += xv * fa;
            acc[mt][nt][2 * h + j] += xv * fb;
          }
        }
      }
    }
#pragma unroll
    for (int mt = 0; mt < MTP; mt++)
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int m = mt * 16 + g + 8 * h, n = (jt0 + nt) * 8 + 2 * cq;
      if (m < M)
        *reinterpret_cast<__nv_bfloat162*>(Y + (size_t)m * sym + n) =
            __floats2bfloat162_rn(acc[mt][nt][2 * h], acc[mt][nt][2 * h + 1]);
    }
  }
}

template <int NTW, int NWARP, int DS, int MTP>
void launchq(torch::Tensor x, torch::Tensor lof, torch::Tensor cof, torch::Tensor basef, torch::Tensor roff,
             torch::Tensor rcnt, torch::Tensor ok, torch::Tensor oa, torch::Tensor ob, torch::Tensor y, int N, int S,
             torch::Tensor ws, torch::Tensor cnt) {
  int M = x.size(0), K = x.size(1);
  int smem = NWARP * DS * ((NTW * 32 * 24 + NTW * 8 + 15) / 16 * 16);
  auto kern = c12q_k<NTW, NWARP, DS, MTP>;
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); set = true; }
  dim3 grid(N / (8 * NWARP * NTW), S);
  kern<<<grid, NWARP * 32, smem, c10::cuda::getCurrentCUDAStream()>>>(
      (const __nv_bfloat16*)x.data_ptr(), M, K, x.stride(0), (const uint4*)lof.data_ptr(), (const uint2*)cof.data_ptr(),
      (const uint8_t*)basef.data_ptr(), roff.data_ptr<int>(), rcnt.data_ptr<int>(), ok.data_ptr<int>(),
      oa.data_ptr<float>(), ob.data_ptr<float>(), (__nv_bfloat16*)y.data_ptr(), N, y.stride(0),
      ws.data_ptr<float>(), cnt.data_ptr<int>());
}

template <int NTW, int NWARP, int DS>
void launchp(torch::Tensor x, torch::Tensor lof, torch::Tensor cof, torch::Tensor basef, torch::Tensor roff,
             torch::Tensor rcnt, torch::Tensor ok, torch::Tensor oa, torch::Tensor ob, torch::Tensor y, int N, int S,
             torch::Tensor ws, torch::Tensor cnt) {
  int M = x.size(0), K = x.size(1);
  int smem = NWARP * DS * ((NTW * 32 * 24 + NTW * 8 + 15) / 16 * 16);
  auto kern = c12p_k<NTW, NWARP, DS>;
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); set = true; }
  dim3 grid(N / (8 * NWARP * NTW), S);
  kern<<<grid, NWARP * 32, smem, c10::cuda::getCurrentCUDAStream()>>>(
      (const __nv_bfloat16*)x.data_ptr(), M, K, x.stride(0), (const uint4*)lof.data_ptr(), (const uint2*)cof.data_ptr(),
      (const uint8_t*)basef.data_ptr(), roff.data_ptr<int>(), rcnt.data_ptr<int>(), ok.data_ptr<int>(),
      oa.data_ptr<float>(), ob.data_ptr<float>(), (__nv_bfloat16*)y.data_ptr(), N, y.stride(0),
      ws.data_ptr<float>(), cnt.data_ptr<int>());
}


// ------------------------------------------------------------------------------------------------------------------
// c12s: INTRA-CTA split-K.  A CTA of NG x KW warps covers NG*NTW n-tiles; the KW warps of an n-group each stream a
// contiguous K slice (register prefetch ring as in c12k), X for all slices is staged per round, and the KW partial
// accumulators are reduced in shared memory at the end -- no global split-K workspace / counters / fix-up kernel tail.
template <int MT, int NTW, int KW, int NG, int PD>
__global__ void __launch_bounds__(KW * NG * 32) c12s_k(const __nv_bfloat16* __restrict__ X, int M, int K, int sxm,
    const uint4* __restrict__ LOF, const uint2* __restrict__ COF, const uint8_t* __restrict__ BASEF,
    const int* __restrict__ ROFF, const int* __restrict__ RCNT, const int* __restrict__ OK,
    const float* __restrict__ OA, const float* __restrict__ OB,
    __nv_bfloat16* __restrict__ Y, int N, int sym) {
  constexpr int KC = PD * 64;          // columns per slice per round
  constexpr int XS = KC + 8;
  constexpr int XB = MT * 16 * XS;     // elements per (buffer, slice)
  extern __shared__ __align__(16) __nv_bfloat16 xs[];  // [2][KW][MT*16][XS], reused for the reduction
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int ng = warp / KW, kw = warp % KW;
  const int g = lane >> 2, cq = lane & 3;
  const int jt0 = (blockIdx.x * NG + ng) * NTW;
  const int NKB = K >> 6, NG8 = K >> 7;
  const int Kw = K / KW, kbeg = kw * Kw, kb_end = (kbeg + Kw) >> 6;
  float acc[MT][NTW][4];
#pragma unroll
  for (int a = 0; a < MT; a++)
#pragma unroll
    for (int b = 0; b < NTW; b++)
#pragma unroll
      for (int c = 0; c < 4; c++) acc[a][b][c] = 0.f;
  uint4 L[PD][NTW];
  uint2 C[PD][NTW];
  uint32_t Bq[PD][NTW];
#pragma unroll
  for (int s = 0; s < PD; s++)
#pragma unroll
    for (int nt = 0; nt < NTW; nt++) {
      const int kb = (kbeg >> 6) + s;
      size_t idx = ((size_t)(jt0 + nt) * NKB + kb) * 32 + lane;
      L[s][nt] = ldnc4(LOF + idx);
      C[s][nt] = ldnc2(COF + idx);
      Bq[s][nt] = BASEF[((size_t)(jt0 + nt) * NG8 + (kb >> 1)) * 8 + g];
    }
  auto stage = [&](int r, int buf) {  // round r: X[:, slice_kw + r*KC .. +KC] for every slice kw
    for (int i = threadIdx.x; i < KW * MT * 16 * (KC / 8); i += KW * NG * 32) {
      const int sl = i / (MT * 16 * (KC / 8)), rem = i % (MT * 16 * (KC / 8));
      const int row = rem / (KC / 8), c8 = (rem % (KC / 8)) * 8;
      const int rr = row < M ? row : 0;
      const void* src = X + (size_t)rr * sxm + sl * Kw + r * KC + c8;
      uint32_t dst = (uint32_t)__cvta_generic_to_shared(xs + (buf * KW + sl) * XB + row * XS + c8);
      int nb = row < M ? 16 : 0;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(nb));
    }
    asm volatile("cp.async.commit_group;");
  };
  const int nr = Kw / KC;
  stage(0, 0);
  for (int r = 0; r < nr; r++) {
    const int buf = r & 1;
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    if (r + 1 < nr) stage(r + 1, buf ^ 1);
    const __nv_bfloat16* xb = xs + (buf * KW + kw) * XB;
    const int kc = kbeg + r * KC;
#pragma unroll
    for (int s = 0; s < PD; s++) {
      const int kb = (kc >> 6) + s;
      uint4 lw[NTW];
      uint2 cw[NTW];
      uint32_t base4[NTW];
#pragma unroll
      for (int nt = 0; nt < NTW; nt++) {
        lw[nt] = L[s][nt];
        cw[nt] = C[s][nt];
        base4[nt] = Bq[s][nt] * 0x01010101u;
        if (kb + PD < kb_end) {
          size_t idx = ((size_t)(jt0 + nt) * NKB + kb + PD) * 32 + lane;
          L[s][nt] = ldnc4(LOF + idx);
          C[s][nt] = ldnc2(COF + idx);
          Bq[s][nt] = BASEF[((size_t)(jt0 + nt) * NG8 + ((kb + PD) >> 1)) * 8 + g];
        }
      }
#pragma unroll
      for (int kt = 0; kt < 4; kt++) {
        uint32_t a[MT][4];
        const int kcol = s * 64 + kt * 16;
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
          const __nv_bfloat16* p = xb + (mt * 16 + (lane & 15)) * XS + kcol + (lane >> 4) * 8;
          uint32_t sa = (uint32_t)__cvta_generic_to_shared(p);
          asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
              : "=r"(a[mt][0]), "=r"(a[mt][1]), "=r"(a[mt][2]), "=r"(a[mt][3]) : "r"(sa));
        }
#pragma unroll
        for (int nt = 0; nt < NTW; nt++) {
          uint32_t lo = (kt == 0) ? lw[nt].x : (kt == 1) ? lw[nt].y : (kt == 2) ? lw[nt].z : lw[nt].w;
          uint32_t cwrd = (kt < 2) ? cw[nt].x : cw[nt].y;
          uint32_t c = ((kt & 1) ? (cwrd >> 4) : cwrd) & 0x0F0F0F0Fu;
          uint32_t b0, b1;
          dec(lo, c, base4[nt], b0, b1);
#pragma unroll
          for (int mt = 0; mt < MT; mt++) mma(acc[mt][nt], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b0, b1);
        }
      }
    }
  }
  // intra-CTA reduction over the KW slices (fixed order kw = 0..KW-1 -> deterministic)
  __syncthreads();
  float* red = reinterpret_cast<float*>(xs);  // [NG][KW][MT][NTW][4][32]
  constexpr int PER = MT * NTW * 4 * 32;
#pragma unroll
  for (int mt = 0; mt < MT; mt++)
#pragma unroll
    for (int nt = 0; nt < NTW; nt++)
#pragma unroll
      for (int c = 0; c < 4; c++) red[((ng * KW + kw) * PER) + ((mt * NTW + nt) * 4 + c) * 32 + lane] = acc[mt][nt][c];
  __syncthreads();
  if (kw != 0) return;
#pragma unroll
  for (int mt = 0; mt < MT; mt++)
#pragma unroll
    for (int nt = 0; nt < NTW; nt++)
#pragma unroll
      for (int c = 0; c < 4; c++) {
        float v = 0.f;
#pragma unroll
        for (int q = 0; q < KW; q++) v += red[((ng * KW + q) * PER) + ((mt * NTW + nt) * 4 + c) * 32 + lane];
        acc[mt][nt][c] = v;
      }
#pragma unroll
  for (int nt = 0; nt < NTW; nt++) {
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int n = (jt0 + nt) * 8 + 2 * cq + j;
      const int ro = ROFF[n], rc = RCNT[n];
      for (int o = 0; o < rc; o++) {
        const int k = OK[ro + o];
        const float fa = OA[ro + o], fb = OB[ro + o];
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
          for (int h = 0; h < 2; h++) {
            const int m = mt * 16 + g + 8 * h;
            if (m < M) {
              float xv = __bfloat162float(X[(size_t)m * sxm + k]);
              acc[mt][nt][2 * h + j] += xv * fa;
              acc[mt][nt][2 * h + j] += xv * fb;
            }
          }
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int m = mt * 16 + g + 8 * h, n = (jt0 + nt) * 8 + 2 * cq;
        if (m < M)
          *reinterpret_cast<__nv_bfloat162*>(Y + (size_t)m * sym + n) =
              __floats2bfloat162_rn(acc[mt][nt][2 * h], acc[mt][nt][2 * h + 1]);
      }
  }
}

template <int MT, int NTW, int KW, int NG, int PD>
void launchs(torch::Tensor x, torch::Tensor lof, torch::Tensor cof, torch::Tensor basef, torch::Tensor roff,
             torch::Tensor rcnt, torch::Tensor ok, torch::Tensor oa, torch::Tensor ob, torch::Tensor y, int N) {
  int M = x.size(0), K = x.size(1);
  TORCH_CHECK(K % (KW * PD * 64) == 0, "c12s: K must split into KW slices of whole rounds");
  int smem_x = 2 * KW * MT * 16 * (PD * 64 + 8) * 2;
  int smem_r = NG * KW * MT * NTW * 4 * 32 * 4;
  int smem = smem_x > smem_r ? smem_x : smem_r;
  TORCH_CHECK(smem <= 200 * 1024, "c12s: shared memory too large for this config");
  auto kern = c12s_k<MT, NTW, KW, NG, PD>;
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024); set = true; }
  dim3 grid(N / (8 * NG * NTW));
  kern<<<grid, KW * NG * 32, smem, c10::cuda::getCurrentCUDAStream()>>>(
      (const __nv_bfloat16*)x.data_ptr(), M, K, x.stride(0), (const uint4*)lof.data_ptr(), (const uint2*)cof.data_ptr(),
      (const uint8_t*)basef.data_ptr(), roff.data_ptr<int>(), rcnt.data_ptr<int>(), ok.data_ptr<int>(),
      oa.data_ptr<float>(), ob.data_ptr<float>(), (__nv_bfloat16*)y.data_ptr(), N, y.stride(0));
}

torch::Tensor c12gemm(torch::Tensor x, torch::Tensor lof, torch::Tensor cof, torch::Tensor basef, torch::Tensor roff,
                      torch::Tensor rcnt, torch::Tensor ok, torch::Tensor oa, torch::Tensor ob, int64_t maxc, int64_t N,
                      int64_t ntw, c10::optional<torch::Tensor> res, int64_t S, torch::Tensor ws, torch::Tensor cnt) {
  int M = x.size(0);
  auto y = torch::empty({M, N}, x.options());
  int MT = (M + 15) / 16;
  bool hr = res.has_value();
  torch::Tensor r = hr ? res.value() : y;
  const int dbg = (int)(ntw / 100000);
  ntw = ntw % 100000;
#define L(mt, nw, w, pd) launch<mt, nw, w, pd>(x, lof, cof, basef, roff, rcnt, ok, oa, ob, (int)maxc, y, (int)N, r, hr, (int)S, ws, cnt, dbg)
#define LM(nw, w, pd) { if (MT == 1) L(1, nw, w, pd); else if (MT == 2) L(2, nw, w, pd); else if (MT == 3) L(3, nw, w, pd); else L(4, nw, w, pd); }
  if (ntw >= 5000) {  // c12s intra-CTA split-K: 5000 + 100 * kw_code + 10 * ng_code + pd_code (S must be 1)
    // kw_code: 0 -> KW=2, 1 -> 4, 2 -> 8;  ng_code: 0 -> NG=1, 1 -> 2, 2 -> 4;  pd_code: 0 -> PD=4, 1 -> PD=8
    int kc = (ntw / 100) % 10, gc = (ntw / 10) % 10, pc = ntw % 10;
    TORCH_CHECK(S == 1 && MT <= 2);
#define LS(mt, kw, ngp, pd) launchs<mt, 1, kw, ngp, pd>(x, lof, cof, basef, roff, rcnt, ok, oa, ob, y, (int)N)
#define LSM(kw, ngp, pd) { if (MT == 1) LS(1, kw, ngp, pd); else LS(2, kw, ngp, pd); }
#define LSG(kw, pd) { if (gc == 0) LSM(kw, 1, pd) else if (gc == 1) LSM(kw, 2, pd) else LSM(kw, 4, pd) }
    if (kc == 0) { if (pc) LSG(2, 8) else LSG(2, 4) }
    else if (kc == 1) { if (pc) LSG(4, 8) else LSG(4, 4) }
    else { if (pc) LSG(8, 8) else LSG(8, 4) }
    return y;
  }
  if (ntw >= 3000) {  // c12q (M <= 64, MTP = ceil(M/16) m16 tiles): 3000 + 100 * ds_code + 10 * (nwarp == 8) + ntw
    int nw = ntw % 10, w8 = (ntw / 10) % 10, dc = (ntw / 100) % 10;
    TORCH_CHECK(MT <= 4);
#define LQ(a, b, c) { if (MT == 1) launchq<a, b, c, 1>(x, lof, cof, basef, roff, rcnt, ok, oa, ob, y, (int)N, (int)S, ws, cnt); \
                      else if (MT == 2) launchq<a, b, c, 2>(x, lof, cof, basef, roff, rcnt, ok, oa, ob, y, (int)N, (int)S, ws, cnt); \
                      else if (MT == 3) launchq<a, b, c, 3>(x, lof, cof, basef, roff, rcnt, ok, oa, ob, y, (int)N, (int)S, ws, cnt); \
                      else launchq<a, b, c, 4>(x, lof, cof, basef, roff, rcnt, ok, oa, ob, y, (int)N, (int)S, ws, cnt); }
    if (w8) { if (nw == 2) LQ(2, 8, 8) else if (dc == 0) LQ(1, 8, 8) else LQ(1, 8, 16) }
    else    { if (nw == 2) LQ(2, 4, 8) else if (dc == 0) LQ(1, 4, 8) else LQ(1, 4, 16) }
    return y;
  }
  if (ntw >= 1000) {  // c12p (M <= 16): 1000 + 100 * ds_code + 10 * (nwarp == 8) + ntw;  ds_code 0: 8, 1: 16, 2: 24
    TORCH_CHECK(M <= 16, "c12p needs M <= 16");
    int nw = ntw % 10, w8 = (ntw / 10) % 10, dc = (ntw / 100) % 10;
#define LP(a, b, c) launchp<a, b, c>(x, lof, cof, basef, roff, rcnt, ok, oa, ob, y, (int)N, (int)S, ws, cnt)
    if (w8) { if (nw == 2) { if (dc == 0) LP(2, 8, 8); else LP(2, 8, 16); }
              else { if (dc == 0) LP(1, 8, 8); else if (dc == 1) LP(1, 8, 16); else LP(1, 8, 24); } }
    else    { if (nw == 2) { if (dc == 0) LP(2, 4, 8); else LP(2, 4, 16); }
              else { if (dc == 0) LP(1, 4, 8); else if (dc == 1) LP(1, 4, 16); else LP(1, 4, 24); } }
    return y;
  }
  // variant code: ntw + 10 * (nwarp == 8) + 100 * (pd == 4)
  int nw = ntw % 10, w8 = (ntw / 10) % 10, p4 = (ntw / 100) % 10;
  if (nw == 1 && !w8 && !p4) LM(1, 4, 8) else if (nw == 2 && !w8 && !p4) LM(2, 4, 8)
  else if (nw == 1 && w8 && !p4) LM(1, 8, 8) else if (nw == 2 && w8 && !p4) LM(2, 8, 8)
  else if (nw == 1 && !w8 && p4) LM(1, 4, 4) else if (nw == 2 && !w8 && p4) LM(2, 4, 4)
  else if (nw == 1 && w8 && p4) LM(1, 8, 4) else if (nw == 2 && w8 && p4) LM(2, 8, 4)
  else if (nw == 4 && !w8) LM(4, 4, 4) else LM(4, 8, 4)
  return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("c12gemm", &c12gemm); }
"""

_EXT = None
WS = None
CNT = None
SPLIT = {}  # (N, K, MT, ntw) -> S


def ext():
    global _EXT, WS, CNT
    if WS is None and torch.cuda.is_available():
        WS = torch.zeros(16 * 1024 * 1024, dtype=torch.float32, device=DEV)  # split-K partials (64 MB scratch)
        CNT = torch.zeros(16384, dtype=torch.int32, device=DEV)  # self-resetting tile counters
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline
        os.makedirs("/tmp/ext", exist_ok=True)
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"  # wgmma / setmaxnreg need sm_90a, not plain sm_90
        _EXT = load_inline("c12cu_ext", cpp_sources="", cuda_sources=SRC, functions=None, build_directory="/tmp/ext",
                           extra_cuda_cflags=["-O3", "-arch=sm_90a", "--use_fast_math", "-lineinfo", "-Xptxas=-v"],
                           verbose=os.environ.get("C12_VERBOSE") == "1")
    return _EXT


_IDX = {}


def frag_layout(C):
    """C12 planes (c12.encode) -> fragment-order planes for the CUDA kernel."""
    N, K = C["N"], C["K"]
    assert N % 8 == 0 and K % 512 == 0
    dev = C["lo"].device
    key = (N, K)
    lo = C["lo"]
    exv = C["ex"].view(N, K // 128, 64)
    code = torch.stack([exv & 15, exv >> 4], 2).reshape(N, K)  # (N, K) nibble per weight
    t = torch.arange(32, device=dev)
    g, cq = t // 4, t % 4
    kt = torch.arange(4, device=dev)
    i4 = torch.tensor([0, 1, 8, 9], device=dev)
    # k offset inside a 64-col block for (lane, kt, i): 16 kt + 2 cq + i4
    koff = (16 * kt[None, :, None] + 2 * cq[:, None, None] + i4[None, None, :])  # (32, 4, 4)
    nb, kb = N // 8, K // 64
    rows = (torch.arange(nb, device=dev)[:, None, None, None, None] * 8 + g[None, None, :, None, None])
    cols = (torch.arange(kb, device=dev)[None, :, None, None, None] * 64 + koff[None, None])
    rows = rows.expand(nb, kb, 32, 4, 4)
    cols = cols.expand(nb, kb, 32, 4, 4)
    lof = lo[rows, cols].reshape(nb, kb, 32, 16).contiguous()
    cd = code[rows, cols]  # (nb, kb, 32, kt, i)
    cof = (cd[:, :, :, 0::2, :] | (cd[:, :, :, 1::2, :] << 4)).to(torch.uint8).reshape(nb, kb, 32, 8).contiguous()
    basef = C["base"].view(nb, 8, K // 128).transpose(1, 2).contiguous()  # (nb, NG, 8)
    F = dict(lof=lof.view(-1), cof=cof.view(-1), basef=basef.view(-1), roff=C["roff"], rcnt=C["rcnt"], ok=C["ok"],
             oa=C["oa"], ob=C["ob"], maxc=C["maxc"], N=N, K=K, frag=True)
    return F


def encode_frag(w, rows=4096):
    """bf16 (N, K) -> fragment-order C12 (chunked over rows to bound temporaries)."""
    parts = []
    for i in range(0, w.shape[0], rows):
        parts.append(frag_layout(c12.encode(w[i:i + rows])))
    if len(parts) == 1:
        return parts[0]
    F = dict(N=w.shape[0], K=w.shape[1], frag=True)
    for k in ("lof", "cof", "basef", "rcnt"):
        F[k] = torch.cat([p[k] for p in parts]).contiguous()
    tot, ok, oa, ob, roff = 0, [], [], [], []
    for p in parts:
        n_o = int(p["rcnt"].sum())
        roff.append(p["roff"] + tot)
        ok.append(p["ok"][:n_o])
        oa.append(p["oa"][:n_o])
        ob.append(p["ob"][:n_o])
        tot += n_o
    F["roff"] = torch.cat(roff).to(torch.int32).contiguous()
    z = lambda dt: torch.zeros(1, dtype=dt, device=w.device)  # noqa: E731
    F["ok"] = torch.cat(ok).contiguous() if tot else z(torch.int32)
    F["oa"] = torch.cat(oa).contiguous() if tot else z(torch.float32)
    F["ob"] = torch.cat(ob).contiguous() if tot else z(torch.float32)
    F["maxc"] = int(F["rcnt"].max())
    return F


def nbytes(F):
    return sum(F[k].numel() * F[k].element_size() for k in ("lof", "cof", "basef", "roff", "rcnt", "ok", "oa", "ob"))


def pick_split(N, K, M, ntw):
    key = (N, K, 0 if M == 1 else (M + 15) // 16, ntw)
    if key in SPLIT:
        return SPLIT[key]
    if ntw >= 5000:
        return 1
    nwarp = 8 if (ntw // 10) % 10 else 4
    G = N // (8 * nwarp * (ntw % 10))
    best = 1
    for sp in (1, 2, 3, 4, 6, 8):
        if K % (512 * sp) == 0 and G * sp <= 1056:
            best = sp
        if G * sp >= 528:
            break
    return best


def mm(x, F, ntw=2, res=None, split=None):
    x = x.contiguous()
    e = ext()
    S = split or pick_split(F["N"], F["K"], x.shape[0], ntw)
    assert S * ((x.shape[0] + 15) // 16) * 16 * F["N"] <= WS.numel()
    return e.c12gemm(x, F["lof"], F["cof"], F["basef"], F["roff"], F["rcnt"], F["ok"], F["oa"], F["ob"],
                     F["maxc"], F["N"], ntw, res, S, WS, CNT)


@torch.library.custom_op("o3::c12cu", mutates_args=())
def c12cu_op(x: torch.Tensor, lof: torch.Tensor, cof: torch.Tensor, basef: torch.Tensor, roff: torch.Tensor,
             rcnt: torch.Tensor, ok: torch.Tensor, oa: torch.Tensor, ob: torch.Tensor, maxc: int, N: int,
             ntw: int) -> torch.Tensor:
    e = ext()
    S = pick_split(N, x.shape[1], x.shape[0], ntw)
    return e.c12gemm(x.contiguous(), lof, cof, basef, roff, rcnt, ok, oa, ob, maxc, N, ntw, None, S, WS, CNT)


@c12cu_op.register_fake
def _c12cu_fake(x, lof, cof, basef, roff, rcnt, ok, oa, ob, maxc, N, ntw):
    return x.new_empty(x.shape[0], N)


NTW = {}  # (N, K, MT) -> ntw


def lin(x, F):
    x2 = x.reshape(-1, x.shape[-1])
    M = x2.shape[0]
    if M > 64:
        return torch.nn.functional.linear(x, decode_frag(F))
    ntw = NTW.get((F["N"], F["K"], 0 if M == 1 else (M + 15) // 16), 2 if F["N"] % 64 == 0 else 1)
    y = c12cu_op(x2, F["lof"], F["cof"], F["basef"], F["roff"], F["rcnt"], F["ok"], F["oa"], F["ob"], F["maxc"],
                 F["N"], ntw)
    return y.view(*x.shape[:-1], F["N"])


def decode_frag(F):
    """Exact bf16 weights from fragment-order planes (prefill of long prompts, checks)."""
    N, K = F["N"], F["K"]
    dev = F["lof"].device
    t = torch.arange(32, device=dev)
    g, cq = t // 4, t % 4
    kt = torch.arange(4, device=dev)
    i4 = torch.tensor([0, 1, 8, 9], device=dev)
    koff = (16 * kt[None, :, None] + 2 * cq[:, None, None] + i4[None, None, :])
    nb, kb = N // 8, K // 64
    rows = (torch.arange(nb, device=dev)[:, None, None, None, None] * 8 + g[None, None, :, None, None])
    cols = (torch.arange(kb, device=dev)[None, :, None, None, None] * 64 + koff[None, None])
    rows = rows.expand(nb, kb, 32, 4, 4).reshape(-1)
    cols = cols.expand(nb, kb, 32, 4, 4).reshape(-1)
    lo = torch.empty(N, K, dtype=torch.int32, device=dev)
    lo[rows, cols] = F["lof"].view(-1).to(torch.int32)
    cw = F["cof"].view(nb, kb, 32, 2, 4).to(torch.int32)
    cd = torch.stack([cw & 15, cw >> 4], 4).reshape(nb, kb, 32, 4, 4)  # (e, j, i) -> (kt = 2e + j, i)  [S27 fix: was dim 3]
    code = torch.empty(N, K, dtype=torch.int32, device=dev)
    code[rows, cols] = cd.reshape(-1)
    base = F["basef"].view(nb, K // 128, 8).transpose(1, 2).reshape(N, K // 128).to(torch.int32)
    bb = base.repeat_interleave(128, 1)
    hi = ((code & 7) + bb) | ((code & 8) << 4)
    bits = (hi << 8) | lo
    w = (bits - ((bits >> 15) << 16)).to(torch.int16).view(BF).clone()
    if int(F["rcnt"].sum()) > 0:
        r = torch.repeat_interleave(torch.arange(N, device=dev), F["rcnt"].long())
        w[r, F["ok"].long()] = F["ob"].to(BF)
    return w


VARIANTS = (1, 2, 101, 102, 111, 104, 114, 5100, 5110, 5120, 5111, 5210)  # c12p/c12q never won (res_c12p8*.json)
TUNE_LOG = {}


def autotune(mats, Ms, reps=8):
    """mats: {name: [F, ...]} (fragment-order C12, all layers of one shape); picks (variant, split) per (N, K, MT) by
    timing the whole 36-layer stream in a CUDA graph (kernel-config tuning only; outputs are identical up to fp32
    accumulation order)."""
    import time
    ext()
    for nm, Fs in mats.items():
        N, K = Fs[0]["N"], Fs[0]["K"]
        for M in Ms:
            MT = (M + 15) // 16
            x = torch.randn(M, K, device=DEV, dtype=BF)
            ref = mm(x, Fs[0], ntw=1, split=1).float()  # known-good variant as the correctness reference
            tol = 4 * float(ref.abs().max()) * 2 ** -8 + 1e-3
            best = None
            for v in VARIANTS:
                if v >= 5000:
                    kwv, ngv, pdv = (2, 4, 8)[(v // 100) % 10], (1, 2, 4)[(v // 10) % 10], (4, 8)[v % 10]
                    if N % (8 * ngv) or MT > 2 or K % (kwv * pdv * 64):
                        continue
                else:
                    nwarp = 8 if (v // 10) % 10 else 4
                    if N % (8 * nwarp * (v % 10)):
                        continue
                    if 1000 <= v < 3000 and MT > 1:
                        continue
                for sp in (1, 2, 4, 8):
                    if K % (512 * sp) or sp * MT * 16 * N > WS.numel() or (v >= 5000 and sp > 1):
                        continue
                    fn = lambda: [mm(x, f, ntw=v, split=sp) for f in Fs]  # noqa: E731
                    try:
                        if float((mm(x, Fs[0], ntw=v, split=sp).float() - ref).abs().max()) > tol:
                            TUNE_LOG[f"{nm}_M{M}_v{v}_s{sp}_WRONG"] = True
                            continue
                        fn()
                        torch.cuda.synchronize()
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g):
                            fn()
                        g.replay()
                        torch.cuda.synchronize()
                        t = time.perf_counter()
                        for _ in range(reps):
                            g.replay()
                        torch.cuda.synchronize()
                        ms = (time.perf_counter() - t) / reps * 1e3
                        del g
                    except Exception:  # noqa
                        continue
                    if best is None or ms < best[0]:
                        best = (ms, v, sp)
            mk = 0 if M == 1 else MT  # plain decode (1 row) tuned separately from small trees
            NTW[(N, K, mk)] = best[1]
            SPLIT[(N, K, mk, best[1])] = best[2]
            TUNE_LOG[f"{nm}_M{M}"] = dict(ms=best[0], variant=best[1], split=best[2])
            print("autotune", nm, M, TUNE_LOG[f"{nm}_M{M}"], flush=True)
    return TUNE_LOG
