"""Lossless weight coding as a core feature (lanes R1 / O1 / O3): C12 = exact 12.06-bit code of bf16 weights read
directly by a tensor-core GEMM (c12cu.py, copied from exp_o3_latency).  Every GEMM output is an fp32 accumulation of
exact products with the TRUE bf16 weights (outliers corrected exactly in the epilogue), so it is lossless up to
accumulation order, like any change of GEMM kernel.  Model-agnostic: it walks every block's .weights() (attribute name
-> tensor) and the LM head, and swaps each eligible matrix (N % 8 == 0, K % 512 == 0) for a C12Weight.  Rows > 64
(prefill) decode to bf16 on the fly and use cuBLAS."""
import torch

import blocks as Bk


class C12Weight:
    def __init__(self, w):
        import c12cu
        self.F = c12cu.encode_frag(w)
        self.shape = tuple(w.shape)
        self.N, self.K = w.shape

    def lin(self, x):
        import c12cu
        return c12cu.lin(x, self.F)

    def nbytes(self):
        import c12cu
        return c12cu.nbytes(self.F)

    def decode(self):
        import c12cu
        return c12cu.decode_frag(self.F)

    def decode_rows(self, r0, r1, block=8192):
        """exact bf16 rows [r0, r1) (row-block decode through a sliced code, bounded temporaries)."""
        import c12cu
        out = []
        F = self.F
        K = self.K
        for a in range(r0, r1, block):
            b = min(a + block, r1)
            assert a % 8 == 0 and (b % 8 == 0 or b == self.N)
            nb0, nb1 = a // 8, b // 8
            per = (K // 64) * 32
            sub = dict(N=b - a, K=K, frag=True,
                       lof=F["lof"].view(-1, per * 16)[nb0:nb1].reshape(-1),
                       cof=F["cof"].view(-1, per * 8)[nb0:nb1].reshape(-1),
                       basef=F["basef"].view(-1, (K // 128) * 8)[nb0:nb1].reshape(-1),
                       rcnt=F["rcnt"][a:b])
            o0 = int(F["roff"][a]) if a < self.N else 0
            n_o = int(sub["rcnt"].sum())
            sub["ok"], sub["ob"] = F["ok"][o0:o0 + n_o], F["ob"][o0:o0 + n_o]
            out.append(c12cu.decode_frag(sub))
        return torch.cat(out, 0)


def eligible(w):
    return isinstance(w, torch.Tensor) and w.dim() == 2 and w.shape[0] % 8 == 0 and w.shape[1] % 512 == 0


def convert(model, head=True, verify=True, tune_M=(1,)):
    """In place.  Returns byte accounting.  verify: bit-exact decode check of every matrix."""
    import c12cu
    if torch.cuda.get_device_capability() != (9, 0):
        raise NotImplementedError("C12 kernels are built for sm_90a (H100); this GPU: "
                                  f"{torch.cuda.get_device_name()}")
    c12cu.ext()
    before = after = 0
    mats = {}
    objs = [L.mix for L in model.layers] + [L.mlp for L in model.layers]
    if model.mtp is not None:
        objs += [L.mix for L in model.mtp.layers] + [L.mlp for L in model.mtp.layers]
    bad = 0
    kchk = {}
    import gc
    log = []
    for i, o in enumerate(objs):
        for name, w in list(o.weights().items()):
            if not eligible(w):
                continue
            c = C12Weight(w)
            if verify and not torch.equal(c.decode_rows(0, c.N).view(torch.int16), w.view(torch.int16)):
                bad += 1
                continue
            before += w.numel() * 2
            after += c.nbytes()
            key = f"{c.N}x{c.K}"
            if key not in mats:  # kernel check once per shape: C12 GEMM vs cuBLAS on the true bf16 weights
                xx = torch.randn(4, c.K, device=w.device, dtype=torch.bfloat16)
                ref = torch.nn.functional.linear(xx, w).float()
                got = c.lin(xx).float()
                kchk[key] = float((got - ref).abs().max() / ref.abs().max())
            setattr(o, name, c)
            mats.setdefault(key, []).append(c.F)
            del w, c
        if i % 16 == 0:
            gc.collect()
            torch.cuda.empty_cache()
            log.append((i, round(torch.cuda.memory_allocated() / 1e9, 2)))
            print("wcode", i, len(objs), log[-1], flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    if head and eligible(model.head) and model.head is not model.embed:
        c = C12Weight(model.head)
        # head verify in row blocks (a full decode of a 248k x 5120 matrix needs ~10 GB of int32 temporaries)
        ok = True
        if verify:
            hb = 16384
            for r0 in range(0, c.N, hb):
                r1 = min(r0 + hb, c.N)
                ok &= torch.equal(c.decode_rows(r0, r1).view(torch.int16), model.head[r0:r1].view(torch.int16))
        if ok:
            before += model.head.numel() * 2
            after += c.nbytes()
            model.head = c
            mats.setdefault(f"{c.N}x{c.K}", []).append(c.F)
    torch.cuda.empty_cache()
    tune = c12cu.autotune(mats, list(tune_M)) if tune_M else {}
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    log.append(("after_tune", round(torch.cuda.memory_allocated() / 1e9, 2)))
    print("wcode after autotune", log[-1], flush=True)
    return {"mem_log": log, "bytes_bf16": before, "bytes_c12": after, "ratio": after / max(before, 1), "verify_fail": bad, "kernel_relerr": kchk,
            "tune": {k: v for k, v in tune.items() if not k.endswith("WRONG")}}
