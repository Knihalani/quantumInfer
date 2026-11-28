"""Lane P27: fp32 teacher-forced reference = the model's own HF implementation, on dequantised weights.

Generic: the decoder class is the text config's `architectures[0]`, found in the repo's *.py files (or in a pinned
modeling source dir when the checkpoint ships none - Kimi-K3.1-Pro: the K3 reference modeling pinned by
tiny-random/kimi-k3.1-pro).  Quantised weights are decoded with quant.py's torch decoders (exact: mxfp4 values are
representable in fp32).  Linear-attention kernels that would use tf32 dots are replaced by an fp32 recurrence
(naive_kda) - the same math in fp32, no tf32 (torch.backends.*.allow_tf32 = False).

  full_ref(path)            whole model on one GPU (tiny / small models)
  streamed_ref(...)         layer-streamed: one decoder layer module at a time, experts decoded on demand
"""
import glob
import json
import os
import re
import shutil
import sys

import torch

import quant as Q

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def naive_kda(q, k, v, g, beta, A_log=None, dt_bias=None, initial_state=None, output_final_state=True,
              use_qk_l2norm_in_kernel=True, use_gate_in_kernel=False, use_beta_sigmoid_in_kernel=True,
              safe_gate=False, lower_bound=None, transpose_state_layout=False, cu_seqlens=None, scale=None, **kw):
    """fp32 recurrence of fla's KDA (B, T, H, D) inputs; g = log decay per key channel (gate already applied)."""
    assert not use_gate_in_kernel and cu_seqlens is None
    B, T, H, K = q.shape
    V = v.shape[-1]
    q, k, v, g, beta = (x.double() for x in (q, k, v, g, beta))
    if use_qk_l2norm_in_kernel:
        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6)
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    if use_beta_sigmoid_in_kernel:
        beta = torch.sigmoid(beta)
    sc = scale if scale is not None else K ** -0.5
    S = torch.zeros(B, H, K, V, dtype=torch.float64, device=q.device)
    if initial_state is not None:
        S = initial_state.double().clone()
        if transpose_state_layout:
            S = S.transpose(-1, -2)
    o = torch.empty(B, T, H, V, dtype=torch.float64, device=q.device)
    for t in range(T):
        S = S * torch.exp(g[:, t])[..., None]
        u = beta[:, t][..., None] * (v[:, t] - torch.einsum("bhkv,bhk->bhv", S, k[:, t]))
        S = S + k[:, t][..., None] * u[..., None, :]
        o[:, t] = torch.einsum("bhkv,bhk->bhv", S, q[:, t] * sc)
    st = S.transpose(-1, -2) if transpose_state_layout else S
    return o.to(torch.float32), (st.to(torch.float32) if output_final_state else None)


def find_arch_module(srcdir, arch):
    for f in sorted(glob.glob(os.path.join(srcdir, "*.py"))):
        if re.search(rf"^class {arch}\(", open(f).read(), re.M):
            return os.path.splitext(os.path.basename(f))[0]
    raise FileNotFoundError(f"class {arch} not found in {srcdir}")


def ref_repo(path, modeling_src=None):
    """A directory holding the checkpoint's config + code (+ pinned modeling files if the checkpoint has none)."""
    d = f"/tmp/refrepo_{abs(hash(path)) % 10**8}"
    os.makedirs(d, exist_ok=True)
    for f in glob.glob(os.path.join(path, "*.py")) + [os.path.join(path, "config.json")]:
        shutil.copy(f, d)
    if modeling_src:
        for f in glob.glob(os.path.join(modeling_src, "modeling_*.py")):
            if not os.path.exists(os.path.join(d, os.path.basename(f))):
                shutil.copy(f, d)
    return d


def ref_classes(path, modeling_src=None):
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    d = ref_repo(path, modeling_src)
    cfg = AutoConfig.from_pretrained(d, trust_remote_code=True)
    tc = getattr(cfg, "text_config", cfg)
    arch = (tc.architectures or cfg.architectures)[0]
    modname = find_arch_module(d, arch)
    LM = get_class_from_dynamic_module(f"{modname}.{arch}", d)
    mod = sys.modules[LM.__module__]
    if hasattr(mod, "chunk_kda"):
        mod.chunk_kda = naive_kda
        mod.fused_recurrent_kda = naive_kda
    for k in ("quantization_config",):
        if hasattr(tc, k):
            delattr(tc, k)
    tc._attn_implementation = "eager"
    return tc, LM, mod


def deq(W, name, dtype=torch.float32, device="cuda"):
    """weight `name` (…weight) decoded exactly to dtype, whatever its published code."""
    base = name[:-len(".weight")] if name.endswith(".weight") else name
    if W.has(base + ".weight_packed"):
        return Q.mxfp4_dequant(W.get(base + ".weight_packed", device=device), W.get(base + ".weight_scale",
                                                                                  device=device), dtype)
    if W.has(base + ".weight_scale_inv"):
        return Q.fp8blk_dequant(W.get(name, device=device), W.get(base + ".weight_scale_inv", device=device), dtype)
    return W.get(name, device=device).to(dtype)


def _lm_prefix(W, head_key):
    return head_key[:-len("lm_head.weight")]


def full_ref(path, modeling_src=None, device="cuda"):
    from adapter import WeightIndex
    tc, LM, mod = ref_classes(path, modeling_src)
    torch.set_default_dtype(torch.float32)
    with torch.device("meta"):
        m = LM(tc)
    W = WeightIndex(path)
    head = [k for k in W.map if k.endswith("lm_head.weight")][0]
    pre = _lm_prefix(W, head)
    sd = {}
    names = set()
    for k in W.map:
        if not k.startswith(pre):
            continue
        k2 = k[len(pre):]
        if k2.endswith(".weight_scale") or k2.endswith(".weight_scale_inv"):
            continue
        if k2.endswith(".weight_packed"):
            k2 = k2[:-len("_packed")]
            k = k[:-len("_packed")]
        names.add((k2, k))
    for k2, k in names:
        sd[k2] = deq(W, k, torch.float32, device)
    m = m.to_empty(device=device)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    m.eval()
    return m, {"missing": [x for x in missing if "indexer" not in x][:20], "unexpected": unexpected[:20],
               "ignored_indexer": [x for x in sd if "indexer" in x][:3]}


@torch.no_grad()
def ref_logits(m, ids):
    """ids (T,) -> fp32 logits (T, V), teacher forced, no cache."""
    out = m(input_ids=ids[None], use_cache=False)
    return out.logits[0].float()


def gaps(logits, toks):
    """certificate: gap[t] = max_v z[t, v] - z[t, toks[t]] for the token emitted at row t."""
    z = logits.float()
    return (z.max(-1).values - z.gather(1, toks[:, None].long())[:, 0])
