"""Declarative model adapter: HF config.json + safetensors index -> ModelSpec (a list of generic blocks).

Nothing in the engine core branches on a model name.  The adapter infers the layer structure from the config and
the weight names; the only per-family data is FAMILY below (facts that are not in config.json, e.g. that Qwen3.5's
RMSNorm multiplies by (1 + w)).  A new model of a supported family needs no code; a new layer type is one block in
blocks.py registered with @register.
"""
import json
import sys
import os
import re

# facts not stated in config.json, keyed by HF model_type (data, not code paths)
FAMILY = {
    "qwen3_5": {"norm_offset": 1.0, "mtp": {"prefix": "mtp.", "fc": "fc", "norm_emb": "pre_fc_norm_embedding",
                                            "norm_hid": "pre_fc_norm_hidden", "norm": "norm", "layers": "layers"}},
    "qwen3_5_text": "qwen3_5",
    "qwen3_next": "qwen3_5",
    "qwen3_5_moe": "qwen3_5",
    "qwen3_5_moe_text": "qwen3_5",
    "qwen3": {"norm_offset": 0.0},
    "llama": {"norm_offset": 0.0},
    "mistral": {"norm_offset": 0.0},
    "qwen2": {"norm_offset": 0.0},
    "gemma": {"norm_offset": 1.0, "embed_sqrt": True},
    "gemma2": {"norm_offset": 1.0, "embed_sqrt": True},
    "gemma3_text": {"norm_offset": 1.0, "embed_sqrt": True},
    "olmo2": {"norm_offset": 0.0},
    "granite": {"norm_offset": 0.0},
    "phi3": {"norm_offset": 0.0},
    "cohere2": {"norm_offset": 0.0, "norm": "layer", "rope_interleave": True, "parallel": True, "nope_full": True},
    "starcoder2": {"norm_offset": 0.0, "norm": "layer"},
    "jamba": {"norm_offset": 0.0, "nope_all": True},
    "glm4": {"norm_offset": 0.0, "rope_interleave": True},
}


class WeightIndex:
    """name -> file over a HF snapshot directory (sharded or single safetensors)."""

    def __init__(self, path):
        self.path = path
        idx = os.path.join(path, "model.safetensors.index.json")
        if os.path.exists(idx):
            wm = json.load(open(idx))["weight_map"]
        else:
            from safetensors import safe_open
            f = "model.safetensors"
            with safe_open(os.path.join(path, f), "pt") as h:
                wm = {k: f for k in h.keys()}
        self.map = wm
        self._open = {}
        self.scale = {}  # name -> float or per-row list: multipliers folded into weights at load (muP, Falcon-H1)

    def _scaled(self, name, t, shard):
        sc = self.scale.get(name)
        if sc is None:
            return t
        import torch
        if not isinstance(sc, float):
            if shard is not None and shard[2] > 1:
                raise NotImplementedError(f"row-scaled weight {name} under sharding")
            sc = torch.as_tensor(sc, dtype=torch.float32, device=t.device).view(-1, *([1] * (t.dim() - 1)))
        Bk = sys.modules.get("blocks")
        keep32 = Bk is not None and getattr(Bk, "ACT", None) == torch.float32  # f32a: no re-rounding to bf16
        return t.float() * sc if keep32 else (t.float() * sc).to(t.dtype)

    def has(self, name):
        return name in self.map

    def get(self, name, device=None, shard=None):
        """shard=(dim, rank, world): only that rank's contiguous slice along dim is read."""
        from safetensors import safe_open
        from dev import DEV, CUDA
        if device is None:  # P27 R1: the current CUDA device of this rank, not cuda:0
            import torch
            device = f"cuda:{torch.cuda.current_device()}" if CUDA else DEV
        f = self.map[name]
        key = (f, device)
        if key not in self._open:
            self._open[key] = safe_open(os.path.join(self.path, f), "pt", device=device)
        h = self._open[key]
        if shard is None or shard[2] == 1:
            return self._scaled(name, h.get_tensor(name), shard)
        dim, rank, world = shard
        sl = h.get_slice(name)
        n = sl.get_shape()[dim]
        assert n % world == 0, (name, n, world)
        c = n // world
        idx = [slice(None)] * len(sl.get_shape())
        idx[dim] = slice(rank * c, (rank + 1) * c)
        return self._scaled(name, sl[tuple(idx)].to(device), shard)

    def get_row_range(self, name, a, b, device=None):
        """rows [a, b) of a 2-D weight, regardless of the full-tensor TP sharding."""
        from safetensors import safe_open
        from dev import DEV, CUDA
        if device is None:
            import torch
            device = f"cuda:{torch.cuda.current_device()}" if CUDA else DEV
        f = self.map[name]
        key = (f, device)
        if key not in self._open:
            self._open[key] = safe_open(os.path.join(self.path, f), "pt", device=device)
        sl = self._open[key].get_slice(name)
        return self._scaled(name, sl[a:b].to(device), None)

    def close(self):
        self._open = {}


RULES = []


def register_rule(fn):
    """fn(tc, W, layer_prefix, layer_index, layer_type) -> {"mixer": spec?, "mlp": spec?} or None.  Plug-ins (MoE,
    MLA, Mamba ...) add inference rules here instead of editing the core; rules run before the built-in ones."""
    RULES.append(fn)
    return fn


def _family(mt):
    f = FAMILY.get(mt, {"norm_offset": 0.0})
    while isinstance(f, str):
        f = FAMILY[f]
    return f


def build_spec(path):
    """Returns (spec dict, WeightIndex).  spec: d, vocab, eps, norm_offset, rope, prefix, layers[...], mtp."""
    cfg = json.load(open(os.path.join(path, "config.json")))
    top_mt = cfg.get("model_type")
    tc = cfg.get("text_config", cfg)
    mt = tc.get("model_type", top_mt)
    fam = _family(top_mt) if top_mt in FAMILY else _family(mt)
    W = WeightIndex(path)
    # weight prefix of the decoder stack: the key that precedes "layers.0."
    pre = None
    for k in W.map:
        m = re.match(r"(.*?)layers\.0\.", k)
        if m and not k.startswith("mtp.") and "visual" not in k and "vision" not in k:
            if pre is None or len(m.group(1)) < len(pre):
                pre = m.group(1)
    nl = tc["num_hidden_layers"]
    d = tc["hidden_size"]
    hd = tc.get("head_dim") or d // tc.get("num_attention_heads", 1)
    rp = tc.get("rope_parameters") or {}
    # per-layer-type RoPE (Gemma 3: rope_parameters = {"full_attention": {...}, "sliding_attention": {...}})
    rope_per = {k: v for k, v in rp.items() if isinstance(v, dict)}
    if rope_per:
        if any((v.get("rope_type") or "default") != "default" for v in rope_per.values()):
            raise NotImplementedError("per-layer-type RoPE with non-default rope_type")
        rp = rope_per.get("full_attention") or next(iter(rope_per.values()))
    theta = rp.get("rope_theta", tc.get("rope_theta", 10000.0))
    prf = rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 1.0))
    rope = {"theta": float(theta), "rot": int(tc.get("rotary_dim") or hd * prf), "hd": hd}
    if fam.get("rope_interleave"):
        rope["interleave"] = True
    rs = tc.get("rope_scaling") or {}
    rtype = rp.get("rope_type") or rs.get("rope_type") or rs.get("type") or "default"
    if rtype != "default":
        # any HF RoPE variant (llama3, yarn, linear, longrope ...): inv_freq + attention scale from transformers' own
        # init function on this config -- the same numbers the HF reference uses.  "dynamic" depends on the live
        # sequence length and is refused.
        if rtype == "dynamic":
            raise NotImplementedError("dynamic NTK RoPE (sequence-length dependent) not supported")
        rope.update(_hf_rope(path, rtype))
    _guard_config(tc)
    ltypes = tc.get("layer_types") or ["full_attention"] * nl
    # NoPE layers (SmolLM3 / Llama-4 style): rope off on some layers (T27 BUG-016)
    nope = tc.get("no_rope_layers")
    if nope is None and tc.get("no_rope_layer_interval"):
        iv = tc["no_rope_layer_interval"]
        nope = [int((i + 1) % iv != 0) for i in range(nl)]
    layers = []
    for i in range(nl):
        lp = f"{pre}layers.{i}."
        L = {"prefix": lp}
        for fn in RULES:
            r = fn(tc, W, lp, i, ltypes[i])
            if r:
                L.update(r)
        if "mixer" in L:
            pass
        elif W.has(lp + "mixer.A_log") or W.has(lp + "mamba.A_log"):  # Mamba / Mamba-2 / Jamba selective SSM
            mp = lp + ("mixer." if W.has(lp + "mixer.A_log") else "mamba.")
            if tc.get("use_bias") or tc.get("mamba_proj_bias"):
                raise NotImplementedError("mamba in_proj/out_proj bias")
            v2 = W.has(mp + "dt_bias")
            L["mixer"] = {"type": "ssm", "prefix": mp, "version": 2 if v2 else 1,
                          "state": W.get(mp + "A_log").shape[-1] if not v2 else tc.get("state_size", tc.get("mamba_d_state")),
                          "conv": W.get(mp + "conv1d.weight").shape[-1],
                          "eps": tc.get("layer_norm_epsilon", tc.get("rms_norm_eps", 1e-5)),
                          "d_inner": W.get(mp + "out_proj.weight").shape[1],
                          "dt_rank": W.get(mp + "dt_proj.weight").shape[1] if not v2 else None,
                          "heads": W.get(mp + "A_log").shape[0] if v2 else None,
                          "groups": tc.get("n_groups", tc.get("mamba_n_groups", 1)),
                          "dt_limit": [float(t["__float__"] if isinstance(t, dict) else t)
                                       for t in (tc.get("time_step_limit") or (0.0, float("inf")))],
                          "names": sorted(k for k in W.map if k.startswith(mp))}
            if v2:  # gated norm order: Mamba-2 norm(y*silu(z)); Falcon-H1 norm(y)*silu(z) or no norm, y*silu(z)
                rn = tc.get("mamba_rms_norm", True)
                L["mixer"]["gate"] = ("gate" if not rn else "norm_gate" if tc.get("mamba_norm_before_gate")
                                      else "gate_norm")
                L["mixer"]["norm_groups"] = tc.get("mamba_n_groups", 1) if "mamba_n_groups" in tc else 1
            if W.has(lp + "self_attn.q_proj.weight"):  # attention + SSM on the same normed input, summed (Falcon-H1)
                ssm = L["mixer"]
                ap = lp + "self_attn."
                att = _attn_spec(tc, W, ap, rope, ltypes[i])
                L["mixer"] = {"type": "par_mix", "parts": [att, ssm], "prefix": lp,
                              "names": sorted(k for k in W.map if k.startswith(ap)) + ssm["names"]}
                # muP multipliers folded into the weights they scale (exact in fp32: every projection is bias-free)
                ain = float(tc.get("attention_in_multiplier", 1.0))
                for n, m in (("q_proj", ain), ("k_proj", ain * float(tc.get("key_multiplier", 1.0))),
                             ("v_proj", ain), ("o_proj", float(tc.get("attention_out_multiplier", 1.0)))):
                    if m != 1.0:
                        W.scale[ap + n + ".weight"] = m
                if tc.get("projectors_bias") or tc.get("attention_bias"):
                    raise NotImplementedError("Falcon-H1 projector / attention biases")
                sm = tc.get("ssm_multipliers") or [1.0] * 5
                si = float(tc.get("ssm_in_multiplier", 1.0))
                di, gn, nh = ssm["d_inner"], ssm["groups"] * ssm["state"], ssm["heads"]
                vec = [m * si for m, n in zip(sm, (di, di, gn, gn, nh)) for _ in range(n)]
                if any(v != 1.0 for v in vec):
                    W.scale[mp + "in_proj.weight"] = vec
                so = float(tc.get("ssm_out_multiplier", 1.0))
                if so != 1.0:
                    W.scale[mp + "out_proj.weight"] = so
                mm = tc.get("mlp_multipliers") or [1.0, 1.0]
                for n, m in (("gate_proj", mm[0]), ("down_proj", mm[1])):
                    if m != 1.0:
                        W.scale[lp + "feed_forward." + n + ".weight"] = float(m)
            if W.has(lp + "norm.weight"):  # pure Mamba block: norm -> mixer -> residual, no MLP
                L["mlp"] = {"type": "none", "prefix": lp + "mlp.", "names": []}
                L["norm1"], L["norm2"] = lp + "norm.weight", None
        elif W.has(lp + "linear_attn.in_proj_qkv.weight") or W.has(lp + "linear_attn.in_proj_qkvz.weight"):
            L["mixer"] = {"type": "gdn", "prefix": lp + "linear_attn.", "hk": tc["linear_num_key_heads"],
                          "hv": tc["linear_num_value_heads"], "dk": tc["linear_key_head_dim"],
                          "dv": tc["linear_value_head_dim"], "conv": tc["linear_conv_kernel_dim"],
                          "eps": tc["rms_norm_eps"]}
        elif W.has(lp + "self_attn.q_proj.weight") or W.has(lp + "self_attn.qkv_proj.weight"):
            r_i = rope if (nope is None or nope[i]) else {**rope, "rot": 0, "type": "nope"}
            if fam.get("nope_all"):  # no positional encoding at all (Jamba)
                r_i = {**rope, "rot": 0, "type": "nope"}
            if fam.get("nope_full") and ltypes[i] == "full_attention":  # Cohere 2: RoPE on sliding layers only
                r_i = {**rope, "rot": 0, "type": "nope"}
            if rope_per.get(ltypes[i]) and r_i is rope:
                r_i = {**rope, "theta": float(rope_per[ltypes[i]]["rope_theta"])}
            L["mixer"] = _attn_spec(tc, W, lp + "self_attn.", r_i, ltypes[i])
            if W.has(lp + "self_attn.indexer.q_proj.weight"):  # lightning-indexer block-sparse attention (MiniMax-M3)
                L["mixer"]["indexer"] = {"nh": tc["index_n_heads"], "hd": tc["index_head_dim"],
                                         "block": tc["index_block_size"], "topk": tc["index_topk_blocks"],
                                         "local": tc.get("index_local_blocks", 0)}
        elif W.has(lp + "attn.wkv.weight") and W.has(lp + "attn.wo_a.weight"):  # DeepSeek-V4 layer
            ap, fp = lp + "attn.", lp + "ffn."
            cr_leg = tc.get("compress_ratios")  # legacy per-layer ints (published V4 checkpoints): 0 / 4 / 128
            lt = (tc.get("layer_types") or [{0: "sliding_attention", 4: "compressed_sparse_attention",
                                              128: "heavily_compressed_attention"}[r] for r in cr_leg])[i]
            rpl = rope_per.get("main" if lt == "sliding_attention" else "compress") or {}
            cr = ({"compressed_sparse_attention": 4, "heavily_compressed_attention": 128}
                  | (tc.get("compress_rates") or {})).get(lt)
            L["mixer"] = {"type": "ds4_attn", "prefix": ap, "nh": tc["num_attention_heads"], "hd": hd,
                          "eps": tc["rms_norm_eps"], "window": tc["sliding_window"], "rate": cr,
                          "csa": W.has(ap + "indexer.wq_b.weight"),
                          "theta": float(rpl.get("rope_theta", theta)),
                          "ctheta": float((rope_per.get("compress") or {}).get("rope_theta",
                                                                                 tc.get("compress_rope_theta", theta))),
                          "rot": int(hd * rpl.get("partial_rotary_factor", prf)), "groups": tc["o_groups"],
                          "ihd": tc.get("index_head_dim"), "itopk": tc.get("index_topk"),
                          "names": sorted(k for k in W.map if k.startswith(ap))}
            if bool(cr) != W.has(ap + "compressor.wkv.weight"):
                raise NotImplementedError(f"layer {i}: layer type {lt} vs compressor weights disagree")
            nh_ = tc.get("num_hash_layers", 3)  # HF DeepseekV4Config: first num_hash_layers (default 3) hash-routed
            hashed = (tc.get("mlp_layer_types") or ["hash_moe"] * nh_ + ["moe"] * nl)[i] == "hash_moe"
            if hashed != W.has(fp + "gate.tid2eid"):
                raise NotImplementedError(f"layer {i}: mlp_layer_types vs gate.tid2eid disagree")
            L["mlp"] = {"type": "moe_ds4", "prefix": fp, "E": tc["n_routed_experts"], "top_k": tc["num_experts_per_tok"],
                        "score": tc.get("scoring_func", "softmax"), "hash": hashed,
                        "routed_scale": float(tc.get("routed_scaling_factor") or 1.0),
                        "limit": float(tc.get("swiglu_limit") or float("inf")),
                        "shared": W.has(fp + "shared_experts.w1.weight"),
                        "names": sorted(k for k in W.map if k.startswith(fp))}
            if (tc.get("n_shared_experts") or 0) > 1:
                raise NotImplementedError("more than one shared expert")
            L["norm1"], L["norm2"] = lp + "attn_norm.weight", lp + "ffn_norm.weight"
            L["hc"] = {"attn": lp + "hc_attn_", "ffn": lp + "hc_ffn_", "n": tc["hc_mult"],
                       "iters": tc["hc_sinkhorn_iters"], "eps": tc["hc_eps"],
                       "names": [lp + f"hc_{a}_{n}" for a in ("attn", "ffn") for n in ("fn", "base", "scale")]}
        else:
            raise NotImplementedError(f"layer {i}: unknown mixer ({lp}*)")
        if "mlp" not in L:
            L["mlp"] = _mlp_spec(tc, W, lp)
        if L["mlp"] is None:
            raise NotImplementedError(f"layer {i}: MoE / other MLP not implemented")
        if W.has(lp + "pre_feedforward_layernorm.weight"):  # sandwich norms (Gemma 2/3)
            L.setdefault("norm1", lp + "input_layernorm.weight")
            L.setdefault("post1", lp + "post_attention_layernorm.weight")
            L.setdefault("norm2", lp + "pre_feedforward_layernorm.weight")
            L.setdefault("post2", lp + "post_feedforward_layernorm.weight")
        elif W.has(lp + "post_self_attn_layernorm.weight"):  # GLM-4 sandwich
            L.setdefault("norm1", lp + "input_layernorm.weight")
            L.setdefault("post1", lp + "post_self_attn_layernorm.weight")
            L.setdefault("norm2", lp + "post_attention_layernorm.weight")
            L.setdefault("post2", lp + "post_mlp_layernorm.weight")
        elif not W.has(lp + "input_layernorm.weight") and W.has(lp + "post_feedforward_layernorm.weight"):
            L.setdefault("norm1", None)  # post-norm only (OLMo 2)
            L.setdefault("post1", lp + "post_attention_layernorm.weight")
            L.setdefault("norm2", None)
            L.setdefault("post2", lp + "post_feedforward_layernorm.weight")
        if W.has(lp + "pre_ff_layernorm.weight"):
            L.setdefault("norm2", lp + "pre_ff_layernorm.weight")
        if fam.get("parallel"):  # one input norm feeds attention and MLP: x + attn(n(x)) + mlp(n(x))
            L.setdefault("norm1", lp + "input_layernorm.weight")
            L.setdefault("norm2", None)
            L["parallel"] = True
        L.setdefault("norm1", lp + "input_layernorm.weight")
        L.setdefault("norm2", lp + "post_attention_layernorm.weight")
        L["extra"] = [n[:-len("weight")] + "bias" for n in (L.get("norm1"), L.get("norm2"), L.get("post1"),
                                                            L.get("post2")) if n and W.has(n[:-len("weight")] + "bias")]
        L.setdefault("resid_mult", float(tc.get("residual_multiplier") or 1.0))
        layers.append(L)
    spec = {"d": d, "vocab": tc["vocab_size"], "eps": tc.get("rms_norm_eps", tc.get("layer_norm_epsilon")), "norm_offset": 1.0 if tc.get("use_gemma_norm") else fam["norm_offset"],
            "rope": rope, "prefix": pre, "layers": layers, "embed": pre + ("embed_tokens.weight" if W.has(pre + "embed_tokens.weight") else "embeddings.weight"),
            "final_norm": pre + next((n for n in ("norm.weight", "norm_f.weight", "final_layernorm.weight")
                                      if W.has(pre + n)), "norm.weight"),
            "head": "lm_head.weight" if W.has("lm_head.weight") else "head.weight" if W.has("head.weight") else pre + ("embed_tokens.weight" if W.has(pre + "embed_tokens.weight") else "embeddings.weight"),
            "model_type": mt, "max_pos": tc.get("max_position_embeddings"),
            "embed_scale": (d ** 0.5) if fam.get("embed_sqrt") else float(tc.get("embedding_multiplier") or 1.0),
            "logit_div": float(tc.get("logits_scaling") or 1.0),
            "logit_softcap": tc.get("final_logit_softcapping"),
            "logit_mult": float(tc.get("logit_scale") or tc.get("lm_head_multiplier") or 1.0),  # Cohere: logits * logit_scale
            "norm_type": fam.get("norm", "rms"),
            "final_norm_bias": pre + "norm.bias" if W.has(pre + "norm.bias") else None}
    if W.has(pre + "hc_head.hc_fn"):  # hyper-connection stream collapse before the final norm (DeepSeek-V4)
        spec["hc_head"] = {"prefix": pre + "hc_head.", "n": tc["hc_mult"], "eps": tc["hc_eps"]}
    if fam.get("norm") == "layer":
        spec["eps"] = tc.get("layer_norm_eps", tc.get("norm_epsilon", tc.get("rms_norm_eps")))
    nm = tc.get("mtp_num_hidden_layers", tc.get("num_nextn_predict_layers", 0)) or 0
    if nm and "mtp" in fam and W.has(fam["mtp"]["prefix"] + fam["mtp"]["fc"] + ".weight"):
        f = fam["mtp"]
        p = f["prefix"]
        ml = []
        for i in range(nm):
            lp = f"{p}{f['layers']}.{i}."
            mlp = _mlp_spec(tc, W, lp) or {"type": "dense_glu", "prefix": lp + "mlp.", "act": tc.get("hidden_act", "silu")}
            for fn in RULES:  # plug-in MLPs (MoE MTP heads, e.g. Qwen3.6-A3B)
                r = fn(tc, W, lp, nl + i, "full_attention") or {}
                if r.get("mlp"):
                    mlp = r["mlp"]
                    break
            ml.append({"prefix": lp, "mixer": _attn_spec(tc, W, lp + "self_attn.", rope, "full_attention"),
                       "mlp": mlp,
                       "norm1": lp + "input_layernorm.weight", "norm2": lp + "post_attention_layernorm.weight"})
        spec["mtp"] = {"fc": p + f["fc"] + ".weight", "norm_emb": p + f["norm_emb"] + ".weight",
                       "norm_hid": p + f["norm_hid"] + ".weight", "norm": p + f["norm"] + ".weight", "layers": ml}
    check_coverage(spec, W)
    return spec, W


def _mlp_spec(tc, W, lp):
    """the MLP block of one layer from its weight names (shared by the main stack and MTP heads); None = unknown."""
    M = None
    # clamped SwiGLU (up+1) * g * sigmoid(alpha g), g <= limit, |up| <= limit (gpt-oss / MiniMax-M3)
    clamp = [float(tc.get("swiglu_alpha", 1.702)), float(tc["swiglu_limit"])] if tc.get("swiglu_limit") else None
    if W.has(lp + "mlp.router.weight") and (W.has(lp + "mlp.experts.gate_up_proj")
                                              or W.has(lp + "mlp.experts.gate_up_proj_blocks")):  # gpt-oss (dense | MXFP4)
        mp = lp + "mlp."
        M = {"type": "moe_oss", "prefix": mp, "top_k": tc["num_experts_per_tok"],
                    "alpha": float(tc.get("swiglu_alpha", 1.702)), "limit": float(tc.get("swiglu_limit", 7.0)),
                    "names": sorted(k for k in W.map if k.startswith(mp))}
    elif W.has(lp + "mlp.gate.weight") and W.has(lp + "mlp.experts.gate_up_proj"):  # fused 3-D experts, [gate|up]
        mp = lp + "mlp."
        M = {"type": "moe_fused", "prefix": mp, "top_k": tc["num_experts_per_tok"],
                    "sigmoid": tc.get("scoring_func", "softmax") == "sigmoid",
                    "norm": tc.get("norm_topk_prob") is not False, "routed_scale": float(tc.get("routed_scaling_factor") or 1.0),
                    "clamp": clamp, "names": sorted(k for k in W.map if k.startswith(mp))}
        for sp in ("shared_experts.", "shared_expert."):
            if W.has(mp + sp + "gate_up_proj.weight") or W.has(mp + sp + "gate_proj.weight"):
                M["shared"] = {"type": "dense_glu", "prefix": mp + sp, "act": "silu", "clamp": clamp}
        if W.has(mp + "shared_expert_gate.weight"):  # sigmoid(x . g) * shared(x)  (Qwen3.5/3.6-MoE)
            M["shared_gate"] = mp + "shared_expert_gate.weight"
    elif W.has(lp + "mlp.c_fc.weight"):  # non-gated MLP (Starcoder 2)
        mp = lp + "mlp."
        M = {"type": "dense_mlp", "prefix": mp, "act": tc.get("hidden_act", "gelu_pytorch_tanh"),
                    "names": [mp + n for n in ("c_fc.weight", "c_proj.weight", "c_fc.bias", "c_proj.bias")
                              if W.has(mp + n)]}
    elif W.has(lp + "feed_forward.gate_proj.weight"):  # Jamba / Falcon-H1 naming
        M = {"type": "dense_glu", "prefix": lp + "feed_forward.", "act": tc.get("hidden_act", "silu")}
    elif W.has(lp + "mlp.gate_proj.weight") or W.has(lp + "mlp.gate_up_proj.weight"):
        M = {"type": "dense_glu", "prefix": lp + "mlp.", "clamp": clamp,
                    "act": tc.get("hidden_act", tc.get("hidden_activation", "silu"))}
    return M


UNSUPPORTED = {  # config keys whose non-neutral value changes the computation in ways no block implements yet
    "rope_local_base_freq": (None,), "mlp_bias": (None, False),
    "use_qk_norm_in_gdn": (None, False), "normalize_embedding": (None, False),
}


def _guard_config(tc):
    for k, ok in UNSUPPORTED.items():
        if k in tc and tc[k] not in ok:
            raise NotImplementedError(f"config {k}={tc[k]!r} not implemented by any block (refusing, not silent)")
    act = tc.get("hidden_act", tc.get("hidden_activation", "silu"))
    if act not in ACTS:
        raise NotImplementedError(f"activation {act!r}")


ACTS = ("silu", "gelu_pytorch_tanh", "gelu")


def _hf_rope(path, rtype):
    from transformers import AutoConfig
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    c = AutoConfig.from_pretrained(path)
    c = getattr(c, "text_config", None) or c
    inv, scale = ROPE_INIT_FUNCTIONS[rtype](c, "cpu")
    return {"inv_freq": [float(x) for x in inv], "attn_scale": float(scale), "type": rtype}


def expected_names(spec, W):
    """weight names the built-in blocks will read (for the coverage check)."""
    out = {spec["embed"], spec["final_norm"], spec["head"]} | ({spec["final_norm_bias"]} if spec.get("final_norm_bias")
                                                               else set())
    for L in spec["layers"] + (spec.get("mtp", {}).get("layers", []) if spec.get("mtp") else []):
        out |= {L[k] for k in ("norm1", "norm2", "post1", "post2") if L.get(k)} | set(L.get("extra", ()))
        out |= set(L.get("hc", {}).get("names", ()))
        for blk in (L["mixer"], L["mlp"]):
            if "names" in blk:
                out |= set(blk["names"])
                continue
            p = blk["prefix"]
            if blk["type"] == "attn":
                out |= {p + n + ".weight" for n in (("qkv_proj", "o_proj") if W.has(p + "qkv_proj.weight")
                                                    else ("q_proj", "k_proj", "v_proj", "o_proj"))}
                if blk["qk_norm"]:
                    out |= {p + "q_norm.weight", p + "k_norm.weight"}
                out |= {p + n + ".bias" for n in ("q_proj", "k_proj", "v_proj", "o_proj") if W.has(p + n + ".bias")}
                out |= {p + "sinks"} if W.has(p + "sinks") else set()
                if blk.get("indexer"):
                    out |= {p + "indexer." + n + ".weight" for n in ("q_proj", "k_proj", "q_norm", "k_norm")}
            elif blk["type"] == "gdn":
                proj = (("in_proj_qkvz.weight", "in_proj_ba.weight") if W.has(p + "in_proj_qkvz.weight") else
                        ("in_proj_qkv.weight", "in_proj_z.weight", "in_proj_b.weight", "in_proj_a.weight"))
                out |= {p + n for n in proj + ("conv1d.weight", "A_log", "dt_bias", "norm.weight", "out_proj.weight")}
            elif blk["type"] == "dense_glu":
                out |= {p + n + ".weight" for n in (("gate_up_proj", "down_proj") if W.has(p + "gate_up_proj.weight")
                                                    else ("gate_proj", "up_proj", "down_proj"))}
            else:
                return None  # plug-in block without a names list: coverage not checkable
    if spec.get("hc_head"):
        out |= {spec["hc_head"]["prefix"] + n for n in ("hc_fn", "hc_base", "hc_scale")}
    if spec.get("mtp"):
        m = spec["mtp"]
        out |= {m["fc"], m["norm_emb"], m["norm_hid"], m["norm"]}
    return out


def check_coverage(spec, W):
    """Refuse (NotImplementedError) when the checkpoint has text-stack weights no block reads: a layer feature the
    adapter does not know (extra norms, biases, ...) must never be silently ignored."""
    exp = expected_names(spec, W)
    if exp is None:
        return
    pre = spec["prefix"]
    have = {k for k in W.map if k.startswith(pre) and "visual" not in k and "vision" not in k}
    have |= {k for k in W.map if k == "lm_head.weight"}
    if spec.get("mtp"):
        have |= {k for k in W.map if k.startswith("mtp.")}
    extra = sorted(k for k in have - exp if not k.endswith("rotary_emb.inv_freq"))
    if extra:
        raise NotImplementedError(f"{len(extra)} checkpoint weights no block reads, e.g. {extra[:4]}")
    missing = sorted(k for k in exp if not W.has(k))
    if missing:
        raise NotImplementedError(f"{len(missing)} expected weights missing, e.g. {missing[:4]} (other layer layout)")


def _attn_spec(tc, W, ap, rope, ltype):
    nh, nkv = tc["num_attention_heads"], tc["num_key_value_heads"]
    hd = rope["hd"]
    qrows = W_shape0(W, ap + "q_proj.weight") if W.has(ap + "q_proj.weight") else nh * hd  # fused qkv_proj: no gate
    gate = bool(tc.get("attn_output_gate", False)) or (qrows == 2 * nh * hd)
    # sliding window: with layer_types only on "sliding_attention" layers; without layer_types (Mistral / Mixtral /
    # Qwen2 style) on every layer when config.sliding_window is set and use_sliding_window is not False (T27 BUG-002)
    win = None
    sw = tc.get("sliding_window")
    if tc.get("layer_types"):
        if ltype == "sliding_attention":
            win = sw
    elif sw and tc.get("use_sliding_window", True) is not False:
        win = sw
    return {"type": "attn", "prefix": ap, "nh": nh, "nkv": nkv, "hd": hd, "gate": gate,
            "qk_norm": W.has(ap + "q_norm.weight"), "window": win, "rope": rope,
            "sinks": W.has(ap + "sinks"),
            # score scale: Gemma query_pre_attn_scalar**-0.5, Granite attention_multiplier, else hd**-0.5
            "scale": (tc["query_pre_attn_scalar"] ** -0.5 if tc.get("query_pre_attn_scalar")
                      else tc.get("attention_multiplier")),
            "softcap": tc.get("attn_logit_softcapping")}


def W_shape0(W, name):
    from safetensors import safe_open
    with safe_open(os.path.join(W.path, W.map[name]), "pt") as h:
        return h.get_slice(name).get_shape()[0]
