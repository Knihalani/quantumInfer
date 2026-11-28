"""Plug-in (gpu/engine/PLUGINS.txt): P27's MoE / MLA / KDA blocks as adapter rules of THE core engine, so
Engine(path) builds DeepSeek / Qwen-MoE / Kimi-style checkpoints with the core Model (T27 BUG-015).  Rules are
inferred from weight names and config keys only; layers they do not recognise fall through to the core rules."""
import adapter
import pblocks  # noqa: F401  (registers dense_glu_act / kda / mla / moe)
import pmodel as PM


def _names(W, prefix):
    return sorted(k for k in W.map if k.startswith(prefix) and not k.endswith("inv_freq"))


@adapter.register_rule
def p27_rule(tc, W, lp, i, ltype):
    out = {}
    a = lp + "self_attn."
    if (W.has(a + "f_a_proj.weight") and W.has(a + "A_log")) or W.has(a + "kv_a_proj_with_mqa.weight"):
        mx = PM._mixer_spec(tc, W, a, tc["rms_norm_eps"], tc.get("linear_attn_config") or {}, i)
        mx["names"] = _names(W, a)
        out["mixer"] = mx
    for mp in ("block_sparse_moe.", "mlp.", "feed_forward."):
        if (W.has(lp + mp + "gate.weight") or W.has(lp + mp + "router.weight")) and any(
                W.has(lp + mp + "experts.0." + n) for n in ("gate_proj.weight", "w1.weight", "w1.weight_packed")):
            out["mlp"] = PM._mlp_spec(tc, W, lp, PM._act(tc), tc["rms_norm_eps"], i)
            break
    else:
        if "mixer" in out and W.has(lp + "block_sparse_moe.gate_proj.weight"):
            out["mlp"] = {"type": "dense_glu", "prefix": lp + "block_sparse_moe.", "act": tc.get("hidden_act", "silu")}
    return out or None
