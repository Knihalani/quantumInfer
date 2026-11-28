"""Assemble final_glm53.json (BENCH_SPEC schema + ttft list + competitors) from lane P27 raw results.
    python mkfinal.py [--cert out/cert_glm53.json]
Also writes out/streams_ours_glm53.json in the V27 certificate input format (prompt/out/T/seq per stream)."""
import glob
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load(p):
    try:
        return json.load(open(p))
    except Exception:  # noqa
        return None


def ours_rows(runs):
    """merge single/batched/shared/ttft rows over our bench runs (replicates)."""
    out = {"single": {}, "batched": {}, "shared": {}, "ttft": {}}
    for tag, R in runs:
        for r in R.get("single", []):
            out["single"].setdefault(r["name"], []).append((tag, r))
        for r in R.get("batched", []):
            out["batched"].setdefault(r["B"], []).append((tag, r))
        for r in R.get("shared", []):
            out["shared"].setdefault(r["N"], []).append((tag, r))
        for r in R.get("ttft", []):
            out["ttft"].setdefault(r["ctx"], []).append((tag, r))
    single = []
    for name, rows in out["single"].items():
        ts = [r["tok_s"] for _, r in rows]
        single.append({"case": name.split("@")[0], "name": name, "ctx": rows[0][1]["ctx"],
                       "sampling": rows[0][1]["sampling"], "tok_s": statistics.mean(ts), "tok_s_min": min(ts),
                       "tok_s_max": max(ts), "tokens_per_pass": statistics.mean(r["tokens_per_pass"] for _, r in rows),
                       "mode": rows[0][1]["mode"], "runs": [dict(tag=t, **{k: v for k, v in r.items() if k != "runs"},
                                                               reps=r.get("runs")) for t, r in rows]})
    batched = []
    for B, rows in sorted(out["batched"].items()):
        ts = [r["tok_s"] for _, r in rows]
        batched.append({"B": B, "tok_s": statistics.mean(ts), "tok_s_min": min(ts), "tok_s_max": max(ts),
                        "sampling": "T=1 exact (23-bit record)", "n_prompts": B, "method": rows[0][1]["method"],
                        "runs": [dict(tag=t, **r) for t, r in rows]})
    shared = []
    for N, rows in sorted(out["shared"].items()):
        ts = [r["total_tok_s"] for _, r in rows]
        shared.append({"N": N, "total_tok_s": statistics.mean(ts), "min": min(ts), "max": max(ts),
                       "method": rows[0][1]["method"], "runs": [dict(tag=t, **r) for t, r in rows]})
    ttft = []
    for L, rows in sorted(out["ttft"].items()):
        allr = [x for _, r in rows for x in r["runs_s"]]
        ttft.append({"ctx": L, "median_s": statistics.median(allr), "runs_s": allr, "attention": rows[0][1]["attention"],
                     "method": "fresh wikitext window, state reset, wall of prefill + first token (sync)"})
    return single, batched, shared, ttft


def comp_rows(R):
    keep = ("single", "batched", "shared", "ttft", "longctx")
    return {k: R.get(k, []) for k in keep}


def main(cert=None):
    runs = []
    for p in sorted(glob.glob(os.path.join(HERE, "out", "res_bench_*.json"))):
        R = load(p)
        if R and not R.get("error"):
            runs.append((os.path.basename(p)[10:-5], R))
    single, batched, shared, ttft = ours_rows(runs)
    streams = [s for _, R in runs for s in R.get("streams", [])]
    json.dump({"streams": streams}, open(os.path.join(HERE, "out", "streams_ours_glm53.json"), "w"))
    comps = {}
    for p in sorted(glob.glob(os.path.join(HERE, "out", "comp_*.json"))):
        R = load(p)
        if R:
            comps[os.path.basename(p)[5:-5]] = dict(engine=R.get("engine"), version=R.get("engine_version"),
                                                     mode=R.get("mode"), gpu=R.get("gpu"), load_s=R.get("load_s"),
                                                     config=R.get("config"), errors=R.get("errors") or R.get("fatal"),
                                                     **comp_rows(R))
    C = load(cert) if cert else None
    first = runs[0][1] if runs else {}
    F = {"gpu": first.get("gpu"), "n_gpus": first.get("world"), "engine": "P27 one engine (gpu/engine core + "
         "exp_p27_scale blocks: MLA+DSA, fp8 MoE, TP/EP)", "engine_version": "round7-p27",
         "model": "zai-org/GLM-5.3 (rev ba32f8c1, FP8 block-128)", "single": single, "batched": batched,
         "shared": shared, "ttft": ttft, "competitors": comps,
         "correctness": (C.get("summary") if C else "pending: V27 stream_ref fp32 certificate"),
         "load": [{"tag": t, "load_s": R.get("load_s"), "weight_bytes_rank0": R.get("weight_bytes_rank0"),
                   "mem_peak_gb_rank0": R.get("mem_peak_gb_rank0")} for t, R in runs],
         "notes": "see FINDINGS.txt"}
    json.dump(F, open(os.path.join(HERE, "final_glm53.json"), "w"), indent=1, default=str)
    print("wrote final_glm53.json:", len(single), "single,", len(batched), "batched,", len(shared), "shared,",
          len(ttft), "ttft; competitors:", list(comps), "; streams:", len(streams))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[a.index("--cert") + 1] if "--cert" in a else None)
