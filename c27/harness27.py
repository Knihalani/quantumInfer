"""Lane C27 benchmark loop (gpu/BENCH27_SPEC.md), derived from exp_c1_engines/harness.py.

Runs inside the engine container. Adapter API (adapters.py): gen(prompts, n, T, seed=None) -> list[list[int]],
reset_cache(), spec_counters(), tpp_from(c0, c1, n), preemptions().

Timing (stated in every row):
  single  : decode tok/s = (n-1) / (t(256 new) - t(1 new)); prompt cache reset before each call (cold, so the n-gram
            drafters cannot remember earlier outputs); first of 3 reps discarded as warmup at that length.
  single_t1: same, T=1 exact (top_p 1, top_k off), 1 rep per prompt after a warmup (chat + 8 held-out prompts).
  batched : cache reset; decode tok/s = (sum(n)-B) / (t(128 new) - t(1 new)) (prefill-only run subtracted). T=1.
  shared  : cache reset; total tok/s = N*64 / wall (prefill included), prefix caching ON.
  longctx : N distinct 8192-token wikitext windows, 128 greedy tokens; decode tok/s = N*127/(t(128)-t(1)).
  ttft    : fresh never-seen prompt (distinct window), cache reset, wall time of gen(ids, 1); median of reps.
Every generated stream (token ids) is kept in STREAMS and saved to an .npz by the caller.
"""
import json
import os
import statistics
import subprocess
import threading
import time

SHAKESPEARE = "/root/c27/shakespeare.txt"
WIKITEXT = "/root/c27/wikitext.txt"
CHAT_Q = "Explain in three sentences why the sky is blue."
# 8 held-out chat prompts for single-user T=1 (fixed here before any measurement; see SPEC.txt)
HELDOUT = [
    "Write a short poem about a lighthouse keeper who has never seen the sea in daylight.",
    "What are the main differences between a process and a thread in an operating system?",
    "Give me a three-day itinerary for a first visit to Kyoto.",
    "Summarize the causes of the French Revolution in one paragraph.",
    "How does public-key cryptography let two strangers agree on a secret?",
    "Write a Python function that returns the n-th prime number, with a brief explanation.",
    "Describe the water cycle to a ten-year-old.",
    "What should I consider when choosing between renting and buying a home?",
]
STREAMS = {}


def chat_ids(tok, q):
    msgs = [{"role": "user", "content": q}]
    try:   # Qwen3.6: thinking disabled the documented way (chat template kwarg enable_thinking=False)
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tok(text, add_special_tokens=False).input_ids


_TXT = {}


def text_ids(tok, which):
    if which not in _TXT:
        _TXT[which] = tok(open(SHAKESPEARE if which == "shakespeare" else WIKITEXT).read()[:1200000],
                          add_special_tokens=False).input_ids
    return _TXT[which]


def single_cases(tok, names):
    out = []
    for nm in names:
        if nm == "code":
            out.append((nm, tok("def fibonacci(n):", add_special_tokens=False).input_ids))
        elif nm == "chat":
            out.append((nm, chat_ids(tok, CHAT_Q)))
        else:
            w, d = nm.split("@")
            out.append((nm, text_ids(tok, w)[:int(d)]))
    return out


def rand_prompts(B, L, seed, lo=1000, hi=100000):
    import torch
    g = torch.Generator().manual_seed(seed)
    return torch.randint(lo, hi, (B, L), generator=g).tolist()


class MemPoll:
    """Samples nvidia-smi memory.used (MiB) of GPU 0 every 0.5 s: the peak covers every process of the engine."""

    def __init__(self):
        self.peak, self.stop = 0, False
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def run(self):
        while not self.stop:
            try:
                v = int(subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0",
                                       shell=True, capture_output=True, text=True).stdout.strip().split()[0])
                self.peak = max(self.peak, v)
            except Exception:  # noqa
                pass
            time.sleep(0.5)


def _t(fn):
    t0 = time.perf_counter()
    r = fn()
    return time.perf_counter() - t0, r


def _save(R, path):
    if path:
        tmp = path + ".tmp"
        json.dump(R, open(tmp, "w"), indent=1)
        os.replace(tmp, path)


def run_all(A, tok, R, plan, out_path=None, deadline=None, mem=None):
    """plan: dict section -> options. Sections: single, single_t1, batched, shared, longctx, ttft."""
    for k in ("single", "batched", "shared", "longctx", "ttft", "errors"):
        R.setdefault(k, [])

    def late():
        return deadline is not None and time.time() > deadline

    def stamp(row):
        row["mem_peak_mib_so_far"] = mem.peak if mem else None
        return row

    A.gen([tok("Hello world").input_ids], 64, 0.0)
    A.gen(rand_prompts(8, 32, 7), 32, 1.0)
    reps = plan.get("reps", 2)

    if "single" in plan:
        for name, ids in single_cases(tok, plan["single"]):
            if late():
                R["errors"].append(f"deadline: skipped single {name}")
                continue
            try:
                A.reset_cache()
                A.gen([ids], 16, 0.0)
                runs, tpp, outs0 = [], [], None
                for r in range(reps + 1):
                    A.reset_cache()
                    t1, _ = _t(lambda: A.gen([ids], 1, 0.0))
                    A.reset_cache()
                    c0 = A.spec_counters()
                    tN, outs = _t(lambda: A.gen([ids], 256, 0.0))
                    c1 = A.spec_counters()
                    STREAMS[f"single/{name}/greedy/r{r}"] = outs[0]
                    if r == 0:
                        outs0 = outs[0]
                        continue
                    n_new = len(outs[0])
                    runs.append(dict(t1=t1, t256=tN, n_new=n_new, tok_s=(n_new - 1) / max(tN - t1, 1e-9),
                                     same_as_r0=outs[0] == outs0))
                    if c0 is not None and c1 is not None:
                        tpp.append(A.tpp_from(c0, c1, n_new))
                ts = [x["tok_s"] for x in runs]
                tpp = [x for x in tpp if x]
                row = dict(case=name.split("@")[0], name=name, ctx=len(ids), sampling="greedy", tok_s=sum(ts) / len(ts),
                           tok_s_min=min(ts), tok_s_max=max(ts),
                           tokens_per_pass=(sum(tpp) / len(tpp)) if tpp else (1.0 if not A.spec else None),
                           mode=A.mode, runs=runs, first_ids=outs0[:64],
                           method="cache reset before each call; (n-1)/(t(256 new)-t(1 new)); greedy T=0; "
                                  "first of %d reps discarded" % (reps + 1))
                R["single"].append(stamp(row))
                print("single", name, round(row["tok_s"], 1), row["tokens_per_pass"], flush=True)
            except Exception as e:
                import traceback
                R["errors"].append(f"single {name}: {e!r} {traceback.format_exc()[-1500:]}")
                print("ERR single", name, e, flush=True)
            _save(R, out_path)

    if "single_t1" in plan:
        names = plan["single_t1"]   # e.g. ["chat", "heldout"]
        prompts = []
        if "chat" in names:
            prompts.append(("chat", chat_ids(tok, CHAT_Q)))
        if "heldout" in names:
            prompts += [(f"heldout{i}", chat_ids(tok, q)) for i, q in enumerate(HELDOUT)]
        for name, ids in prompts:
            if late():
                R["errors"].append(f"deadline: skipped single_t1 {name}")
                continue
            try:
                runs, tpp = [], []
                nrep = reps + 1 if name == "chat" else 2
                for r in range(nrep):
                    A.reset_cache()
                    t1, _ = _t(lambda: A.gen([ids], 1, 1.0, seed=5000 + r))
                    A.reset_cache()
                    c0 = A.spec_counters()
                    tN, outs = _t(lambda: A.gen([ids], 256, 1.0, seed=5000 + r))
                    c1 = A.spec_counters()
                    STREAMS[f"single_t1/{name}/r{r}"] = outs[0]
                    if r == 0:
                        continue
                    n_new = len(outs[0])
                    runs.append(dict(seed=5000 + r, t1=t1, t256=tN, n_new=n_new, tok_s=(n_new - 1) / max(tN - t1, 1e-9)))
                    if c0 is not None and c1 is not None:
                        tpp.append(A.tpp_from(c0, c1, n_new))
                ts = [x["tok_s"] for x in runs]
                tpp = [x for x in tpp if x]
                row = dict(case=name, name=name, ctx=len(ids), sampling="T=1 exact", tok_s=sum(ts) / len(ts),
                           tok_s_min=min(ts), tok_s_max=max(ts),
                           tokens_per_pass=(sum(tpp) / len(tpp)) if tpp else (1.0 if not A.spec else None),
                           mode=A.mode, runs=runs,
                           method="T=1 top_p 1 top_k off; cache reset; (n-1)/(t(256)-t(1)); first rep discarded")
                R["single"].append(stamp(row))
                print("single_t1", name, round(row["tok_s"], 1), row["tokens_per_pass"], flush=True)
            except Exception as e:
                import traceback
                R["errors"].append(f"single_t1 {name}: {e!r} {traceback.format_exc()[-1500:]}")
                print("ERR single_t1", name, e, flush=True)
            _save(R, out_path)

    if "batched" in plan:
        for B in plan["batched"]:
            if late():
                R["errors"].append(f"deadline: skipped batched B={B}")
                continue
            try:
                runs = []
                A.reset_cache()
                A.gen(rand_prompts(B, 32, 99), 128, 1.0)   # warm this shape (seed 99 not reported)
                p0 = A.preemptions()
                for r in range(reps):
                    seed = 1000 + r
                    P = rand_prompts(B, 32, seed)
                    A.reset_cache()
                    t1, _ = _t(lambda: A.gen(P, 1, 1.0, seed=seed * 10000))
                    A.reset_cache()
                    c0 = A.spec_counters()
                    tN, outs = _t(lambda: A.gen(P, 128, 1.0, seed=seed * 10000))
                    c1 = A.spec_counters()
                    STREAMS[f"batched/B{B}/s{seed}"] = outs
                    n_tot = sum(len(o) for o in outs)
                    runs.append(dict(seed=seed, t1=t1, t128=tN, n_tokens=n_tot, tok_s=(n_tot - B) / max(tN - t1, 1e-9),
                                     max_running=getattr(A, "max_running", None),
                                     tok_s_incl_prefill=n_tot / tN,
                                     tokens_per_pass=A.tpp_from(c0, c1, n_tot) if (c0 and c1) else None))
                p1 = A.preemptions()
                ts = [x["tok_s"] for x in runs]
                row = dict(B=B, tok_s=sum(ts) / len(ts), tok_s_min=min(ts), tok_s_max=max(ts), sampling="T=1 exact",
                           n_prompts=B, mode=A.mode, seeds=[x["seed"] for x in runs],
                           preemptions=(p1 - p0) if (p0 is not None and p1 is not None) else None,
                           method="all B requests in one offline generate call; cache reset; "
                                  "(sum n - B)/(t(128 new)-t(1 new)) (prefill-only run subtracted); "
                                  "random 32-token prompts torch.randint(1000,100000) seed 1000+r", runs=runs)
                R["batched"].append(stamp(row))
                print("batched", B, round(row["tok_s"], 1), flush=True)
            except Exception as e:
                import traceback
                R["errors"].append(f"batched B={B}: {e!r} {traceback.format_exc()[-1500:]}")
                print("ERR batched", B, e, flush=True)
                if "out of memory" in repr(e).lower():
                    break
            _save(R, out_path)

    if "shared" in plan:
        P1 = rand_prompts(1, 1000, 4242)[0]
        for N in plan["shared"]:
            if late():
                R["errors"].append(f"deadline: skipped shared N={N}")
                continue
            try:
                A.reset_cache()
                A.gen([P1] * N, 64, 1.0)
                runs = []
                for r in range(reps):
                    A.reset_cache()
                    Pr = rand_prompts(1, 1000, 4243 + r)[0]
                    tN, outs = _t(lambda: A.gen([Pr] * N, 64, 1.0, seed=(4243 + r) * 10000))
                    STREAMS[f"shared/N{N}/s{4243 + r}"] = outs
                    n_tot = sum(len(o) for o in outs)
                    runs.append(dict(wall=tN, n_tokens=n_tot, tok_s=n_tot / tN))
                ts = [x["tok_s"] for x in runs]
                row = dict(N=N, total_tok_s=sum(ts) / len(ts), tok_s_min=min(ts), tok_s_max=max(ts), mode=A.mode,
                           prompt_seeds=[4243 + r for r in range(reps)],
                           method="N copies of one never-seen random 1000-token prompt in one offline call, T=1, "
                                  "prefix cache reset before each run, prefix caching enabled; N*64/wall", runs=runs)
                R["shared"].append(stamp(row))
                print("shared", N, round(row["total_tok_s"], 1), flush=True)
            except Exception as e:
                import traceback
                R["errors"].append(f"shared N={N}: {e!r} {traceback.format_exc()[-1500:]}")
                print("ERR shared", N, e, flush=True)
            _save(R, out_path)

    if "longctx" in plan:
        wt = text_ids(tok, "wikitext")
        L = 8192
        for N in plan["longctx"]:
            if late():
                R["errors"].append(f"deadline: skipped longctx N={N}")
                continue
            try:
                # distinct windows: user i starts at token 4096*i (+offset per rep), wrapping within the corpus
                def wins(off):
                    return [[wt[(off + 4096 * i + j) % len(wt)] for j in range(L)] for i in range(N)]
                runs = []
                p0 = A.preemptions()
                for r in range(reps):
                    P = wins(1000 * r)
                    A.reset_cache()
                    t1, _ = _t(lambda: A.gen(P, 1, 0.0))
                    A.reset_cache()
                    tN, outs = _t(lambda: A.gen(P, 128, 0.0))
                    STREAMS[f"longctx/N{N}/r{r}"] = outs
                    n_tot = sum(len(o) for o in outs)
                    runs.append(dict(t1=t1, t128=tN, n_tokens=n_tot, tok_s=(n_tot - N) / max(tN - t1, 1e-9),
                                     max_running=getattr(A, "max_running", None)))
                p1 = A.preemptions()
                ts = [x["tok_s"] for x in runs]
                row = dict(N=N, ctx=L, tok_s=sum(ts) / len(ts), tok_s_min=min(ts), tok_s_max=max(ts), mode=A.mode,
                           sampling="greedy", preemptions=(p1 - p0) if (p0 is not None and p1 is not None) else None,
                           capacity=A.config.get("_resolved"),
                           method="N distinct 8192-token wikitext windows (start 4096*i + 1000*rep) in one offline "
                                  "call, max_num_seqs/max_running = N; (sum n - N)/(t(128)-t(1)); greedy", runs=runs)
                R["longctx"].append(stamp(row))
                print("longctx", N, round(row["tok_s"], 1), row["preemptions"], flush=True)
            except Exception as e:
                import traceback
                R["errors"].append(f"longctx N={N}: {e!r} {traceback.format_exc()[-1500:]}")
                print("ERR longctx", N, e, flush=True)
            _save(R, out_path)

    if "ttft" in plan:
        wt = text_ids(tok, "wikitext")
        sh = text_ids(tok, "shakespeare")
        for L in plan["ttft"]:
            try:
                for _ in range(2):   # warm this length on a tuning window
                    A.reset_cache()
                    A.gen([sh[:L]], 1, 0.0)
                ts, firsts = [], []
                nrep = plan.get("ttft_reps", 7)
                for r in range(nrep):
                    ids = [wt[(7919 * (r + 1) + j) % len(wt)] for j in range(L)]   # fresh window per rep
                    A.reset_cache()
                    t, o = _t(lambda: A.gen([ids], 1, 0.0))
                    ts.append(t)
                    firsts.append(o[0][0])
                row = dict(ctx=L, ttft_s=statistics.median(ts), ttft_min=min(ts), ttft_max=max(ts), runs=ts,
                           first_tokens=firsts, mode=A.mode,
                           method="fresh never-seen wikitext window per rep (offset 7919*(r+1)), cache reset, "
                                  "wall time of one offline gen(ids, max_tokens=1) call; median of %d" % nrep)
                R["ttft"].append(stamp(row))
                print("ttft", L, [round(x, 3) for x in ts], flush=True)
            except Exception as e:
                import traceback
                R["errors"].append(f"ttft {L}: {e!r} {traceback.format_exc()[-1500:]}")
                print("ERR ttft", L, e, flush=True)
            _save(R, out_path)
    _save(R, out_path)
    return R
