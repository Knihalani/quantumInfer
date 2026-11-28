"""Lane P27 benchmark of the one engine on an MoE/MLA checkpoint with tensor + expert parallelism (SPMD: every rank
runs this same host loop; logits are all-gathered so every rank takes identical decisions).

  main(rank, world, model=..., plan={...})  cells: single (greedy, spec), single_t1 (T=1 record + spec), batched
  (T=1 record, B users), shared (one prefill forked into N worlds, T=1), ttft (fresh prompts).
Timing is the same as lane C27's harness: single decode tok/s = (n-1)/(t(256 new)-t(1 new)) with a fresh state for
each call; batched decode tok/s = (sum n - B)/(t(128)-t(1)); shared total tok/s = N*64/wall incl. prefill; ttft = wall of
prefill + first token, median.  Streams are returned for the fp32 certificate (V27 stream_ref input format).
"""
import os
import statistics
import time

import torch
import torch.distributed as dist

SNAP = "/vol/hf/hub/models--zai-org--GLM-5.3/snapshots/ba32f8c19c8738e2c57c71798c601d477a7bf844"
CHAT_Q = "Explain in three sentences why the sky is blue."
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


def chat_ids(tok, q):
    msgs = [{"role": "user", "content": q}]
    try:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tok(text, add_special_tokens=False).input_ids


def text_ids(tok, which, n):
    p = "/root/data/shakespeare.txt" if which == "shakespeare" else "/root/data/wikitext.txt"
    return tok(open(p).read()[:2500000], add_special_tokens=False).input_ids[:n]


def rand_prompts(B, L, seed, lo=1000, hi=100000):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(lo, hi, (B, L), generator=g).tolist()


def sync():
    torch.cuda.synchronize()
    if dist.is_initialized():
        dist.barrier()


class BatchDecoder:
    """B independent users, plain exact decoding (tree N=1), T>0 via the 23-bit record, one CUDA graph per step."""

    def __init__(self, m, B, T, seq0=0):
        from ctx import chain
        self.m, self.B, self.T, self.seq0 = m, B, T, seq0
        self.one = chain(1)
        self.tok = torch.zeros(B, 1, dtype=torch.long, device="cuda")
        self.lens = torch.zeros(B, dtype=torch.int32, device="cuda")
        self.seq = (seq0 + torch.arange(B, device="cuda")).long()
        self.graph = None

    def _body(self):
        from ctx import RowCtx
        import spec as SP
        ctx = RowCtx.tree(self.one, self.lens, self.B)
        h = self.m.tree(self.tok, ctx)
        z = self.m.logits(h)
        nxt = SP.measure(z, self.seq * 65536 + self.lens.long() + 1, self.T)
        ctx.set_accept(torch.zeros(self.B, dtype=torch.long, device="cuda"))
        self.m.commit(ctx)
        self.lens.add_(1)
        self.tok[:, 0] = nxt

    def capture(self):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        sv = (self.tok.clone(), self.lens.clone(), [blk.S.clone() for blk in self.m.blocks() if hasattr(blk, "S")])
        with torch.cuda.stream(s):
            for _ in range(2):
                self._body()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._body()
        self.tok.copy_(sv[0])
        self.lens.copy_(sv[1])
        for blk, st in zip([b for b in self.m.blocks() if hasattr(b, "S")], sv[2]):
            blk.S.copy_(st)

    @torch.no_grad()
    def start(self, prompts):
        """prefill every user (one at a time, chunked) and sample its first token."""
        import spec as SP
        m = self.m
        firsts = []
        for b, p in enumerate(prompts):
            P = torch.tensor(p, dtype=torch.long, device="cuda")
            m.reset(b)
            h = m.prefill(P, b=b, keep_hidden=False)
            z = m.logits(h[-1:])
            firsts.append(SP.measure(z, torch.tensor([(self.seq0 + b) * 65536 + len(p)], device="cuda"), self.T))
            self.lens[b] = len(p)
        self.tok[:, 0] = torch.cat(firsts)

    @torch.no_grad()
    def run(self, n):
        outs = [self.tok[:, 0].clone()]
        for _ in range(n - 1):
            self.graph.replay() if self.graph is not None else self._body()
            outs.append(self.tok[:, 0].clone())
        return torch.stack(outs, 1)


def _tail_periodicity(out, n=128):
    """best exact period match fraction in the generated tail: a repeat-loop detector for benchmark hygiene."""
    tail = list(map(int, out))[-n:]
    if len(tail) < 16:
        return 0.0, 0
    best, bp = 0.0, 0
    for p in range(2, len(tail) // 2 + 1):
        v = sum(tail[i] == tail[i - p] for i in range(p, len(tail))) / (len(tail) - p)
        if v > best:
            best, bp = v, p
    return best, bp


def _streams_add(S, key, prompt, out, T, seq=None):
    per, period = _tail_periodicity(out)
    S.append({"id": key, "prompt": list(map(int, prompt)), "out": list(map(int, out)), "T": T,
              "tail_periodicity": per, "tail_period": period,
              **({"seq": int(seq)} if seq is not None else {})})


def _save_partial(R, tag):
    import json
    try:
        os.makedirs("/rvol/results", exist_ok=True)
        json.dump(R, open(f"/rvol/results/partial_{tag}.json", "w"), default=str)
    except Exception:  # noqa
        pass


def main(rank=0, world=1, model=SNAP, plan=None, smax=2048, B_alloc=1, expert_shard="ep_tp", reps=2, D=None, C=8,
         tag="bench", load_only=False, fast=True, align_triton=False, ar32=True, fp8a8=False, E=0, EW=1, W=1, online=False, SN=4, dvocab=0, ODs=None, OCs=None, OEs=None, in_graph_suffix=False, J=0):
    import pmodel
    import pblocks as PB
    import spec as SP
    from transformers import AutoTokenizer
    PB.FAST = fast
    PB.AR32 = ar32
    PB.MOE_FP8A8 = fp8a8
    import quant as Q
    Q.ALIGN_TRITON = align_triton
    plan = plan or {}
    t0 = time.time()
    tp = {"rank": rank, "world": world, "group": None}
    Bmax = 1
    sm = smax  # single-user phases: smax <= DSA top-k (2048) -> every key is selected: dense kernel path, exact
    m = pmodel.PModel(model, B=1, smax=256, tp=tp, expert_shard=expert_shard, verbose=(rank == 0))
    R = {"model": model, "gpu": torch.cuda.get_device_name(), "world": world, "load_s": time.time() - t0,
         "weight_bytes_rank0": m.weight_bytes(), "state_bytes_rank0": m.state_bytes(), "expert_shard": expert_shard,
         "mem_alloc_gb_rank0": torch.cuda.memory_allocated() / 1e9, "Bmax": Bmax, "smax": sm, "mtp": m.mtp is not None,
         "single": [], "batched": [], "shared": [], "ttft": [], "errors": []}
    R["fusion"] = {"x_fp8": sum(getattr(L.mix, "wxf", None) is not None for L in m.layers),
                   "x_bf16": sum(getattr(L.mix, "wxb", None) is not None for L in m.layers),
                   "q_fp8": sum(getattr(L.mix, "wqf", None) is not None for L in m.layers)}
    if rank == 0:
        print("loaded", R, flush=True)
    if load_only:
        return R
    tok = AutoTokenizer.from_pretrained(model)
    S = []
    # ------------------------------------------------------------- single user (greedy, then T=1)
    Dm = (D if D is not None else (3 if m.mtp is not None else 0))
    cases = []
    for nm in plan.get("single", []):
        if nm == "code":
            cases.append((nm, tok("def fibonacci(n):", add_special_tokens=False).input_ids, 0.0, 0))
        elif nm == "chat":
            cases.append((nm, chat_ids(tok, CHAT_Q), 0.0, 0))
        else:
            w, d = nm.split("@")
            cases.append((nm, text_ids(tok, w, int(d)), 0.0, 0))
    for nm in plan.get("single_t1", []):
        if nm == "chat":
            cases.append(("t1/chat", chat_ids(tok, CHAT_Q), 1.0, 5001))
        elif nm == "heldout":
            for i, q in enumerate(HELDOUT):
                cases.append((f"t1/heldout{i}", chat_ids(tok, q), 1.0, 5100 + i))
    if cases:
        m.alloc(1, sm)
        eng = None
        for name, ids, T, seq in cases:
            try:
                if eng is None or eng.T != T or eng.uid != seq:  # uid is baked into the captured graph
                    del eng
                    torch.cuda.empty_cache()
                    if online:
                        # bounded online rule: adaptive MTP depth/sibling width plus echo/no-echo variants, without an
                        # impractical full Cartesian capture of every historically supported shape
                        eng = SP.OnlineTree(m, Ds=tuple(ODs or (2, 3, 4, 5, 6)), Ws=tuple(dict.fromkeys((1, max(W, 1)))), C=C,
                                            Cs=tuple(OCs or dict.fromkeys((0, 8, C))),
                                            T=T, uid=seq, E=E, EW=EW, SN=SN, dvocab=(dvocab or None),
                                            Es=tuple(OEs if OEs is not None else ((0, E) if E else (0,))), in_graph_suffix=in_graph_suffix, J=J,
                                            start=(Dm, max(W, 1)))
                        eng.prepare(ids)
                    else:
                        eng = SP.SpecEngine(m, D=Dm, C=C, W=W, T=T, uid=seq, E=E, EW=EW, SN=SN, dvocab=(dvocab or None), in_graph_suffix=in_graph_suffix, J=J)
                        eng.capture(use_graph=True)
                runs = []
                for r in range(reps + 1):
                    m.reset()
                    sync()
                    tq = time.perf_counter()
                    o1 = eng.generate(ids, 1)
                    t1 = time.perf_counter() - tq
                    m.reset()
                    sync()
                    tq = time.perf_counter()
                    o = eng.generate(ids, 256)
                    sync()
                    tn = time.perf_counter() - tq
                    if r == 0:
                        _streams_add(S, f"single/{name}", ids, o["out"], T, seq if T else None)
                        continue
                    runs.append({"t1": t1, "t256": tn, "tok_s": 255 / max(tn - t1, 1e-9),
                                 "tok_per_pass": o["tok_per_pass"], "engine_decode_tok_s": o["decode_tok_s"]})
                ts = [x["tok_s"] for x in runs]
                R["single"].append({"name": name, "ctx": len(ids), "sampling": "greedy" if T == 0 else "T=1 exact",
                                    "tok_s": statistics.mean(ts), "tok_s_min": min(ts), "tok_s_max": max(ts),
                                    "tokens_per_pass": statistics.mean(x["tok_per_pass"] for x in runs),
                                    "mode": ("online-tree" if online else "spec") + f" D={Dm} (MTP) + suffix C={C} + echo E={E}/W{EW}", "runs": runs})
                if rank == 0:
                    print("single", name, round(statistics.mean(ts), 1), round(runs[-1]["tok_per_pass"], 2), flush=True)
                    _save_partial(R, tag)
            except Exception:
                import traceback
                R["errors"].append(f"single {name}: {traceback.format_exc()[-2000:]}")
                if rank == 0:
                    print(R["errors"][-1], flush=True)
        del eng
        torch.cuda.empty_cache()
    # ------------------------------------------------------------- batched T=1
    for B in plan.get("batched", []):
        try:
            m.alloc(B, 32 + 128 + 16)
            torch.cuda.empty_cache()
            for seed in plan.get("batched_seeds", [1000, 1001]):
                m.reset()
                bd = BatchDecoder(m, B, 1.0, seq0=seed * 1000)
                prompts = rand_prompts(B, 32, seed)
                bd.start(prompts)
                bd.capture()
                sync()
                tq = time.perf_counter()
                bd.start(prompts)
                sync()
                tp1 = time.perf_counter() - tq
                tq = time.perf_counter()
                out = bd.run(128)
                sync()
                tdec = time.perf_counter() - tq
                R["batched"].append({"B": B, "seed": seed, "tok_s": B * 127 / tdec, "prefill_s": tp1,
                                     "total_tok_s": B * 128 / (tp1 + tdec), "method": "decode tok/s = B*127 / t(127 "
                                     "graph steps); prefill (users one at a time) reported separately"})
                for b in range(min(B, 4)):
                    _streams_add(S, f"batched/B{B}/s{seed}/u{b}", prompts[b], out[b].tolist(), 1.0, seed * 1000 + b)
                if rank == 0:
                    print("batched", B, seed, round(B * 127 / tdec, 1), flush=True)
                    _save_partial(R, tag)
                del bd
        except Exception:
            import traceback
            R["errors"].append(f"batched {B}: {traceback.format_exc()[-2000:]}")
            if rank == 0:
                print(R["errors"][-1], flush=True)
    # ------------------------------------------------------------- shared prompt, N worlds
    for N in plan.get("shared", []):
        try:
            m.alloc(N, 1000 + 64 + 16)
            torch.cuda.empty_cache()
            for seed in plan.get("shared_seeds", [4243, 4244]):
                P = rand_prompts(1, 1000, seed)[0]
                m.reset()
                bd = BatchDecoder(m, N, 1.0, seq0=seed * 1000)
                bd.lens.fill_(len(P))
                bd.capture()
                sync()
                tq = time.perf_counter()
                Pt = torch.tensor(P, device="cuda")
                m.reset(0)
                h = m.prefill(Pt, b=0, keep_hidden=False)
                m.fork(0, torch.arange(1, N, device="cuda"), len(P))
                z = m.logits(h[-1:]).expand(N, -1)
                bd.tok[:, 0] = SP.measure(z, bd.seq * 65536 + len(P), 1.0)
                bd.lens.fill_(len(P))
                out = bd.run(64)
                sync()
                wall = time.perf_counter() - tq
                R["shared"].append({"N": N, "seed": seed, "total_tok_s": N * 64 / wall, "wall_s": wall,
                                    "method": "one prefill of the 1000-token prompt, state forked into N worlds "
                                              "(copy), then N-user T=1 record decode; wall includes prefill"})
                for b in range(min(N, 4)):
                    _streams_add(S, f"shared/N{N}/s{seed}/u{b}", P, out[b].tolist(), 1.0, seed * 1000 + b)
                if rank == 0:
                    print("shared", N, seed, round(N * 64 / wall, 1), flush=True)
                    _save_partial(R, tag)
                del bd
        except Exception:
            import traceback
            R["errors"].append(f"shared {N}: {traceback.format_exc()[-2000:]}")
            if rank == 0:
                print(R["errors"][-1], flush=True)
    # ------------------------------------------------------------- TTFT
    for L in plan.get("ttft", []):
        try:
            m.alloc(1, L + 64)
            torch.cuda.empty_cache()
            full = text_ids(tok, "wikitext", L * (plan.get("ttft_reps", 5) + 2))
            ts = []
            for r in range(plan.get("ttft_reps", 5) + 1):
                ids = full[r * L:(r + 1) * L]
                if len(ids) < L:
                    break
                m.reset()
                sync()
                tq = time.perf_counter()
                h = m.prefill(torch.tensor(ids, device="cuda"), b=0, keep_hidden=False)
                t0_ = SP.measure(m.logits(h[-1:]), torch.tensor([L], device="cuda"), 0.0)
                int(t0_)
                sync()
                if r > 0:
                    ts.append(time.perf_counter() - tq)
            R["ttft"].append({"ctx": L, "median_s": statistics.median(ts), "runs_s": ts,
                              "attention": "DSA top-%s (indexer)" % m.spec["layers"][0]["mixer"]["indexer"]["topk"]
                              if m.spec["layers"][0]["mixer"].get("indexer") else "dense"})
            if rank == 0:
                print("ttft", L, ts, flush=True)
                _save_partial(R, tag)
        except Exception:
            import traceback
            R["errors"].append(f"ttft {L}: {traceback.format_exc()[-2000:]}")
    R["streams"] = S
    R["wall_s"] = time.time() - t0
    R["mem_peak_gb_rank0"] = torch.cuda.max_memory_allocated() / 1e9
    R["symm_buffers"] = len(PB._SYMM["buf"])
    R["symm_ok"] = PB._SYMM["ok"]
    return R
