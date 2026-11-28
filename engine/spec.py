"""Generic exact speculative decoder over the engine core (any model the adapter builds).

Proposers (all generic, any model):
  mtp     the model's own MTP head (if the adapter found one): a chain of depth D, each draft = the record
          measurement of the head's own perturbed scores (Gumbel-coupled, exactness never depends on it).
  suffix  whole-context suffix lookup (lane S3): longest suffix (<= maxn tokens) of the committed text that occurred
          before; propose the C tokens that followed its latest occurrence.  Host side, between graph replays.
  draft   (not yet) a same-tokenizer draft model built by the same engine.
  echo    (I1, E/EW) the last pass's logits re-measured under the upcoming record field; free, any model (_fill_echo).
Tree = root + one chain per proposer (the generic rule; depths chosen by rule(), see FINDINGS / API.txt).
Verify: every row's target record measurement; accept the deepest node whose whole root path matches
(token == parent's measurement); commit the path in every block (recurrent blocks re-walk it, attention copies
KV); emit path tokens + the bonus measurement.  Every emitted token = the target's record measurement at its own
prefix -> greedy == plain greedy, T>0 == exact sample (23-bit record), independent of the proposers.
One CUDA graph per pass: verify + accept + commit + MTP catch-up + MTP chain.
"""
import time

import numpy as np
import torch

import blocks as Bk
from ctx import RowCtx, TreeShape, chain
from record import gumbel_argmax
from dev import DEV, CUDA, sync  # noqa: F401


def measure(z, rid, T):
    if T == 0:
        return z.float().argmax(-1)
    if not z.is_cuda:  # CPU reference path: the same 23-bit field in float64
        from record import gumbel_ref
        G = gumbel_ref(rid.long()[:, None], torch.arange(z.shape[-1], device=z.device)[None])
        return (z.double() / T + G).argmax(-1)
    return gumbel_argmax(z, rid.to(torch.int32), T)


COMPILE = None  # default torch.compile mode for captured passes (set by callers / features)


class Suffix:
    """Whole-context suffix index: for n = maxn..1 the latest earlier position of every n-gram."""

    def __init__(self, maxn=4):
        self.maxn = maxn
        self.toks = []
        self.idx = [dict() for _ in range(maxn + 1)]

    def extend(self, toks):
        for t in toks:
            self.toks.append(int(t))
            L = len(self.toks)
            # register n-grams ending at L-2 (so the continuation token at L-1 exists)
            for n in range(1, self.maxn + 1):
                e = L - 1
                if e - n < 0:
                    break
                self.idx[n][tuple(self.toks[e - n:e])] = e  # continuation starts at e

    def propose(self, C):
        L = len(self.toks)
        for n in range(min(self.maxn, L), 0, -1):
            j = self.idx[n].get(tuple(self.toks[L - n:]))
            if j is not None:
                out = self.toks[j:j + C]
                # loop extrapolation (S3): a match running into the end continues the repeated block
                while len(out) < C:
                    out += out[:C - len(out)] if out else []
                    if not out:
                        break
                return out[:C], n
        return [], 0


class SpecEngine:
    @staticmethod
    def rows_for(m, D=3, C=8, W=1, J=0, Dd=0, E=0, EW=1, **kw):
        d = D if m.mtp is not None else 0
        return 1 + d * W + C + J + Dd + E * EW

    def __init__(self, m, D=3, C=8, W=1, T=0.0, uid=0, mtp_hidden="final", B=1, dvocab=None, J=0, draft=None,
                 Dd=0, Wobs=1, mask_ids=(), E=0, EW=1, SN=4, in_graph_suffix=False):
        self.m, self.T, self.B = m, T, B
        # record sequence id lives on the device so a captured graph honours per-request seeds (T27 BUG-001)
        self.uid_t = torch.full((B,), int(uid), dtype=torch.long, device=DEV)
        # banned token ids (e.g. stop tokens under min_tokens = max_tokens, as the competitors run the benchmark):
        # their logits are -inf for the target AND the proposers -> exact sampling of the masked distribution
        self.mask = None
        if mask_ids:  # per vocabulary size (full head, draft vocab), fixed tensors: no data-dependent ops in graphs
            ids = sorted(int(i) for i in mask_ids)
            sizes = {m.V, dvocab or m.V} | ({draft.V} if draft is not None else set())
            self.mask = {n: torch.tensor([i for i in ids if i < n] or [0], dtype=torch.long, device=DEV)
                         for n in sizes}
            self.mask_any = {n: any(i < n for i in ids) for n in sizes}
        # draft vocabulary: the MTP head proposes from token ids [0, dvocab) only (BPE ids are ~frequency ordered);
        # a proposer-side saving of LM-head bytes per draft step -- the verifier always measures the full vocabulary
        self.dhead = m.head if not dvocab or dvocab >= m.V else m.draft_head(dvocab)
        self.D = D if m.mtp is not None else 0
        self.C = C
        self.W = W if self.D else 1
        self.Wobs = Wobs if self.D else 1  # candidates kept for observation (online policy), not placed in the tree
        par = [-1]
        par += [i for i in range(self.D)]  # rows 1..D: mtp chain (top-1 at every depth)
        self.sib_rows = []
        for i in range(1, self.D + 1):  # W-1 siblings per depth (next-best of the same head logits: free rows)
            for _ in range(self.W - 1):
                self.sib_rows.append(len(par))
                par.append(i - 1)
        if C:
            s0 = len(par)
            par += [0] + [s0 + i for i in range(C - 1)]
        # Jacobi chain (lane Z1): J rows from the root holding the previous pass's record measurements as guesses
        self.J = J
        self.jac_rows = []
        for i in range(J):
            self.jac_rows.append(len(par))
            par.append(0 if i == 0 else self.jac_rows[-2])
        # same-tokenizer draft model (any architecture the adapter builds, recurrent or not): a chain of Dd rows
        self.dm = draft if (draft is not None and Dd) else None
        self.Dd = Dd if self.dm is not None else 0
        self.dr_rows = []
        for i in range(self.Dd):
            self.dr_rows.append(len(par))
            par.append(0 if i == 0 else self.dr_rows[-2])
        # amplitude-echo chain (lane I1): E depths x EW candidates per depth.  Drafts are written host-side between
        # passes: the LAST pass's target logits at the row that covered each position, re-measured under THIS
        # position's record field (the acceptance-optimal proposal under a point-estimate posterior over logits;
        # see _fill_echo).  No model eval, no training, any model.
        self.E = E
        self.EW = EW if E else 1
        self.SN = SN
        self.echo_rows = []
        self.echo_sib = []
        for i in range(1, self.E + 1):
            base = 0 if i == 1 else self.echo_rows[-1]
            self.echo_rows.append(len(par))
            par.append(base)
            sibs = []
            for _ in range(self.EW - 1):
                sibs.append(len(par))
                par.append(base)
            self.echo_sib.append(sibs)
        self.shape = TreeShape(par)
        self.N = self.shape.N
        self.ML = self.shape.MAXL
        self.mtp_rows = list(range(1, 1 + self.D))
        s0 = 1 + self.D + len(self.sib_rows)
        self.suf_rows = list(range(s0, s0 + C))
        # rep[d] = earliest row at tree depth d (the chain row; siblings share the depth): its logits estimate the
        # distribution predicting the token at lens + d + 1.
        self.rep = {}
        for i, dd in enumerate(self.shape.dep.tolist()):
            self.rep.setdefault(dd, i)
        self.repmax = max(self.rep)
        # esrc[l][dd] = the row at tree depth dd sharing the longest root path with row l (ties: earliest row): after
        # a pass that accepted up to leaf l, its logits are the least-wrongly-conditioned estimate for that depth.
        anc = [[i] for i in range(self.N)]
        for i in range(1, self.N):
            anc[i] = anc[par[i]] + [i]
        bydep = {}
        for i, dd in enumerate(self.shape.dep.tolist()):
            bydep.setdefault(dd, []).append(i)
        self.esrc = []
        for l in range(self.N):
            al = set(anc[l])
            self.esrc.append({dd: max(rows, key=lambda r: (sum(a in al for a in anc[r]), -r))
                              for dd, rows in bydep.items()})
        self.esrc_maxdep = max(bydep)
        self.esrc_dense = torch.full((self.N, self.esrc_maxdep + 1), -1, dtype=torch.long, device=DEV)
        for l, mp in enumerate(self.esrc):
            for dd, row in mp.items():
                self.esrc_dense[l, dd] = row
        self.gsuf = bool(in_graph_suffix and C and B == 1 and CUDA)
        self.histlen = 16384
        self.hist = torch.zeros(self.histlen, dtype=torch.long, device=DEV) if self.gsuf else None
        self.keepz = bool(E)  # OnlineTree sets it on echo-free shapes too, so a switch hands fresh logits over
        self.zfrom = None  # engine whose last pass's logits feed this engine's next echo fill (set by OnlineTree)
        self.zleaf = None
        self.zlast = None  # (B*N, V) logits of the previous pass's tree rows
        self.zlens = None  # (B,) committed lengths those logits were measured at
        self.zok = False
        dev = DEV
        self.tok = torch.zeros(B, self.N, dtype=torch.long, device=dev)
        self.lens = torch.zeros(B, dtype=torch.int32, device=dev)
        self.em = torch.zeros(B, self.ML, dtype=torch.long, device=dev)
        self.alen = torch.zeros(B, dtype=torch.int32, device=dev)
        self.cand = torch.zeros(B, max(self.D, 1), max(self.Wobs, self.W, 2) - 1, dtype=torch.long, device=dev)
        self.mtp_hidden = mtp_hidden
        if self.D or self.Dd:
            self.cu_shape = chain(self.ML)
            self.one = chain(1)
        if self.Dd:
            self.dchains = [chain(i) for i in range(1, self.Dd + 1)]
        self.graph = None
        self.stats = {"passes": 0, "acc": []}

    # ------------------------------------------------------------------ in-graph body
    @property
    def uid(self):
        return int(self.uid_t[0])

    @uid.setter
    def uid(self, v):
        self.uid_t.fill_(int(v))

    def _rid(self, pos):
        """pos (B,) or (B*N,) absolute positions -> record ids (record.rid_of: (seq mod 2^11) * 2^21 + pos)."""
        u = self.uid_t if pos.shape[0] == self.B else self.uid_t.repeat_interleave(pos.shape[0] // self.B)
        return (u.long() & 2047) * (1 << 21) + pos.long()  # = record.rid_of (exp_x1/record may shadow record)

    def _ban(self, z):
        if self.mask is not None and self.mask_any.get(z.shape[1], False):
            z = z.index_fill(1, self.mask[z.shape[1]], float("-inf"))
        return z

    def _measure_w(self, z, pos):
        """record measurement at absolute position pos (B,) + the next W-1 candidates of the same scores."""
        z = self._ban(z)
        rid = self._rid(pos)
        Wc = max(self.W, self.Wobs)
        if z.is_cuda:
            from record import gumbel_topk
            tk = gumbel_topk(z, rid, self.T, Wc)
            d = tk[:, 0]
            return d, (tk[:, 1:] if Wc > 1 else None)
        d = measure(z, rid, self.T)
        if Wc == 1:
            return d, None
        if self.T == 0:
            sc = z.float()
        else:
            from record import gumbel_ref
            V = z.shape[-1]
            G = gumbel_ref(rid[:, None], torch.arange(V, device=z.device)[None]).float()
            sc = z.float() / self.T + G
        tk = sc.topk(Wc, -1).indices
        keep = tk != d[:, None]
        order = torch.argsort((~keep).int(), dim=1, stable=True)
        return d, tk.gather(1, order)[:, :Wc - 1]

    def _mtp_draft(self, hl, newl):
        """hl (B, d): head output at the last catch-up row (position newl - 1); returns drafts (B, D) for positions
        newl+1.., siblings (B, D, W-1) or None."""
        m, B = self.m, self.B
        ds, ss = [], []
        d, sb = self._measure_w(Bk.LINEAR(hl, self.dhead), newl + 1)
        ds.append(d)
        ss.append(sb)
        hp = hl
        for i in range(2, self.D + 1):
            c1 = RowCtx.tree(self.one, newl + (i - 2), B)
            h1 = m.mtp.tree(d[:, None], hp, c1)
            c1.set_accept(torch.zeros(B, dtype=torch.long, device=DEV))
            m.mtp.commit(c1)
            d, sb = self._measure_w(Bk.LINEAR(h1, self.dhead), newl + i)
            ds.append(d)
            ss.append(sb)
            hp = h1
        sib = torch.stack(ss, 1) if ss[0] is not None else None  # (B, D, Wc-1)
        if sib is not None and self.Wobs > 1:
            self.cand[:, :self.D, :sib.shape[2]] = sib  # counterfactual candidates for the online policy
        return torch.stack(ds, 1), (sib[:, :, :self.W - 1].contiguous() if self.W > 1 else None)

    def _draft_chain(self, ap, alen, bonus):
        """draft model: commit the rows the target just processed (root..leaf, alen valid), then Dd tree passes
        over [bonus, d1 .. d_{i-1}] from its committed state (never mutated by drafting -> no rollback needed)."""
        dm, B = self.dm, self.B
        lens0 = self.lens.clone()
        ctx = RowCtx.tree(self.cu_shape, lens0, B)
        dm.tree(self.tok.gather(1, ap), ctx)
        ctx.set_accept((alen - 1).long())
        dm.commit(ctx)
        newl = lens0 + alen
        seq = bonus[:, None]
        for i in range(1, self.Dd + 1):
            c = RowCtx.tree(self.dchains[i - 1], newl, B)
            h = dm.tree(seq, c).view(B, i, -1)[:, -1]
            d = measure(self._ban(dm.logits(h)), self._rid(newl.long() + i), self.T)
            seq = torch.cat([seq, d[:, None]], 1)
        self.tok[:, self.dr_rows[0]:self.dr_rows[0] + self.Dd] = seq[:, 1:]

    def _draft_start(self, P, t0):
        """prefill the draft model on the prompt (+ first token handled as root of pass 1)."""
        dm = self.dm
        dm.reset(0)
        dm.prefill(P, b=0, keep_hidden=False)
        L = P.shape[0]
        newl = torch.full((self.B,), L, dtype=torch.int32, device=DEV)
        seq = t0.view(1, 1)
        for i in range(1, self.Dd + 1):
            c = RowCtx.tree(self.dchains[i - 1], newl, self.B)
            h = dm.tree(seq, c).view(self.B, i, -1)[:, -1]
            d = measure(self._ban(dm.logits(h)), self._rid(newl.long() + i), self.T)
            seq = torch.cat([seq, d[:, None]], 1)
        self.tok[:, self.dr_rows[0]:self.dr_rows[0] + self.Dd] = seq[:, 1:]

    def _write_drafts(self, drafts, sibs):
        self.tok[:, 1:1 + self.D] = drafts
        if sibs is not None:
            self.tok[:, self.sib_rows[0]:self.sib_rows[0] + len(self.sib_rows)] = sibs.reshape(self.B, -1)

    def _suffix_body(self, em, lens0, alen):
        """in-graph whole-context suffix lookup for batch 1.  The host dictionary version is exact but forces a
        Python/CPU proposal update between replays; this scans at most 16k positions x SN tokens on GPU, which is
        tiny next to a large-model pass and is captured in the same CUDA graph."""
        H, C = self.histlen, self.C
        j = torch.arange(self.ML, device=DEV)
        validw = j < alen[0].long()
        pos = (lens0[0].long() + 1 + j).clamp(0, H - 1)
        old = self.hist[pos]
        new = torch.where(validw, em[0], old)
        self.hist[pos] = new
        Lroot = lens0[0].long() + alen[0].long()  # absolute position of the next root token
        Lcur = Lroot + 1                          # committed tokens occupy [0, Lcur)
        ep = torch.arange(H, device=DEV)
        coff = torch.arange(C, device=DEV)
        best = torch.zeros(C, dtype=torch.long, device=DEV)
        for n in range(1, self.SN + 1):
            off = torch.arange(n, device=DEV)
            tpos = (Lroot - n + 1 + off).clamp(0, H - 1)
            target = self.hist[tpos]
            spos = (ep[:, None] - n + off[None, :]).clamp(0, H - 1)
            cand = self.hist[spos]
            match = (cand == target[None, :]).all(1)
            ok = match & (ep >= n) & (ep < Lcur) & (Lroot - n + 1 >= 0)
            anyok = ok.any()
            eend = torch.where(ok, ep, torch.zeros_like(ep)).max()
            period = (Lcur - eend).clamp(min=1)
            prop = self.hist[(eend + coff % period).clamp(0, H - 1)]
            best = torch.where(anyok, prop, best)
        s0 = self.suf_rows[0]
        self.tok[0, s0:s0 + C] = best

    def _echo_body(self, z, leaf, lens0, alen):
        """in-graph echo fill: the source row is tensor-selected from this pass's tree, so next-pass echo drafting
        costs no host synchronisation or eager launch stream (the original lane-I1 bottleneck)."""
        B, E, EW = self.B, self.E, self.EW
        if not hasattr(self, "_echo_rows_t"):
            self._echo_rows_t = torch.tensor(self.echo_rows, device=DEV)
            self._echo_sib_t = (torch.tensor([r for sb in self.echo_sib for r in sb], device=DEV) if EW > 1 else None)
            self._echo_depth = torch.arange(1, E + 1, device=DEV)
        dd = alen.long()[:, None] + self._echo_depth[None, :] - 1
        valid = (dd >= 0) & (dd <= self.esrc_maxdep)
        dc = dd.clamp(0, self.esrc_maxdep)
        src = self.esrc_dense[leaf.long()[:, None], dc]
        valid &= src >= 0
        flat = torch.arange(B, device=DEV)[:, None] * self.N + src.clamp(min=0)
        sc = z[flat].float()
        sc = torch.where(valid[:, :, None], sc, torch.zeros_like(sc))
        newl = lens0.long() + alen.long()
        pos = newl[:, None] + self._echo_depth[None, :]
        rid = ((self.uid_t[:, None] & 2047) * (1 << 21) + pos).reshape(-1).long()
        from record import gumbel_topk
        top = gumbel_topk(sc.reshape(B * E, -1), rid, self.T, EW).view(B, E, EW)
        self.tok[:, self._echo_rows_t] = top[:, :, 0]
        if self._echo_sib_t is not None:
            self.tok[:, self._echo_sib_t] = top[:, :, 1:].reshape(B, -1)

    def _mtp_chain(self, tok_next, hid, lens0, alen):
        """catch-up rows (tok_next (B, ML), hid (B*ML, d)) at lens0, alen valid; then the draft chain."""
        m, B = self.m, self.B
        ctx = RowCtx.tree(self.cu_shape, lens0, B)
        h = m.mtp.tree(tok_next, hid, ctx)  # (B*ML, d)
        leaf = (alen - 1).long()
        ctx.set_accept(leaf)
        m.mtp.commit(ctx)
        hl = h.view(B, self.ML, -1)[torch.arange(B, device=DEV), leaf]  # (B, d)
        return self._mtp_draft(hl, lens0 + alen)

    def _body(self):
        m, B, N, T = self.m, self.B, self.N, self.T
        lens0 = self.lens.clone()
        ctx = RowCtx.tree(self.shape, self.lens, B)
        h = m.tree(self.tok, ctx)
        z = self._ban(m.logits(h))
        if self.keepz:  # keep this pass's logits for the next pass's echo drafts (graph-pool tensor on CUDA)
            self.zlast = z
            self.zlens = self.lens.clone()
        pred = measure(z, self._rid(ctx.pos.reshape(-1) + 1), T).view(B, N)
        par = ctx.par.long().clamp(min=0)
        ok = self.tok == pred.gather(1, par)
        ok[:, 0] = True
        pok = ok.gather(1, ctx.paths.reshape(B, -1).long()).view(B, N, self.ML).all(-1)
        score = pok.long() * ((self.shape.dep[None] + 1) * 4096) - torch.arange(N, device=DEV)[None]
        leaf = score.argmax(1)
        if self.keepz:
            self.zleaf = leaf.clone()
        ctx.set_accept(leaf)
        bonus = pred.gather(1, leaf[:, None])[:, 0]
        m.commit(ctx)
        alen = ctx.acc_len
        ap = ctx.acc_path.long()  # (B, ML)
        nxt = torch.cat([self.tok.gather(1, ap[:, 1:]), bonus[:, None]], 1)  # (B, ML) candidates
        j = torch.arange(self.ML, device=DEV)[None]
        em = torch.where(j < (alen[:, None] - 1), nxt, bonus[:, None])
        self.em.copy_(em)
        self.alen.copy_(alen)
        if self.D:
            hsrc = h if self.mtp_hidden == "final" else m.xpre
            hid = hsrc.view(B, N, -1).gather(1, ap[:, :, None].expand(-1, -1, hsrc.shape[-1])).reshape(B * self.ML, -1)
            drafts, sibs = self._mtp_chain(em, hid, lens0, alen)
            self._write_drafts(drafts, sibs)
        if self.Dd:
            self._draft_chain(ap, alen, bonus)
        if self.J:
            jr = self.jac_rows
            jp = pred[:, jr[0]:jr[0] + self.J]  # measurement at Jacobi row i (1-based) -> token at lens + i + 1
            k = torch.arange(1, self.J + 1, device=DEV)[None]
            src = alen.long()[:, None] + k - 2  # 0-based index of row i = a + k - 1
            ok_ = src < self.J
            self.tok[:, jr[0]:jr[0] + self.J] = torch.where(ok_, jp.gather(1, src.clamp(max=self.J - 1)), 0)
        self.lens.add_(alen)
        self.tok[:, 0] = bonus
        if self.gsuf:
            self._suffix_body(em, lens0, alen)
        if self.E and CUDA:
            self._echo_body(z, leaf, lens0, alen)

    # ------------------------------------------------------------------ graph
    def _blocks(self):
        bl = list(self.m.blocks())
        if self.dm is not None:
            bl += list(self.dm.blocks())
        return bl

    def _save(self):
        sv = [self.tok.clone(), self.lens.clone()]
        for blk in self._blocks():
            if hasattr(blk, "S"):
                sv += [blk.S.clone(), blk.cs.clone()]
        return sv

    def _restore(self, sv):
        self.tok.copy_(sv[0])
        self.lens.copy_(sv[1])
        i = 2
        for blk in self._blocks():
            if hasattr(blk, "S"):
                blk.S.copy_(sv[i])
                blk.cs.copy_(sv[i + 1])
                i += 2

    def capture(self, use_graph=True, compile=None):
        """compile: None/False eager kernels; a torch.compile mode string fuses the elementwise glue (norms, RoPE,
        gates, conv windows) between the GEMM / attention / recurrence kernels."""
        compile = compile if compile is not None else COMPILE
        body = self._body
        if compile:
            import torch._dynamo as _dyn
            _dyn.config.cache_size_limit = 512
            _dyn.config.accumulated_cache_size_limit = 4096
            body = torch.compile(self._body, fullgraph=False, dynamic=False, mode=compile)
        self._run = body
        if not CUDA:  # CPU: eager passes, no graphs
            self.graph = None
            return
        sv = self._save()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3 if compile else 2):
                body()
        torch.cuda.current_stream().wait_stream(s)
        self._restore(sv)
        if use_graph:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                body()
            self._restore(sv)
        del sv

    def prepare(self, prompt):
        """capture the pass graph once (needs a prompt to size the warm-up state)."""
        if self.graph is None:
            self.start(prompt)
            self.capture()

    def step(self):
        if self.graph is not None:
            self.graph.replay()
        else:
            getattr(self, "_run", self._body)()
        self.zok = True  # zlast / zlens now hold this generation's pass (rewritten in place on graph replay)
        self.zfrom = None

    # ------------------------------------------------------------------ host loop
    @torch.no_grad()
    def start(self, prompt):
        """Prefill user 0 with prompt (list of ids); sample the first token; prime MTP drafts."""
        m, T = self.m, self.T
        P = torch.tensor(prompt, dtype=torch.long, device=DEV)
        L = len(prompt)
        m.reset(0)
        self.zok = False  # echo estimates belong to the previous generation (tensors kept: CUDA graph-pool refs)
        h = m.prefill(P, b=0, keep_hidden=self.D > 0)
        z = self._ban(m.logits(h[-1:]))
        t0 = measure(z, self._rid(torch.full((self.B,), L, device=DEV))[:1], T)
        self.lens.fill_(L)
        self.tok.zero_()
        self.tok[:, 0] = t0
        if self.D:
            if self.mtp_hidden != "final":
                raise NotImplementedError
            nxt = torch.cat([P[1:], t0])
            hl = m.mtp.prefill(nxt, h, b=0)
            drafts, sibs = self._mtp_draft(hl, self.lens.clone())
            self._write_drafts(drafts, sibs)
        if self.Dd:
            self._draft_start(P, t0)
        self.out = [int(t0)]
        self.suf = Suffix(self.SN)
        self.suf.extend(list(prompt) + self.out)
        if self.gsuf:
            self.hist.zero_()
            pp = torch.tensor(list(prompt) + self.out, dtype=torch.long, device=DEV)
            self.hist[:pp.numel()] = pp
        self._fill_suffix()
        self._fill_echo()

    def _fill_suffix(self):
        if not self.C or (self.gsuf and CUDA and self.graph is not None):
            return
        prop, n = self.suf.propose(self.C)
        row = np.zeros(self.C, dtype=np.int64)
        if prop:
            row[:len(prop)] = prop
        self.tok[0, self.suf_rows[0]:self.suf_rows[0] + self.C].copy_(torch.from_numpy(row), non_blocking=True)

    def _fill_echo(self):
        if self.E and CUDA and self.graph is not None and self.zfrom is None:
            return  # captured into the pass graph by _echo_body; cross-shape handoff still needs one host fill
        """Amplitude echo: draft row at depth d holds the token at absolute position lens + d.  The previous pass
        measured target logits z at the tree row whose position was lens + d - 1 (its own measurement was the
        committed token, its logits the target's best estimate of this position).  Re-measuring that estimate
        under THIS position's record field G(rid) -- the field is deterministic and known in advance -- gives
        argmax(z_hat/T + G): the proposal that maximises P(acceptance) under a point-estimate posterior on z.
        Sibling rows take the next-best scores (EW candidates per depth).  When no pass has covered the position
        yet (zhat = 0) the T>0 guess is the pure-field maximum -- still a free, exact proposal."""
        if not self.E:
            return
        from record import gumbel_ref
        src = self.zfrom if self.zfrom is not None else self
        V, E, EW = self.m.V, self.E, self.EW
        have_z = src.zlast is not None and src.zlens is not None and src.zok
        lens = self.lens.tolist()
        if have_z:
            zl = src.zlens.tolist()
            zf = src.zleaf.tolist() if src.zleaf is not None else [0] * self.B
        uids = self.uid_t.tolist()
        ar = torch.arange(V, device=DEV)
        rows_t = torch.tensor(self.echo_rows, device=DEV)
        sib_t = torch.tensor([r for sb in self.echo_sib for r in sb], device=DEV) if EW > 1 else None
        for b in range(self.B):
            Lnew = lens[b]
            idx, ok = [], []
            for d in range(1, E + 1):
                i = src.esrc[zf[b]].get(Lnew + d - 1 - zl[b]) if have_z else None
                idx.append(b * src.N + (i if i is not None else 0))
                ok.append(i is not None)
            if any(ok):
                sc = src.zlast[torch.tensor(idx, device=DEV)].float()
                if not all(ok):
                    sc[~torch.tensor(ok, device=DEV)] = 0.0
            else:
                sc = torch.zeros(E, V, device=DEV)
            if self.T != 0:
                rid = torch.tensor([(uids[b] & 2047) * (1 << 21) + Lnew + d for d in range(1, E + 1)], device=DEV)
                sc = sc / self.T + gumbel_ref(rid[:, None], ar[None, :]).float()
            if self.mask is not None and self.mask_any.get(V, False):
                sc = sc.index_fill(1, self.mask[V], float("-inf"))
            top = sc.topk(EW, -1).indices  # (E, EW)
            self.tok[b, rows_t] = top[:, 0]
            if sib_t is not None:
                self.tok[b, sib_t] = top[:, 1:].reshape(-1)

    @torch.no_grad()
    def generate(self, prompt, n_out, on_tokens=None, stop_ids=()):
        """on_tokens(list_of_new_ids) is called after every pass (streaming); generation stops at n_out tokens or
        when a token in stop_ids is emitted (stop_ids=() for benchmarks: ignore EOS)."""
        sync()
        t0 = time.perf_counter()
        self.start(prompt)
        sync()
        t1 = time.perf_counter()
        passes, accs = 0, []
        stop = set(stop_ids)
        if on_tokens:
            on_tokens(list(self.out))
        while len(self.out) < n_out and not (stop and stop.intersection(self.out)):
            self.step()
            a = int(self.alen[0])
            e = self.em[0, :a].tolist()
            if on_tokens:
                on_tokens(e)
            self.out += e
            if not self.gsuf:
                self.suf.extend(e)
            self._fill_suffix()
            self._fill_echo()
            passes += 1
            accs.append(a)
        sync()
        t2 = time.perf_counter()
        out = self.out[:n_out]
        ntok = min(len(self.out), n_out) - 1
        return {"out": out, "prefill_s": t1 - t0, "decode_s": t2 - t1, "passes": passes,
                "tok_per_pass": ntok / max(passes, 1), "decode_tok_s": ntok / (t2 - t1), "acc_hist": accs}


class AdaptiveSpec:
    """Generic online depth rule (no per-model tuning): one captured graph per MTP depth D in Ds (same W, C).  After
    every pass the accepted MTP depth updates per-depth conditional acceptance counts; p_i = P(draft i accepted | i-1
    accepted) with a pseudo-count prior pulling depth i toward depth i-1's estimate.  Pass times t(D) are measured
    online (EMA).  Next pass uses argmax_D (1 + sum_{d<=D} prod_{i<=d} p_i + s) / t(D), s = recent suffix gain.
    Models without an MTP head degrade to one engine (suffix chain only)."""

    def __init__(self, m, Ds=(1, 2, 3, 4, 5, 6), W=1, C=8, T=0.0, uid=0, prior=4.0):
        Ds = list(Ds) if m.mtp is not None else [0]
        self.E = {D: SpecEngine(m, D=D, C=C, W=W, T=T, uid=uid) for D in Ds}
        self.Ds, self.m, self.T = Ds, m, T
        self.Dmax = max(Ds)
        self.hit = [0.0] * (self.Dmax + 2)   # hit[i]: times draft i was accepted
        self.tri = [0.0] * (self.Dmax + 2)   # tri[i]: times draft i was offered with drafts 1..i-1 accepted
        self.t = {D: None for D in Ds}
        self.prior = prior
        self.cur = Ds[min(2, len(Ds) - 1)]
        self.log = []

    def capture(self, prompt):
        for E in self.E.values():
            E.start(prompt)
            E.capture()

    def p(self):
        ps, prev = [], 0.7
        for i in range(1, self.Dmax + 1):
            v = (self.hit[i] + self.prior * prev) / (self.tri[i] + self.prior)
            ps.append(v)
            prev = v
        return ps

    def choose(self):
        ps = self.p()
        best, arg = -1, self.cur
        for D in self.Ds:
            e, c = 1.0, 1.0
            for i in range(D):
                c *= ps[i]
                e += c
            t = self.t[D]
            if t is None:  # unmeasured: linear model from measured neighbours, else optimistic
                known = [(d, x) for d, x in self.t.items() if x is not None]
                if len(known) >= 2:
                    (d0, x0), (d1, x1) = sorted(known)[:1] + sorted(known)[-1:]
                    t = x0 + (x1 - x0) * (D - d0) / max(d1 - d0, 1)
                elif known:
                    t = known[0][1] * (1 + 0.05 * (D - known[0][0]))
                else:
                    t = 1.0
            if e / t > best:
                best, arg = e / t, D
        return arg

    def _switch(self, a, b):
        Ea, Eb = self.E[a], self.E[b]
        Eb.lens.copy_(Ea.lens)
        Eb.tok.zero_()
        Eb.tok[:, 0] = Ea.tok[:, 0]
        k = min(a, b)
        if k:
            Eb.tok[:, 1:1 + k] = Ea.tok[:, 1:1 + k]
        Eb.out, Eb.suf = Ea.out, Ea.suf

    @torch.no_grad()
    def generate(self, prompt, n_out):
        E = self.E[self.cur]
        sync()
        t0 = time.perf_counter()
        E.start(prompt)
        E._last_drafts = E.tok[0, 1:1 + self.cur].tolist() if self.cur else []
        sync()
        t1 = time.perf_counter()
        passes, hist = 0, []
        while len(E.out) < n_out:
            ts = time.perf_counter()
            E.step()
            a = int(E.alen[0])
            leaf_path = E.em  # noqa
            e = E.em[0, :a].tolist()
            te = time.perf_counter() - ts
            D = self.cur
            # accepted MTP-chain depth: the leaf is on the MTP main chain iff the emitted drafts equal its rows
            md = 0
            if D:
                drafts = E._last_drafts
                for i in range(min(a - 1, D)):
                    if drafts[i] == e[i]:
                        md += 1
                    else:
                        break
                for i in range(1, D + 1):
                    if i <= md + 1:
                        self.tri[i] += 1
                    if i <= md:
                        self.hit[i] += 1
            self.t[D] = te if self.t[D] is None else 0.8 * self.t[D] + 0.2 * te
            E.out += e
            E.suf.extend(e)
            nD = self.choose() if D else D
            if nD != D:
                self._switch(D, nD)
                E = self.E[nD]
                self.cur = nD
            E._last_drafts = E.tok[0, 1:1 + nD].tolist() if nD else []
            E._fill_suffix()
            E._fill_echo()
            passes += 1
            hist.append((D, a))
        sync()
        t2 = time.perf_counter()
        ntok = min(len(E.out), n_out) - 1
        return {"out": E.out[:n_out], "prefill_s": t1 - t0, "decode_s": t2 - t1, "passes": passes,
                "tok_per_pass": ntok / max(passes, 1), "decode_tok_s": ntok / (t2 - t1), "hist": hist,
                "p": self.p(), "t_ms": {d: (x or 0) * 1e3 for d, x in self.t.items()}}


class OnlineTree:
    """THE GENERIC TREE RULE (no per-model tuning).  Candidate shapes: MTP depth D in Ds x siblings W in Ws (+ the
    suffix chain C and Jacobi chain J, fixed).  One CUDA graph per shape, each timed once at capture on this GPU
    (t(D, W): a hardware calibration, not a model fit).  Online, from every pass's exact emitted tokens (which are the
    target's own measurements at every depth they cover, whichever branch was accepted):
        p_d   = P(main draft at depth d correct | depths < d correct)           (Beta prior toward p_{d-1})
        s_d,k = P(true token = rank-k candidate | main wrong at depth d)         (prior s_{d,k-1} / 2 when unseen)
    E(D, W) = 1 + sum_{d<=D} prod_{i<d} p_i * (p_d + (1 - p_d) * sum_{k=2..W} s_{d,k});  next shape = argmax E / t.
    Models without an MTP head: one shape (suffix + Jacobi chains)."""

    def __init__(self, m, Ds=(2, 3, 4, 5, 6), Ws=(1, 2, 3), C=8, J=0, T=0.0, uid=0, prior=4.0, dvocab=None,
                 start=(3, 2), Cs=None, mask_ids=(), E=0, EW=1, Es=None, SN=4, in_graph_suffix=False):
        if m.mtp is None:
            Ds, Ws = (0,), (1,)
        Cs = tuple(Cs) if Cs else ((0, C) if C else (0,))
        C = max(Cs)
        # echo chain lengths: by default the rule decides per pass whether the echo rows pay for themselves
        Es = tuple(Es) if Es is not None else ((0, E) if E else (0,))
        self.cfgs = [(D, W, c, e) for D in Ds for W in Ws for c in Cs for e in Es]
        self.E = {c: SpecEngine(m, D=c[0], W=c[1], C=c[2], J=J, T=T, uid=uid, dvocab=dvocab, Wobs=max(Ws),
                             mask_ids=mask_ids, E=c[3], EW=EW, SN=SN, in_graph_suffix=in_graph_suffix)
                  for c in self.cfgs}
        if max(Es):
            for e in self.E.values():
                e.keepz = True
        # echo value: EMA of the tokens the echo chain reaches beyond the MTP tree on passes that place it
        # (optimistic start); re-explored when no echo shape ran for 16 passes
        self.egain = 2.0
        self.elast = 0
        self.npass = 0
        # suffix-chain value, learned per (suffix length C, lookup match length n): EMA of the extra tokens it adds;
        # optimistic start + every 8th matched pass explores the suffix rows (the value is otherwise never re-learned)
        self.sgain = {(c, n): 2.0 for c in Cs for n in range(0, 9)}
        self.nmatch = 0
        self.mlen = 0
        self.m, self.T, self.C = m, T, C
        self.Dmax, self.Wmax = max(Ds), max(Ws)
        self.hit = [0.0] * (self.Dmax + 2)
        self.tri = [0.0] * (self.Dmax + 2)
        self.miss = [0.0] * (self.Dmax + 2)
        self.rk = [[0.0] * (self.Wmax + 2) for _ in range(self.Dmax + 2)]
        self.prior = prior
        st = (start[0], start[1], 0, max(Es))
        self.cur = st if st in self.E else self.cfgs[0]
        self.t = {}
        self.N = max(e.N for e in self.E.values())
        self.D, self.W = "online", "online"
        self.h = 0.0
        self.he = {e: 0.0 for e in Es}  # host overhead per pass by echo length (echo fill runs on the host)

    @staticmethod
    def key(c):
        return f"D{c[0]}W{c[1]}C{c[2]}" + (f"E{c[3]}" if c[3] else "")

    def prepare(self, prompt):
        if not self.t:
            self.capture(prompt)

    @property
    def uid(self):
        return next(iter(self.E.values())).uid

    @uid.setter
    def uid(self, v):
        for E in self.E.values():
            E.uid = v

    def capture(self, prompt, reps=4):
        """capture every shape and time it at several committed lengths (timing depends on the length only, not on
        the cache content, so no long prefill is needed): t(c, L) is interpolated linearly in L."""
        smax = self.m.layers[0].mix.smax if hasattr(self.m.layers[0].mix, "smax") else 4096
        for L in self.m.layers:
            if hasattr(L.mix, "smax"):
                smax = L.mix.smax
                break
        top = max(64, smax - 64 - max(e.ML for e in self.E.values()))
        self.Lgrid = sorted({len(prompt), min(top, 2048), min(top, 8192), top})
        self.tL = {}
        for c, E in self.E.items():
            E.start(prompt)
            E.capture()
            sv = E._save()
            ts = []
            for Lg in self.Lgrid:
                E.lens.fill_(Lg)
                E.step()
                sync()
                t0 = time.perf_counter()
                for _ in range(reps):
                    E.lens.fill_(Lg)
                    E.step()
                sync()
                ts.append((time.perf_counter() - t0) / reps)
                E._restore(sv)
            self.tL[c] = ts
            self.t[c] = ts[0]
            del sv

    def t_at(self, c, L):
        g, ts = self.Lgrid, self.tL[c]
        if L <= g[0]:
            return ts[0]
        for i in range(1, len(g)):
            if L <= g[i]:
                f = (L - g[i - 1]) / max(g[i] - g[i - 1], 1)
                return ts[i - 1] + f * (ts[i] - ts[i - 1])
        return ts[-1]

    def p(self):
        ps, prev = [], 0.7
        for d in range(1, self.Dmax + 1):
            v = (self.hit[d] + self.prior * prev) / (self.tri[d] + self.prior)
            ps.append(v)
            prev = v
        return ps

    def s(self, d):
        out, prev = [], 0.3
        for k in range(2, self.Wmax + 1):
            v = (self.rk[d][k] + self.prior * prev) / (self.miss[d] + self.prior)
            out.append(v)
            prev = v / 2
        return out

    def best(self, match, n=0, L=0):
        """argmax over shapes of E(D, W, C) / (t(D, W, C) + h); h = measured host overhead per pass (EMA);
        suffix rows (C > 0) only when the whole-context lookup has a match this pass, valued at the learned gain."""
        ps = self.p()
        ss = [None] + [self.s(d) for d in range(1, self.Dmax + 1)]
        bestv, arg = -1.0, self.cur
        for c in self.cfgs:
            D, W, Cc, Ec = c
            if Cc and not match:
                continue
            e, reach = 1.0, 1.0
            for d in range(1, D + 1):
                pd = ps[d - 1]
                sd = sum(ss[d][:W - 1])
                e += reach * (pd + (1 - pd) * min(sd, 1.0))
                reach *= pd
            if Cc:
                e += self.sgain[(Cc, min(n, 8))] + (100.0 if self.nmatch % 8 == 0 else 0.0)
            if Ec:
                e += self.egain + (100.0 if self.npass - self.elast >= 16 else 0.0)
            v = e / (self.t_at(c, L) + self.he.get(Ec, self.h))
            if v > bestv:
                bestv, arg = v, c
        return arg

    def _switch(self, a, b):
        Ea, Eb = self.E[a], self.E[b]
        Eb.lens.copy_(Ea.lens)
        Eb.tok.zero_()
        Eb.tok[:, 0] = Ea.tok[:, 0]
        k = min(a[0], b[0])
        if k:
            Eb.tok[:, 1:1 + k] = Ea.tok[:, 1:1 + k]
            Eb.cand[:, :k] = Ea.cand[:, :k]
            if a[1] == b[1] and a[1] > 1:  # same sibling width: keep the sibling rows of the shared depths
                w1 = a[1] - 1
                Eb.tok[:, Eb.sib_rows[0]:Eb.sib_rows[0] + k * w1] = Ea.tok[:, Ea.sib_rows[0]:Ea.sib_rows[0] + k * w1]
        if Ea.J and Eb.J:
            Eb.tok[:, Eb.jac_rows[0]:Eb.jac_rows[0] + Eb.J] = Ea.tok[:, Ea.jac_rows[0]:Ea.jac_rows[0] + Ea.J]
        Eb.out, Eb.suf = Ea.out, Ea.suf
        if Ea.gsuf and Eb.gsuf:
            Eb.hist.copy_(Ea.hist)
        if Eb.E:  # echo drafts of the next pass come from the pass that just ran (Ea's rows / logits)
            Eb.zfrom = Ea

    def _learn_sfx(self, E, prev, cand, e):
        """extra tokens beyond what the MTP tree reached = the suffix chain's contribution this pass."""
        D, W = E.D, E.W
        a = len(e)
        reach = 0
        for d in range(1, min(D, a - 1) + 1):
            if prev[d] == e[d - 1]:
                reach = d
                continue
            if W > 1 and e[d - 1] in [prev[r] for r in E.sib_rows[(d - 1) * (W - 1):d * (W - 1)]]:
                reach = d
            break
        ereach = 0  # echo chain's deepest accepted depth: its tokens are not the suffix chain's gain
        if getattr(E, "E", 0):
            for d in range(1, min(E.E, a - 1) + 1):
                if e[d - 1] == prev[E.echo_rows[d - 1]]:
                    ereach = d
                    continue
                if e[d - 1] in {prev[s] for s in E.echo_sib[d - 1]}:
                    ereach = d
                break
        g = max(0, (a - 1) - max(reach, ereach))
        k = (E.C, min(self.mlen, 8))
        self.sgain[k] = 0.8 * self.sgain[k] + 0.2 * g

    def _learn_echo(self, E, prev, cand, e):
        """extra tokens the echo chain reached beyond the MTP tree this pass."""
        a = len(e)
        reach = 0
        for d in range(1, min(E.D, a - 1) + 1):
            sib = [prev[r] for r in E.sib_rows[(d - 1) * (E.W - 1):d * (E.W - 1)]]  # rows actually placed this pass
            if prev[d] == e[d - 1] or (E.W > 1 and e[d - 1] in sib):
                reach = d
                if prev[d] == e[d - 1]:
                    continue
            break
        ereach = 0
        for d in range(1, min(E.E, a - 1) + 1):
            if e[d - 1] == prev[E.echo_rows[d - 1]] or e[d - 1] in {prev[s] for s in E.echo_sib[d - 1]}:
                ereach = d
                if e[d - 1] == prev[E.echo_rows[d - 1]]:
                    continue
            break
        self.egain = 0.8 * self.egain + 0.2 * max(0, ereach - reach)
        self.elast = self.npass

    def _learn(self, E, prev, cand, e):
        """prev: this pass's tree tokens; cand[d-1]: the rank-2.. candidates at depth d (observed for every Ws
        even when not placed in the tree); e: the exact emitted tokens (true tokens at depths 1..len(e))."""
        D = E.D
        a = len(e)
        for d in range(1, min(D, a) + 1):
            self.tri[d] += 1
            if prev[d] == e[d - 1]:
                self.hit[d] += 1
                continue
            self.miss[d] += 1
            sibs = cand[d - 1]
            if e[d - 1] in sibs:
                self.rk[d][2 + sibs.index(e[d - 1])] += 1
            break

    def _agree(self, c):
        """SPMD tensor parallel: every rank takes rank 0's shape (timings are local; shapes differ in row count and
        hence in their collectives)."""
        dist = torch.distributed
        if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
            return c
        keys = list(self.E) if isinstance(self.E, dict) else list(range(len(self.E)))
        t = torch.tensor([keys.index(c)], device="cuda" if CUDA else "cpu")
        dist.broadcast(t, 0)
        return keys[int(t)]

    @torch.no_grad()
    def generate(self, prompt, n_out, on_tokens=None, stop_ids=()):
        E = self.E[self.cur]
        sync()
        t0 = time.perf_counter()
        E.start(prompt)
        sync()
        t1 = time.perf_counter()
        passes, hist = 0, []
        stop = set(stop_ids)
        if on_tokens:
            on_tokens(list(E.out))
        pend = None
        while len(E.out) < n_out and not (stop and stop.intersection(E.out)):
            tp = time.perf_counter()
            if pend is not None:
                hh = max(tp - pend[0] - self.t_at(pend[1], pend[2]), 0.0)
                self.h = 0.9 * self.h + 0.1 * hh
                self.he[pend[3]] = 0.9 * self.he[pend[3]] + 0.1 * hh
            prev = E.tok[0].tolist()
            cand = E.cand[0].tolist()
            E.step()
            a = int(E.alen[0])
            e = E.em[0, :a].tolist()
            if on_tokens:
                on_tokens(e)
            self._learn(E, prev, cand, e)
            if E.C:
                self._learn_sfx(E, prev, cand, e)
            if E.E:
                self._learn_echo(E, prev, cand, e)
            Lnow = int(E.lens[0]) if CUDA else len(E.out)
            pend = (tp, self.cur, Lnow, E.E)  # host cost = whole loop period (incl. this pass's suffix/echo drafting)
            self.npass += 1
            E.out += e
            E.suf.extend(e)
            prop, nm = E.suf.propose(self.C) if self.C else ([], 0)
            if prop:
                self.nmatch += 1
            self.mlen = nm
            nc = self._agree(self.best(bool(prop), nm, Lnow))
            hist.append((self.cur, a))
            if nc != self.cur:
                self._switch(self.cur, nc)
                self.cur = nc
                E = self.E[nc]
            E._fill_suffix()
            E._fill_echo()
            passes += 1
        sync()
        t2 = time.perf_counter()
        ntok = min(len(E.out), n_out) - 1
        cnt = {}
        for c, _ in hist:
            k = self.key(c)
            cnt[k] = cnt.get(k, 0) + 1
        return {"out": E.out[:n_out], "prefill_s": t1 - t0, "decode_s": t2 - t1, "passes": passes,
                "tok_per_pass": ntok / max(passes, 1), "decode_tok_s": ntok / (t2 - t1), "hist": hist,
                "p": self.p(), "t_ms": {self.key(c): [round(x * 1e3, 2) for x in v] for c, v in self.tL.items()},
                "Lgrid": self.Lgrid,
                "sgain": self.sgain, "egain": self.egain, "h_ms": self.h * 1e3,
                "he_ms": {e: v * 1e3 for e, v in self.he.items()}, "shape_counts": cnt}
