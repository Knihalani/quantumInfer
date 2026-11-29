"""Low-level fused memory-proposal kernels.

The Python/PyTorch fallback in spec.py is intentionally exact but launches many
small tensor operations. These Triton kernels fuse the fixed-point memory tail,
confidence update, Jacobi mask update, and previous-chain publication into one
small GPU kernel per request row.
"""
import torch

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _quantum_memory_tail_kernel(
        drafts_ptr,  # [B,K] int64, batch rows; mutated
        conf_ptr,  # [B,K] fp32, batch rows; mutated
        prev_drafts_ptr,  # [R,K] int64, persistent rows; read then updated
        measurements_ptr,  # [R,K+1] int64
        alt_ptr,  # [R,K+1] int64 runner-up measurements
        margins_ptr,  # [R,K+1] fp32
        total_len_ptr,  # [R] int32/int64
        prev_len_ptr,  # [R] int64, persistent rows; updated
        idx_mapping_ptr,  # [B] int32/int64
        jstats_ptr,  # [K,2] fp32
        jacobi_mask_ptr,  # [R,K] bool/uint8
        horizon_ptr,  # [R] int32 optional measurement-horizon output
        ring_measurements_ptr,  # [R,W] persistent absolute-position measurements
        ring_margins_ptr,  # [R,W]
        ring_alt_ptr,  # [R,W]
        ring_pos_ptr,  # [R,W] absolute-position tags
        ring_ctx_ptr,  # [R,W] two-token causal context fingerprints
        token_ids_ptr,  # [R,max_seq] committed tokens
        token_ids_stride,
        ring_width,
        drafts_stride,
        conf_stride,
        prev_stride,
        meas_stride,
        mask_stride,
        outer_k,
        K,
        tail_start,
        jacobi_prior,
        prior_alpha,
        jacobi_ucb,
        amplitude_weight,
        branch_margin,
        cascade_rounds,
        USE_MEAS: tl.constexpr,
        USE_RING: tl.constexpr,
        USE_RING_CTX: tl.constexpr,
        USE_BRANCH: tl.constexpr,
        USE_COHERENCE: tl.constexpr,
        USE_AMPLITUDE: tl.constexpr,
        CLEAR_MEAS: tl.constexpr,
        WRITE_HORIZON: tl.constexpr,
        RING_WAYS: tl.constexpr,
        K_PO2: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        req = tl.load(idx_mapping_ptr + b).to(tl.int64)
        cur = tl.load(total_len_ptr + req).to(tl.int64)
        old = tl.load(prev_len_ptr + req).to(tl.int64)
        shift = cur - old
        shift = tl.minimum(tl.maximum(shift, 0), K - 1)

        pos = tail_start + tl.arange(0, K_PO2).to(tl.int64)
        active = pos < outer_k
        src = pos + shift
        positive = shift > 0
        valid_draft = active & positive & (src < K)
        valid_meas = active & positive & (src <= K)

        draft_index = tl.minimum(src, K - 1)
        old_draft = tl.load(
            prev_drafts_ptr + req * prev_stride + draft_index,
            mask=valid_draft,
            other=-1,
        )
        meas_index = tl.minimum(src, K)
        meas = tl.zeros_like(old_draft) - 1
        sel_alt = tl.zeros_like(old_draft) - 1
        sel_marg = tl.zeros((K_PO2,), tl.float32)
        use_meas = valid_meas & False
        if USE_MEAS:
            if USE_RING:
                # Associative absolute-position ring: each slot holds multiple
                # causal universes. Deep probes can therefore preserve several
                # counterfactual measurements until the committed chain chooses one.
                target_abs = cur + pos - 1
                ring_slots = ring_width // RING_WAYS
                ring_base = (target_abs % ring_slots) * RING_WAYS
                current_ctx = tl.zeros((K_PO2,), tl.int64)
                if USE_RING_CTX:
                    x1 = cur + pos - 2
                    x2 = cur + pos - 1
                    d1 = x1 - cur
                    d2 = x2 - cur
                    c1_commit = tl.load(token_ids_ptr + req * token_ids_stride + x1,
                                        mask=active & (x1 >= 0) & (x1 < cur), other=-1)
                    c1_draft = tl.load(drafts_ptr + b * drafts_stride + d1,
                                       mask=active & (d1 >= 0) & (d1 < outer_k), other=-1)
                    c1 = tl.where(x1 < cur, c1_commit, c1_draft).to(tl.int64)
                    c2_commit = tl.load(token_ids_ptr + req * token_ids_stride + x2,
                                        mask=active & (x2 >= 0) & (x2 < cur), other=-1)
                    c2_draft = tl.load(drafts_ptr + b * drafts_stride + d2,
                                       mask=active & (d2 >= 0) & (d2 < outer_k), other=-1)
                    c2 = tl.where(x2 < cur, c2_commit, c2_draft).to(tl.int64)
                    current_ctx = (c1 + 1) * 1000003 + (c2 + 1)
                for way in tl.static_range(0, RING_WAYS):
                    rindex = ring_base + way
                    rbase = req * ring_width + rindex
                    cm = tl.load(ring_measurements_ptr + rbase, mask=active, other=-1)
                    cp = tl.load(ring_pos_ptr + rbase, mask=active, other=-1)
                    ca = tl.load(ring_alt_ptr + rbase, mask=active, other=-1)
                    cg = tl.load(ring_margins_ptr + rbase, mask=active, other=0.0)
                    cc = tl.load(ring_ctx_ptr + rbase, mask=active, other=-1)
                    match = active & (cp == target_abs) & (cm >= 0)
                    if USE_RING_CTX:
                        match = match & (cc == current_ctx)
                    meas = tl.where(match, cm, meas)
                    sel_alt = tl.where(match, ca, sel_alt)
                    sel_marg = tl.where(match, cg, sel_marg)
                use_meas = active & (meas >= 0)
            else:
                meas = tl.load(
                    measurements_ptr + req * meas_stride + meas_index,
                    mask=valid_meas,
                    other=-1,
                )
                use_meas = valid_meas & (meas >= 0)
        dptr = drafts_ptr + b * drafts_stride + pos
        old_tok = tl.load(dptr, mask=active, other=-1)
        jac = tl.where(use_meas, meas, old_draft)
        coherent = active & positive
        if USE_COHERENCE:
            # Causal replay is valid only when the current chain still resembles
            # the counterfactual chain that produced the retrospective memory.
            for t in tl.static_range(1, 3):
                cur_index = pos - t
                prev_index = src - t
                cmask = active & positive & (cur_index >= 0) & (prev_index >= 0) & (prev_index < K)
                ctok = tl.load(drafts_ptr + b * drafts_stride + cur_index,
                               mask=cmask, other=-1)
                ptok = tl.load(prev_drafts_ptr + req * prev_stride + prev_index,
                               mask=cmask, other=-1)
                bad = cmask & ((ctok < 0) | (ptok < 0) | (ctok != ptok))
                coherent = coherent & (~bad)
        if USE_BRANCH:
            if USE_RING:
                alt = sel_alt
                bmarg = sel_marg
            else:
                alt = tl.load(
                    alt_ptr + req * meas_stride + meas_index,
                    mask=valid_meas,
                    other=-1,
                )
                bmarg = tl.load(
                    margins_ptr + req * meas_stride + meas_index,
                    mask=valid_meas,
                    other=0.0,
                )
            # Near-tie counterfactual measurements are unstable under small context
            # changes. If an independent suffix/draft proposal agrees with the
            # runner-up, use that resonance to collapse the low-margin branch.
            resonate = use_meas & (alt >= 0) & (bmarg < branch_margin) & (alt == old_tok)
            jac = tl.where(resonate, alt, jac)
        # Draft replay is inherently one-epoch and must agree with the previous
        # chain. Absolute ring measurements instead carry the exact causal context
        # that produced them, so older persistent measurements are not incorrectly
        # gated by a newer unrelated previous chain.
        draft_live = coherent & valid_draft
        if USE_RING and USE_RING_CTX:
            meas_live = use_meas
        else:
            meas_live = coherent & use_meas
        live = meas_live | (draft_live & ~use_meas)
        ok = live & (jac >= 0)
        if WRITE_HORIZON:
            horizon_live = use_meas & coherent & active
            if USE_RING and USE_RING_CTX:
                horizon_live = use_meas & active
            horizon = tl.sum(horizon_live.to(tl.int32), axis=0)
            tl.store(horizon_ptr + req, horizon)

        hit = tl.load(jstats_ptr + pos * 2, mask=active, other=0.0)
        obs = tl.load(jstats_ptr + pos * 2 + 1, mask=active, other=0.0)
        jconf = (hit + jacobi_prior * prior_alpha) / (obs + prior_alpha)
        if jacobi_ucb != 0.0:
            jconf = jconf + jacobi_ucb / tl.sqrt(obs + 1.0)
            jconf = tl.minimum(jconf, 0.99)
        if USE_AMPLITUDE:
            if USE_RING:
                marg = sel_marg
            else:
                marg = tl.load(
                    margins_ptr + req * meas_stride + meas_index,
                    mask=valid_meas,
                    other=0.0,
                )
            amp = 1.0 / (1.0 + tl.exp(-(marg - 1.5) * 1.5))
            amp = tl.minimum(tl.maximum(amp, 1e-3), 0.99)
            jc_safe = tl.maximum(jconf, 1e-3)
            jconf = tl.exp((1.0 - amplitude_weight) * tl.log(jc_safe)
                           + amplitude_weight * tl.log(amp))

        cptr = conf_ptr + b * conf_stride + pos
        old_conf = tl.load(cptr, mask=active, other=0.0)
        tl.store(dptr, tl.where(ok, jac, old_tok), mask=active)
        tl.store(cptr, tl.where(ok, jconf, old_conf), mask=active)
        tl.store(jacobi_mask_ptr + req * mask_stride + pos, ok.to(tl.int1), mask=active)

        if USE_RING and USE_RING_CTX:
            # Causal cascade: memory writes are simultaneous, so an upstream branch
            # collapse can invalidate the two-token context under which a deeper
            # measurement was captured. Re-check the mutated chain and conservatively
            # revert invalid downstream memory. Reversion-only dynamics cannot
            # oscillate, so a tiny number of rounds reaches a stable causal prefix.
            for _cascade in range(0, cascade_rounds):
                tl.debug_barrier()
                x1 = cur + pos - 2
                x2 = cur + pos - 1
                d1 = x1 - cur
                d2 = x2 - cur
                c1_commit = tl.load(token_ids_ptr + req * token_ids_stride + x1,
                                    mask=active & (x1 >= 0) & (x1 < cur), other=-1)
                c1_draft = tl.load(drafts_ptr + b * drafts_stride + d1,
                                   mask=active & (d1 >= 0) & (d1 < outer_k), other=-1)
                c1 = tl.where(x1 < cur, c1_commit, c1_draft).to(tl.int64)
                c2_commit = tl.load(token_ids_ptr + req * token_ids_stride + x2,
                                    mask=active & (x2 >= 0) & (x2 < cur), other=-1)
                c2_draft = tl.load(drafts_ptr + b * drafts_stride + d2,
                                   mask=active & (d2 >= 0) & (d2 < outer_k), other=-1)
                c2 = tl.where(x2 < cur, c2_commit, c2_draft).to(tl.int64)
                updated_ctx = (c1 + 1) * 1000003 + (c2 + 1)
                bad = ok & use_meas & (current_ctx != updated_ctx)
                ok = ok & (~bad)
                tl.store(dptr, tl.where(ok, jac, old_tok), mask=active)
                tl.store(cptr, tl.where(ok, jconf, old_conf), mask=active)
                tl.store(jacobi_mask_ptr + req * mask_stride + pos,
                         ok.to(tl.int1), mask=active)

        # The kernel writes drafts above and rereads them for publication; make the
        # write visible within the program before the read.
        tl.debug_barrier()

        # Publish the final mixed chain as next step's retrospective draft state.
        # This is fused here so the host does not launch a second torch copy kernel.
        copy_pos = tl.arange(0, K_PO2).to(tl.int64)
        copy_active = copy_pos < outer_k
        final_tok = tl.load(drafts_ptr + b * drafts_stride + copy_pos,
                            mask=copy_active, other=-1)
        tl.store(prev_drafts_ptr + req * prev_stride + copy_pos, final_tok,
                 mask=copy_active)
        tl.store(prev_len_ptr + req, cur)
        if CLEAR_MEAS:
            clear_active = copy_pos <= K
            tl.store(measurements_ptr + req * meas_stride + copy_pos,
                     tl.zeros_like(copy_pos) - 1, mask=clear_active)
            if USE_AMPLITUDE or USE_BRANCH:
                tl.store(margins_ptr + req * meas_stride + copy_pos,
                         tl.zeros((K_PO2,), tl.float32), mask=clear_active)
            if USE_BRANCH:
                tl.store(alt_ptr + req * meas_stride + copy_pos,
                         tl.zeros_like(copy_pos) - 1, mask=clear_active)

    def quantum_memory_tail_fused(
        drafts: torch.Tensor,
        conf: torch.Tensor,
        prev_drafts: torch.Tensor,
        measurements: torch.Tensor,
        margins: torch.Tensor,
        total_len: torch.Tensor,
        prev_len: torch.Tensor,
        idx_mapping: torch.Tensor,
        jacobi_stats: torch.Tensor,
        jacobi_mask: torch.Tensor,
        outer_k: int,
        tail_start: int,
        jacobi_prior: float,
        prior_alpha: float,
        jacobi_ucb: float = 0.0,
        amplitude_weight: float = 0.5,
        use_measurements: bool = True,
        use_amplitude: bool = False,
        use_branch: bool = False,
        use_coherence: bool = False,
        branch_margin: float = 1.5,
        clear_measurements: bool = True,
        measurement_alt: torch.Tensor | None = None,
        horizon: torch.Tensor | None = None,
        ring_measurements: torch.Tensor | None = None,
        ring_margins: torch.Tensor | None = None,
        ring_alt: torch.Tensor | None = None,
        ring_pos: torch.Tensor | None = None,
        ring_ctx: torch.Tensor | None = None,
        token_ids: torch.Tensor | None = None,
        cascade_rounds: int = 1,
        ring_ways: int = 1,
    ) -> None:
        """Fused GPU implementation of the quantum memory tail/update hot path."""
        n = drafts.shape[0]
        K = prev_drafts.shape[1]
        if n == 0:
            return
        if measurement_alt is None:
            measurement_alt = measurements
        write_horizon = horizon is not None
        if horizon is None:
            horizon = prev_len
        use_ring = ring_measurements is not None and ring_pos is not None
        if ring_measurements is None:
            ring_measurements = measurements
        if ring_margins is None:
            ring_margins = margins
        if ring_alt is None:
            ring_alt = measurement_alt
        if ring_pos is None:
            ring_pos = prev_len
        if ring_ctx is None:
            ring_ctx = ring_pos
        if token_ids is None:
            token_ids = ring_pos
        token_ids_stride = token_ids.stride(0) if token_ids.ndim == 2 else 0
        use_ring_ctx = use_ring and ring_ctx is not ring_pos and token_ids is not ring_pos
        ring_width = (ring_measurements.shape[1] if ring_measurements.ndim == 2
                      else measurements.shape[1])
        _quantum_memory_tail_kernel[(n,)](
            drafts,
            conf,
            prev_drafts,
            measurements,
            measurement_alt,
            margins,
            total_len,
            prev_len,
            idx_mapping,
            jacobi_stats,
            jacobi_mask,
            horizon,
            ring_measurements,
            ring_margins,
            ring_alt,
            ring_pos,
            ring_ctx,
            token_ids,
            token_ids_stride,
            ring_width,
            drafts.stride(0),
            conf.stride(0),
            prev_drafts.stride(0),
            measurements.stride(0),
            jacobi_mask.stride(0),
            outer_k,
            K,
            tail_start,
            float(jacobi_prior),
            float(prior_alpha),
            float(jacobi_ucb),
            float(amplitude_weight),
            float(branch_margin),
            int(cascade_rounds),
            USE_MEAS=use_measurements,
            USE_RING=use_ring,
            USE_RING_CTX=use_ring_ctx,
            USE_BRANCH=use_branch,
            USE_COHERENCE=use_coherence,
            USE_AMPLITUDE=use_amplitude,
            CLEAR_MEAS=clear_measurements,
            WRITE_HORIZON=write_horizon,
            RING_WAYS=ring_ways,
            K_PO2=triton.next_power_of_2(max(K, 1)),
            num_warps=1,
        )



    @triton.jit
    def _q_murmur3_rotl32(value, shift: tl.constexpr):
        return (value << shift) | (value >> (32 - shift))

    @triton.jit
    def _q_murmur3_mix(h, key):
        key *= 0xCC9E2D51
        key = _q_murmur3_rotl32(key, 15)
        key *= 0x1B873593
        h ^= key
        h = _q_murmur3_rotl32(h, 13)
        return h * 5 + 0xE6546B64

    @triton.jit
    def _q_murmur3_fmix32(h):
        h ^= h >> 16
        h *= 0x85EBCA6B
        h ^= h >> 13
        h *= 0xC2B2AE35
        return h ^ (h >> 16)

    @triton.jit
    def _q_murmur3_hash32(seed, pos, offset, domain: tl.constexpr = 0):
        seed = seed.to(tl.int64)
        pos = pos.to(tl.int64)
        offset = offset.to(tl.uint32)
        h = (seed ^ seed).to(tl.uint32)
        h ^= domain
        h = _q_murmur3_mix(h, (seed & 0xFFFFFFFF).to(tl.uint32))
        h = _q_murmur3_mix(h, ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32))
        h = _q_murmur3_mix(h, (pos & 0xFFFFFFFF).to(tl.uint32))
        h = _q_murmur3_mix(h, offset)
        return _q_murmur3_fmix32(h ^ 16)

    @triton.jit
    def _q_murmur3_uniform32(seed, pos, offset):
        random32 = _q_murmur3_hash32(seed, pos, offset)
        hi16 = (random32 >> 16).to(tl.int32)
        lo16 = (random32 & 0xFFFF).to(tl.int32)
        return (hi16.to(tl.float32) * 1.52587890625e-05
                + (lo16.to(tl.float32) + 0.5) * 2.3283064365386963e-10)

    @triton.jit
    def _q_log1p_neg_stable(value):
        polynomial = 1.0 / 8.0
        polynomial = 1.0 / 7.0 + value * polynomial
        polynomial = 1.0 / 6.0 + value * polynomial
        polynomial = 1.0 / 5.0 + value * polynomial
        polynomial = 1.0 / 4.0 + value * polynomial
        polynomial = 1.0 / 3.0 + value * polynomial
        polynomial = 1.0 / 2.0 + value * polynomial
        polynomial = 1.0 + value * polynomial
        small = -value * polynomial
        return tl.where(value < 0.25, small, tl.log(1.0 - value))

    @triton.jit
    def _capture_measurement_top2_kernel(
        logits_ptr,  # [rows,V]
        idx_mapping_ptr,  # [rows]
        local_pos_ptr,  # [rows]
        pos_ptr,  # [rows] absolute sequence positions
        temperature_ptr,  # [R]
        seed_ptr,  # [R]
        measurements_ptr,  # [R,K+1] int64 flattened writes
        margins_ptr,
        alt_ptr,
        ring_measurements_ptr,
        ring_margins_ptr,
        ring_alt_ptr,
        ring_pos_ptr,
        ring_ctx_ptr,
        draft_sampled_ptr,
        token_ids_ptr,
        token_ids_stride,
        ring_width,
        logits_stride,
        num_steps,
        vocab,
        WRITE_MARGINS: tl.constexpr,
        WRITE_ALT: tl.constexpr,
        WRITE_RING: tl.constexpr,
        WRITE_RING_CTX: tl.constexpr,
        RING_WAYS: tl.constexpr,
        NEED_TOP2: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        req = tl.load(idx_mapping_ptr + row).to(tl.int64)
        pos = tl.load(local_pos_ptr + row).to(tl.int64)
        abs_pos = tl.load(pos_ptr + row).to(tl.int64)
        temp = tl.load(temperature_ptr + req).to(tl.float32)
        seed = tl.load(seed_ptr + req).to(tl.int64)
        best1 = tl.full((), -3.4e38, tl.float32)
        best2 = tl.full((), -3.4e38, tl.float32)
        id1 = tl.full((), -1, tl.int64)
        id2 = tl.full((), -1, tl.int64)
        offs0 = tl.arange(0, BLOCK).to(tl.int64)
        for start in range(0, vocab, BLOCK):
            offs = start + offs0
            x = tl.load(logits_ptr + row * logits_stride + offs,
                        mask=offs < vocab, other=-3.4e38).to(tl.float32)
            if temp != 0.0:
                u = _q_murmur3_uniform32(seed, abs_pos, offs)
                gumbel_noise = -tl.log(-_q_log1p_neg_stable(u))
                x = tl.where(offs < vocab, x + gumbel_noise, -3.4e38)
            bm1 = tl.max(x, axis=0)
            bi1 = start + tl.argmax(x, axis=0).to(tl.int64)
            take_new = bm1 > best1
            nb1 = tl.where(take_new, bm1, best1)
            nid1 = tl.where(take_new, bi1, id1)
            if NEED_TOP2:
                x2 = tl.where(offs == bi1, -3.4e38, x)
                bm2 = tl.max(x2, axis=0)
                bi2 = start + tl.argmax(x2, axis=0).to(tl.int64)
                low_val = tl.where(take_new, best1, bm1)
                low_id = tl.where(take_new, id1, bi1)
                c = low_val >= best2
                sec_val = tl.where(c, low_val, best2)
                sec_id = tl.where(c, low_id, id2)
                c2 = sec_val >= bm2
                best2 = tl.where(c2, sec_val, bm2)
                id2 = tl.where(c2, sec_id, bi2)
            best1 = nb1
            id1 = nid1

        flat = req * (num_steps + 1) + pos
        tl.store(measurements_ptr + flat, id1)
        if WRITE_MARGINS:
            margin = best1 - best2
            margin = tl.minimum(tl.maximum(margin, 0.0), 50.0)
            tl.store(margins_ptr + flat, margin)
        if WRITE_ALT:
            tl.store(alt_ptr + flat, id2)
        if WRITE_RING:
            margin = best1 - best2
            margin = tl.minimum(tl.maximum(margin, 0.0), 50.0)
            ctx = tl.zeros((), tl.int64)
            if WRITE_RING_CTX:
                committed_len = abs_pos + 1 - pos
                x1 = abs_pos - 1
                x2 = abs_pos
                c1_commit = tl.load(token_ids_ptr + req * token_ids_stride + x1,
                                    mask=(x1 >= 0) & (x1 < committed_len), other=-1)
                d1 = abs_pos - x1
                c1_draft = tl.load(draft_sampled_ptr + row - d1,
                                   mask=(x1 >= committed_len) & (row - d1 >= 0), other=-1)
                c1 = tl.where(x1 < committed_len, c1_commit, c1_draft).to(tl.int64)
                c2_commit = tl.load(token_ids_ptr + req * token_ids_stride + x2,
                                    mask=(x2 >= 0) & (x2 < committed_len), other=-1)
                d2 = abs_pos - x2
                c2_draft = tl.load(draft_sampled_ptr + row - d2,
                                   mask=(x2 >= committed_len) & (row - d2 >= 0), other=-1)
                c2 = tl.where(x2 < committed_len, c2_commit, c2_draft).to(tl.int64)
                ctx = (c1 + 1) * 1000003 + (c2 + 1)
            ring_slots = ring_width // RING_WAYS
            ring_base = (abs_pos % ring_slots) * RING_WAYS
            hash_way = ctx % RING_WAYS
            same_way = tl.zeros((), tl.int64)
            found_same = tl.zeros((), tl.int64)
            empty_way = tl.zeros((), tl.int64)
            found_empty = tl.zeros((), tl.int64)
            worst_way = hash_way
            worst_margin = tl.full((), 1.0e30, tl.float32)
            for way_i in tl.static_range(0, RING_WAYS):
                windex = ring_base + way_i
                wflat = req * ring_width + windex
                wp = tl.load(ring_pos_ptr + wflat)
                wc = tl.load(ring_ctx_ptr + wflat)
                wm = tl.load(ring_margins_ptr + wflat)
                same = (wp == abs_pos) & ((wc == ctx) | (not WRITE_RING_CTX))
                same_way = tl.where(same, way_i, same_way)
                found_same = tl.where(same, 1, found_same)
                first_empty = (wp < 0) & (found_empty == 0)
                empty_way = tl.where(first_empty, way_i, empty_way)
                found_empty = tl.where(first_empty, 1, found_empty)
                weaker = (wp >= 0) & (wm < worst_margin)
                worst_way = tl.where(weaker, way_i, worst_way)
                worst_margin = tl.where(weaker, wm, worst_margin)
            # Evict the least-decisive universe rather than a hash-random one. High-
            # margin measurements are the most valuable futures to preserve.
            way = tl.where(found_same != 0, same_way,
                           tl.where(found_empty != 0, empty_way, worst_way))
            ring_index = ring_base + way
            rflat = req * ring_width + ring_index
            tl.store(ring_measurements_ptr + rflat, id1)
            tl.store(ring_margins_ptr + rflat, margin)
            tl.store(ring_alt_ptr + rflat, id2)
            tl.store(ring_pos_ptr + rflat, abs_pos)
            if WRITE_RING_CTX:
                tl.store(ring_ctx_ptr + rflat, ctx)

    def capture_measurement_top2(
        logits: torch.Tensor,
        idx_mapping: torch.Tensor,
        local_pos: torch.Tensor,
        pos: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        measurements: torch.Tensor,
        margins: torch.Tensor | None,
        alt: torch.Tensor | None,
        num_steps: int,
        block: int = 8192,
        ring_measurements: torch.Tensor | None = None,
        ring_margins: torch.Tensor | None = None,
        ring_alt: torch.Tensor | None = None,
        ring_pos: torch.Tensor | None = None,
        ring_ctx: torch.Tensor | None = None,
        draft_sampled: torch.Tensor | None = None,
        token_ids: torch.Tensor | None = None,
        ring_ways: int = 1,
    ) -> None:
        rows = logits.shape[0]
        if rows == 0:
            return
        if margins is None:
            margins = measurements
        if alt is None:
            alt = measurements
        write_ring = ring_measurements is not None and ring_pos is not None
        if write_ring:
            if ring_margins is None:
                ring_margins = ring_measurements.float()
            if ring_alt is None:
                ring_alt = ring_measurements
        else:
            ring_measurements = measurements
            ring_margins = margins
            ring_alt = alt
            ring_pos = local_pos
        write_ring_ctx = (write_ring and ring_ctx is not None
                          and draft_sampled is not None and token_ids is not None)
        if ring_ctx is None:
            ring_ctx = ring_pos
        if draft_sampled is None:
            draft_sampled = local_pos
        if token_ids is None:
            token_ids = ring_pos
        token_ids_stride = token_ids.stride(0) if token_ids.ndim == 2 else 0
        ring_width = ring_measurements.shape[1]
        _capture_measurement_top2_kernel[(rows,)](
            logits, idx_mapping, local_pos, pos, temperature, seeds,
            measurements, margins, alt,
            ring_measurements, ring_margins, ring_alt, ring_pos, ring_ctx,
            draft_sampled, token_ids, token_ids_stride, ring_width,
            logits.stride(0), int(num_steps), int(logits.shape[-1]),
            WRITE_MARGINS=margins is not measurements,
            WRITE_RING=write_ring, WRITE_RING_CTX=write_ring_ctx,
            RING_WAYS=int(ring_ways), WRITE_ALT=alt is not measurements,
            NEED_TOP2=(margins is not measurements) or (alt is not measurements),
            BLOCK=block,
            num_warps=4,
        )

    @triton.jit
    def _quantum_probe_waveform_kernel(
        conf_ptr, phase_ptr, idx_mapping_ptr, num_sampled_ptr, horizon_ptr,
        conf_stride, outer_k, probe_period, probe_width, probe_confidence,
        ADAPTIVE: tl.constexpr, USE_HORIZON: tl.constexpr, K_PO2: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        req = tl.load(idx_mapping_ptr + b).to(tl.int64)
        next_phase = tl.load(phase_ptr + req).to(tl.int32) + 1
        ns = tl.load(num_sampled_ptr + b).to(tl.int32)
        period = tl.full((), probe_period, tl.int32)
        width = tl.full((), probe_width, tl.int32)
        if ADAPTIVE:
            period = tl.maximum(period - ns, 1)
            width = width + (ns <= 1).to(tl.int32) - (ns >= 4).to(tl.int32)
            width = tl.minimum(tl.maximum(width, 1), probe_width + 2)
        if USE_HORIZON:
            horizon = tl.load(horizon_ptr + req).to(tl.int32)
            # A dense measurement horizon already supplies deep candidates; sparse
            # horizons need earlier, wider probes to refill the fixed-point field.
            period = period + tl.minimum(horizon, 4)
            width = width - (horizon >= 4).to(tl.int32) + (horizon == 0).to(tl.int32)
            width = tl.minimum(tl.maximum(width, 1), probe_width + 2)
        fire = (next_phase % period) == 0
        tl.store(phase_ptr + req, tl.where(fire, 0, next_phase))
        pos = tl.arange(0, K_PO2).to(tl.int64)
        active = pos < outer_k
        cutoff = tl.maximum(outer_k - width, 1).to(tl.int64)
        deep = active & (pos >= cutoff) & fire
        cptr = conf_ptr + b * conf_stride + pos
        old = tl.load(cptr, mask=deep, other=0.0)
        tl.store(cptr, tl.maximum(old, probe_confidence), mask=deep)

    def quantum_probe_waveform(
        conf: torch.Tensor,
        phase: torch.Tensor,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor,
        outer_k: int,
        probe_period: int,
        probe_width: int,
        probe_confidence: float,
        adaptive: bool = True,
        horizon: torch.Tensor | None = None,
    ) -> None:
        n = conf.shape[0]
        if n == 0 or probe_period <= 0:
            return
        K = conf.shape[1]
        use_horizon = horizon is not None
        if horizon is None:
            horizon = phase
        _quantum_probe_waveform_kernel[(n,)](
            conf, phase, idx_mapping, num_sampled, horizon,
            conf.stride(0), int(outer_k), int(probe_period), int(probe_width),
            float(probe_confidence), ADAPTIVE=adaptive, USE_HORIZON=use_horizon,
            K_PO2=triton.next_power_of_2(max(K, 1)), num_warps=1)

    @triton.jit
    def _quantum_suffix_tail_kernel(
        drafts_ptr,  # [B,K] int64 output chain; tail mutated
        conf_ptr,  # [B,K] fp32 output confidence; tail mutated
        suffix_drafts_ptr,  # [B,K] int64
        suffix_conf_ptr,  # [B,K] fp32 output/input
        num_valid_ptr,  # [B] int32
        last_bucket_ptr,  # [R] int32 persistent rows
        accept_stats_ptr,  # [NB,K,2] int64/float-readable
        match_prior_ptr,  # [9] fp32
        idx_mapping_ptr,  # [B]
        gate_ptr,  # [R,2] fp32 optional bypass output
        drafts_stride,
        conf_stride,
        sd_stride,
        sc_stride,
        stats_stride,
        mask_stride,
        outer_k,
        tail_start,
        match_prior_alpha,
        match_prior_scale,
        corpus_prior_scale,
        suffix_ucb,
        WRITE_GATE: tl.constexpr,
        K_PO2: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        req = tl.load(idx_mapping_ptr + b).to(tl.int64)
        bucket = tl.load(last_bucket_ptr + req).to(tl.int64)
        bucket = tl.maximum(bucket, 0)
        len_bucket = bucket % 9
        is_corpus = bucket // 9 == 1

        pos = tl.arange(0, K_PO2).to(tl.int64)
        active = pos < outer_k
        stat_base = accept_stats_ptr + bucket * stats_stride + pos * 2
        acc = tl.load(stat_base, mask=active, other=0).to(tl.float32)
        obs = tl.load(stat_base + 1, mask=active, other=0).to(tl.float32)
        pri = tl.load(match_prior_ptr + len_bucket).to(tl.float32) * match_prior_scale
        pri = tl.where(is_corpus, pri * corpus_prior_scale, pri)
        conf = (acc + pri * match_prior_alpha) / (obs + match_prior_alpha)
        if suffix_ucb != 0.0:
            conf = conf + suffix_ucb / tl.sqrt(obs + 1.0)
            conf = tl.minimum(conf, 0.99)
        valid = tl.load(num_valid_ptr + b).to(tl.int64) > pos
        conf = tl.where(active & valid, conf, 0.0)
        tl.store(suffix_conf_ptr + b * sc_stride + pos, conf, mask=active)

        tail = active & (pos >= tail_start)
        tok = tl.load(suffix_drafts_ptr + b * sd_stride + pos, mask=tail, other=-1)
        tl.store(drafts_ptr + b * drafts_stride + pos, tok, mask=tail)
        tl.store(conf_ptr + b * conf_stride + pos, conf, mask=tail)

        if WRITE_GATE:
            logs = tl.log(tl.maximum(conf, 1e-3))
            # Invalid/out-of-range positions are already zero confidence, so their
            # log penalty correctly suppresses survival unless the chain is full.
            survival = tl.exp(tl.sum(tl.where(active, logs, 0.0), axis=0))
            nv = tl.load(num_valid_ptr + b).to(tl.int64)
            full = (nv >= outer_k).to(tl.float32)
            tl.store(gate_ptr + req * 2, full)
            tl.store(gate_ptr + req * 2 + 1, survival)

    def quantum_suffix_tail_fused(
        drafts: torch.Tensor,
        conf: torch.Tensor,
        suffix_drafts: torch.Tensor,
        suffix_conf: torch.Tensor,
        num_valid: torch.Tensor,
        last_bucket: torch.Tensor,
        accept_stats: torch.Tensor,
        match_prior: torch.Tensor,
        idx_mapping: torch.Tensor,
        gate: torch.Tensor | None,
        outer_k: int,
        tail_start: int,
        match_prior_alpha: float,
        match_prior_scale: float,
        corpus_prior_scale: float = 1.0,
        suffix_ucb: float = 0.0,
    ) -> None:
        n = drafts.shape[0]
        if n == 0:
            return
        K = drafts.shape[1]
        write_gate = gate is not None
        if gate is None:
            gate = num_valid
        _quantum_suffix_tail_kernel[(n,)](
            drafts,
            conf,
            suffix_drafts,
            suffix_conf,
            num_valid,
            last_bucket,
            accept_stats,
            match_prior,
            idx_mapping,
            gate,
            drafts.stride(0),
            conf.stride(0),
            suffix_drafts.stride(0),
            suffix_conf.stride(0),
            accept_stats.stride(0),
            0,
            outer_k,
            tail_start,
            float(match_prior_alpha),
            float(match_prior_scale),
            float(corpus_prior_scale),
            float(suffix_ucb),
            WRITE_GATE=write_gate,
            K_PO2=triton.next_power_of_2(max(K, 1)),
            num_warps=1,
        )

    TRITON_MEMORY_AVAILABLE = True
except Exception:  # pragma: no cover
    TRITON_MEMORY_AVAILABLE = False

    def quantum_memory_tail_fused(*args, **kwargs):
        raise RuntimeError("Triton memory kernel is unavailable")

    def capture_measurement_top2(*args, **kwargs):
        raise RuntimeError("Triton memory kernel is unavailable")

    def quantum_probe_waveform(*args, **kwargs):
        raise RuntimeError("Triton memory kernel is unavailable")

    def quantum_suffix_tail_fused(*args, **kwargs):
        raise RuntimeError("Triton memory kernel is unavailable")
