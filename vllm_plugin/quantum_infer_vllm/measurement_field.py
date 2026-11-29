"""Persistent contextual measurement field.

This is a cross-request, context-keyed majority field over target measurements.
It generalizes per-request Jacobi memory: counterfactual target measurements
from one request can propose tokens when a similar context appears later in any
request. It is proposal-only and therefore exactness-neutral.
"""
import torch

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _field_query_kernel(
        token_ids_ptr,  # [R,L] int32/int64 committed token history
        total_len_ptr,  # [R]
        drafts_ptr,  # [B,K] int64, mutated where the field is stronger
        conf_ptr,  # [B,K] fp32, mutated
        idx_mapping_ptr,  # [B]
        keys_ptr,  # [R,K] int64 persistent proposal keys
        table_key_ptr,  # [BUCKETS] int64
        table_token_ptr,  # [BUCKETS] int64
        table_count_ptr,  # [BUCKETS] int32
        table_obs_ptr,  # [BUCKETS] int32
        table_margin_ptr,  # [BUCKETS] fp32 margin sums
        token_stride,
        drafts_stride,
        conf_stride,
        keys_stride,
        outer_k,
        rounds,
        min_conf,
        min_obs,
        prior,
        prior_alpha,
        margin_weight,
        NUM_BUCKETS: tl.constexpr,
        HASH_MUL: tl.constexpr,
        K_PO2: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        req = tl.load(idx_mapping_ptr + b).to(tl.int64)
        cur = tl.load(total_len_ptr + req).to(tl.int64)
        pos = tl.arange(0, K_PO2).to(tl.int64)
        active = pos < outer_k
        for round_i in range(0, rounds):
            hv = tl.zeros((K_PO2,), tl.int64)
            # FNV-style rolling hash of up to four context tokens, newest first.
            for t in tl.static_range(4):
                src = pos - (t + 1)
                from_draft = src >= 0
                hist_index = cur + src
                dtok = tl.load(drafts_ptr + b * drafts_stride + src,
                               mask=active & from_draft, other=-1)
                htok = tl.load(token_ids_ptr + req * token_stride + hist_index,
                               mask=active & (~from_draft) & (hist_index >= 0), other=-1)
                tok = tl.where(from_draft, dtok, htok)
                hv = (hv ^ tok) * HASH_MUL
            tl.store(keys_ptr + req * keys_stride + pos, hv, mask=active)

            bucket = hv & (NUM_BUCKETS - 1)
            keycode = hv + 1
            tkey = tl.load(table_key_ptr + bucket, mask=active, other=0)
            ttok = tl.load(table_token_ptr + bucket, mask=active, other=-1)
            cnt = tl.load(table_count_ptr + bucket, mask=active, other=0).to(tl.float32)
            obs = tl.load(table_obs_ptr + bucket, mask=active, other=0).to(tl.float32)
            msum = tl.load(table_margin_ptr + bucket, mask=active, other=0).to(tl.float32)
            base = (cnt + prior * prior_alpha) / (obs + prior_alpha)
            avg_margin = msum / tl.maximum(obs, 1.0)
            amp = 1.0 / (1.0 + tl.exp(-(avg_margin - 1.5) * 1.5))
            amp = tl.minimum(tl.maximum(amp, 1e-3), 0.99)
            fconf = tl.exp((1.0 - margin_weight) * tl.log(tl.maximum(base, 1e-3))
                           + margin_weight * tl.log(amp))
            old_conf = tl.load(conf_ptr + b * conf_stride + pos, mask=active, other=0.0)
            use = (active & (tkey == keycode) & (ttok >= 0) & (obs >= min_obs)
                   & (fconf >= min_conf) & (fconf > old_conf))
            old_tok = tl.load(drafts_ptr + b * drafts_stride + pos, mask=active, other=-1)
            tl.store(drafts_ptr + b * drafts_stride + pos, tl.where(use, ttok, old_tok), mask=active)
            tl.store(conf_ptr + b * conf_stride + pos, tl.where(use, fconf, old_conf), mask=active)
            tl.debug_barrier()

    @triton.jit
    def _field_ingest_kernel(
        keys_ptr,  # [R,K] int64
        measurements_ptr,  # [R,K+1] int64
        idx_mapping_ptr,
        table_key_ptr,
        table_token_ptr,
        table_count_ptr,
        table_obs_ptr,
        table_margin_ptr,
        margins_ptr,
        keys_stride,
        meas_stride,
        outer_k,
        NUM_BUCKETS: tl.constexpr,
        USE_MARGIN: tl.constexpr,
        K_PO2: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        req = tl.load(idx_mapping_ptr + b).to(tl.int64)
        # Scalar loop avoids intra-program collisions when several positions hash
        # to the same bucket. K is small (typically 8-16) and this is still one
        # kernel per request rather than dozens of torch operations.
        for j in tl.static_range(K_PO2):
            if j < outer_k:
                hv = tl.load(keys_ptr + req * keys_stride + j)
                meas = tl.load(measurements_ptr + req * meas_stride + j)
                valid = meas >= 0
                bucket = hv & (NUM_BUCKETS - 1)
                keycode = hv + 1
                old_key = tl.load(table_key_ptr + bucket)
                old_tok = tl.load(table_token_ptr + bucket)
                old_cnt = tl.load(table_count_ptr + bucket)
                old_obs = tl.load(table_obs_ptr + bucket)
                old_marg = tl.load(table_margin_ptr + bucket)
                if USE_MARGIN:
                    mval = tl.load(margins_ptr + req * meas_stride + j, mask=valid, other=0.0)
                else:
                    mval = tl.full((), 2.0, tl.float32)
                match = (old_key == keycode) & valid
                new_obs = tl.where(match, old_obs + 1, tl.where(valid, 1, old_obs))
                new_marg = tl.where(match, old_marg + mval, tl.where(valid, mval, old_marg))
                same = match & (old_tok == meas)
                dec = match & ~same
                new_cnt = tl.where(same, old_cnt + 1, tl.where(dec, old_cnt - 1, tl.where(valid, 1, old_cnt)))
                replace = valid & ((old_key != keycode) | (new_cnt < 0))
                tl.store(table_key_ptr + bucket, tl.where(replace, keycode, old_key))
                tl.store(table_token_ptr + bucket, tl.where(replace, meas, old_tok))
                tl.store(table_count_ptr + bucket, tl.where(replace, 1, new_cnt))
                tl.store(table_obs_ptr + bucket, tl.where(replace, 1, new_obs))
                tl.store(table_margin_ptr + bucket, tl.where(replace, mval, new_marg))

    class ContextMeasurementField:
        """GPU-resident direct-mapped contextual measurement field."""

        def __init__(self, max_num_reqs: int, K: int, device: torch.device,
                     num_buckets: int = 4096, min_conf: float = 0.55, min_obs: float = 1.0,
                     prior: float = 0.5, prior_alpha: float = 4.0,
                     margin_weight: float = 0.35):
            if num_buckets & (num_buckets - 1):
                raise ValueError("num_buckets must be a power of two")
            self.max_num_reqs = max_num_reqs
            self.K = K
            self.num_buckets = num_buckets
            self.min_conf = min_conf
            self.min_obs = min_obs
            self.prior = prior
            self.prior_alpha = prior_alpha
            self.margin_weight = margin_weight
            self.keys = torch.zeros((max_num_reqs, K), dtype=torch.int64, device=device)
            self.table_key = torch.zeros((num_buckets,), dtype=torch.int64, device=device)
            self.table_token = torch.full((num_buckets,), -1, dtype=torch.int64, device=device)
            self.table_count = torch.zeros((num_buckets,), dtype=torch.int32, device=device)
            self.table_obs = torch.zeros((num_buckets,), dtype=torch.int32, device=device)
            self.table_margin = torch.zeros((num_buckets,), dtype=torch.float32, device=device)

        def query(self, token_ids, total_len, drafts, conf, idx_mapping, outer_k, rounds=1):
            n = drafts.shape[0]
            if n == 0:
                return
            _field_query_kernel[(n,)](
                token_ids, total_len, drafts, conf, idx_mapping,
                self.keys, self.table_key, self.table_token, self.table_count, self.table_obs, self.table_margin,
                token_ids.stride(0), drafts.stride(0), conf.stride(0), self.keys.stride(0),
                outer_k, int(rounds), float(self.min_conf), float(self.min_obs),
                float(self.prior), float(self.prior_alpha), float(self.margin_weight),
                NUM_BUCKETS=self.num_buckets, HASH_MUL=1099511628211,
                K_PO2=triton.next_power_of_2(max(self.K, 1)), num_warps=1)

        def ingest(self, measurements, idx_mapping, outer_k, margins=None):
            n = idx_mapping.shape[0]
            if n == 0:
                return
            _field_ingest_kernel[(n,)](
                self.keys, measurements, idx_mapping,
                self.table_key, self.table_token, self.table_count, self.table_obs, self.table_margin,
                measurements if margins is None else margins,
                self.keys.stride(0), measurements.stride(0), outer_k,
                NUM_BUCKETS=self.num_buckets,
                USE_MARGIN=margins is not None,
                K_PO2=triton.next_power_of_2(max(self.K, 1)), num_warps=1)

        def reset(self):
            self.keys.zero_()
            self.table_key.zero_()
            self.table_token.fill_(-1)
            self.table_count.zero_()
            self.table_obs.zero_()
            self.table_margin.zero_()

    TRITON_FIELD_AVAILABLE = True
except Exception:  # pragma: no cover
    TRITON_FIELD_AVAILABLE = False

    class ContextMeasurementField:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise RuntimeError("Triton measurement field is unavailable")
