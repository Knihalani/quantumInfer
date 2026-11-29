"""quantumInfer hybrid speculative proposer plugin for vLLM.

Composes target-dependent MTP chain proposals with free retrospective fixed-point
(Jacobi) reuse and whole-history suffix proposals inside vLLM's exact verifier.
"""
import os
import numpy as np
import torch

from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator
from vllm.v1.worker.gpu.spec_decode.speculator_config import register_speculative_method
from vllm.v1.worker.gpu.spec_decode.suffix.speculator import SuffixSpeculator

try:
    from .memory_kernels import TRITON_MEMORY_AVAILABLE, quantum_memory_tail_fused, quantum_suffix_tail_fused, capture_measurement_top2, quantum_probe_waveform
    from .measurement_field import TRITON_FIELD_AVAILABLE, ContextMeasurementField
except Exception:
    try:
        from memory_kernels import TRITON_MEMORY_AVAILABLE, quantum_memory_tail_fused, quantum_suffix_tail_fused, capture_measurement_top2, quantum_probe_waveform
        from measurement_field import TRITON_FIELD_AVAILABLE, ContextMeasurementField
    except Exception:
        TRITON_MEMORY_AVAILABLE = False
        quantum_memory_tail_fused = None
        capture_measurement_top2 = None
        quantum_probe_waveform = None
        TRITON_FIELD_AVAILABLE = False
        ContextMeasurementField = None


_MEASUREMENTS = None
_RING_MEASUREMENTS = None
_RING_MARGINS = None
_RING_ALT = None
_RING_POS = None
_RING_CTX = None
_TOKEN_IDS = None
_RING_WIDTH = 1
_RING_WAYS = 1
_MEASUREMENT_MARGINS = None
_MEASUREMENT_ALT = None


def _causal_coherence_mask(drafts, prev_drafts, idx, src, shift, outer_k, K):
    """Positions whose short causal prefix still matches the memory chain."""
    pos = torch.arange(outer_k, device=drafts.device).unsqueeze(0)
    coherent = (shift.unsqueeze(1) > 0) & (pos < outer_k)
    for t in (1, 2):
        cur_index = pos - t
        prev_index = src - t
        valid = coherent & (cur_index >= 0) & (prev_index >= 0) & (prev_index < K)
        ctok = torch.gather(drafts, 1, cur_index.clamp_min(0))
        ptok = torch.gather(prev_drafts[idx], 1, prev_index.clamp(0, K - 1))
        bad = valid & ((ctok < 0) | (ptok < 0) | (ctok != ptok))
        coherent = coherent & ~bad
    return coherent


def _runnerup_resonance(jac_tail, drafts_tail, measurement_alt, measurement_margins,
                        idx, src, use_meas, tail, branch_margin):
    """Use independent-proposal agreement to resolve low-margin measurement ties."""
    K = measurement_alt.shape[1] - 1
    alt = torch.gather(measurement_alt[idx], 1, src.clamp(max=K))[:, tail]
    marg = torch.gather(measurement_margins[idx], 1, src.clamp(max=K))[:, tail]
    resonate = (use_meas[:, tail] & (alt >= 0) & (marg < branch_margin)
                & (alt == drafts_tail))
    return torch.where(resonate, alt, jac_tail)
_ORIGINAL_REJECTION_SAMPLE = None
_CAPTURE_STREAMS = {}
_CAPTURE_EVENTS = {}


def _measurement_capture_stream(device):
    key = device.index if device.index is not None else 0
    if key not in _CAPTURE_STREAMS:
        _CAPTURE_STREAMS[key] = torch.cuda.Stream(device=device)
        _CAPTURE_EVENTS[key] = torch.cuda.Event()
    return _CAPTURE_STREAMS[key], _CAPTURE_EVENTS[key]


def _wait_measurement_capture(device):
    if device.type != "cuda":
        return
    key = device.index if device.index is not None else 0
    event = _CAPTURE_EVENTS.get(key)
    if event is not None:
        torch.cuda.current_stream(device).wait_event(event)


def _measurement_ring_kwargs(obj):
    if not getattr(obj, "use_measurement_ring", False):
        return {}
    return {
        "ring_measurements": obj.ring_measurements,
        "ring_margins": obj.ring_margins,
        "ring_alt": obj.ring_alt,
        "ring_pos": obj.ring_pos,
        "ring_ctx": obj.ring_ctx,
        "token_ids": obj.req_states.all_token_ids.gpu,
        "cascade_rounds": getattr(obj, "cascade_rounds", 1),
        "ring_ways": getattr(obj, "measurement_ring_mult", 1),
    }


def _measurement_capture_patch():
    """Capture target-model measurements at every verified draft position."""
    global _ORIGINAL_REJECTION_SAMPLE
    if _ORIGINAL_REJECTION_SAMPLE is not None:
        return
    import vllm.v1.worker.gpu.spec_decode.rejection_sampler as rs
    _ORIGINAL_REJECTION_SAMPLE = rs.rejection_sample

    def capture_rejection_sample(target_logits, *args, **kwargs):
        if _MEASUREMENTS is not None:
            try:
                draft_sampled = args[1] if len(args) > 1 else kwargs["draft_sampled"]
                expanded_idx_mapping = args[5] if len(args) > 5 else kwargs["expanded_idx_mapping"]
                expanded_local_pos = args[6] if len(args) > 6 else kwargs["expanded_local_pos"]
                absolute_pos = args[3] if len(args) > 3 else kwargs["pos"]
                temperature = args[7] if len(args) > 7 else kwargs["temperature"]
                seeds = args[8] if len(args) > 8 else kwargs["seed"]
                num_steps = args[9] if len(args) > 9 else kwargs["num_speculative_steps"]
                captured = False
                if capture_measurement_top2 is not None and target_logits.is_cuda:
                    try:
                        # Measurement capture is independent of rejection sampling.
                        # Run it on a side stream so the full-vocabulary scan overlaps
                        # verification instead of serializing ahead of it.
                        current = torch.cuda.current_stream(target_logits.device)
                        capture_stream, capture_event = _measurement_capture_stream(target_logits.device)
                        capture_stream.wait_stream(current)
                        with torch.cuda.stream(capture_stream):
                            capture_measurement_top2(
                                target_logits, expanded_idx_mapping, expanded_local_pos,
                                absolute_pos, temperature, seeds,
                                _MEASUREMENTS, _MEASUREMENT_MARGINS, _MEASUREMENT_ALT,
                                num_steps,
                                ring_measurements=_RING_MEASUREMENTS,
                                ring_margins=_RING_MARGINS,
                                ring_alt=_RING_ALT,
                                ring_pos=_RING_POS,
                                ring_ctx=_RING_CTX,
                                draft_sampled=draft_sampled,
                                token_ids=_TOKEN_IDS,
                                ring_ways=_RING_WAYS)
                            capture_event.record(capture_stream)
                        captured = True
                    except Exception:
                        captured = False
                if not captured:
                    vals = target_logits.argmax(dim=-1)
                    flat = (expanded_idx_mapping.long() * (num_steps + 1)
                            + expanded_local_pos.long())
                    _MEASUREMENTS.view(-1).index_copy_(0, flat, vals)
                    if _MEASUREMENT_MARGINS is not None or _MEASUREMENT_ALT is not None:
                        top2 = torch.topk(target_logits, 2, dim=-1)
                        if _MEASUREMENT_MARGINS is not None:
                            margins = (top2.values[..., 0] - top2.values[..., 1]).clamp(0.0, 50.0)
                            _MEASUREMENT_MARGINS.view(-1).index_copy_(0, flat, margins)
                        if _MEASUREMENT_ALT is not None:
                            alt = top2.indices[..., 1]
                            _MEASUREMENT_ALT.view(-1).index_copy_(0, flat, alt)
                    if _RING_MEASUREMENTS is not None and _RING_POS is not None:
                        ring_slots = max(1, _RING_WIDTH // max(1, _RING_WAYS))
                        ring_index = (absolute_pos.long() % ring_slots) * max(1, _RING_WAYS)
                        rflat = expanded_idx_mapping.long() * _RING_WIDTH + ring_index
                        _RING_MEASUREMENTS.view(-1).index_copy_(0, rflat, vals)
                        _RING_POS.view(-1).index_copy_(0, rflat, absolute_pos.long())
                        if _RING_MARGINS is not None or _RING_ALT is not None:
                            top2r = torch.topk(target_logits, 2, dim=-1)
                            if _RING_MARGINS is not None:
                                rmarg = (top2r.values[..., 0] - top2r.values[..., 1]).clamp(0.0, 50.0)
                                _RING_MARGINS.view(-1).index_copy_(0, rflat, rmarg)
                            if _RING_ALT is not None:
                                _RING_ALT.view(-1).index_copy_(0, rflat, top2r.indices[..., 1])
            except Exception:
                pass
        return _ORIGINAL_REJECTION_SAMPLE(target_logits, *args, **kwargs)

    rs.rejection_sample = capture_rejection_sample


class QuantumSpeculatorConfig(MTPSpeculatorConfig):
    base_method = "quantum"
    supported_options = MTPSpeculatorConfig.supported_options | {"speculator_options"}
    speculator_class = "quantum_infer_vllm.spec.QuantumSpeculator"


class QuantumSpeculator(MTPSpeculator):
    def __init__(self, vllm_config, device, req_states=None):
        super().__init__(vllm_config, device)
        assert req_states is not None
        self.req_states = req_states
        spec_opts = getattr(vllm_config.speculative_config, "speculator_options", None) or {}

        def opt(name, env_name, default, cast):
            return cast(spec_opts.get(name, os.environ.get(env_name, str(default))))

        self.mtp_len = opt("mtp_len", "QUANTUM_MTP_LEN", 5, int)
        self.use_suffix = opt("suffix", "QUANTUM_SUFFIX", 1, int) != 0
        self.suffix_max_batch = opt("suffix_max_batch", "QUANTUM_SUFFIX_MAX_BATCH", 32, int)
        self.mix_mode = str(spec_opts.get("mix", os.environ.get("QUANTUM_MIX", "tail")))
        self.mix_margin = opt("mix_margin", "QUANTUM_MIX_MARGIN", 0.10, float)
        self.stitch_min_overlap = opt("stitch_min_overlap", "QUANTUM_STITCH_MIN_OVERLAP", 2, int)
        self.use_jacobi = opt("jacobi", "QUANTUM_JACOBI", 1, int) != 0
        self.use_measurements = opt("measurements", "QUANTUM_MEAS", 1, int) != 0
        self.use_amplitude = opt("amplitude", "QUANTUM_AMPLITUDE", 0, int) != 0
        self.amplitude_weight = opt("amplitude_weight", "QUANTUM_AMPLITUDE_WEIGHT", 0.5, float)
        self.memory_bypass = opt("memory_bypass", "QUANTUM_MEMORY_BYPASS", 0, int) != 0
        self.bypass_min_survival = opt("bypass_min_survival", "QUANTUM_BYPASS_MIN_SURVIVAL", 0.25, float)
        self.memory_stream_enabled = opt("memory_stream", "QUANTUM_MEMORY_STREAM", 1, int) != 0
        self.fused_memory = opt("fused_memory", "QUANTUM_FUSED_MEMORY", 1, int) != 0
        self.use_measurement_ring = opt("measurement_ring", "QUANTUM_MEAS_RING", 1, int) != 0
        self.measurement_ring_mult = opt("measurement_ring_mult", "QUANTUM_MEAS_RING_MULT", 4, int)
        self.cascade_rounds = opt("cascade_rounds", "QUANTUM_CASCADE_ROUNDS", 1, int)
        self.use_measurement_field = opt("measurement_field", "QUANTUM_MEAS_FIELD", 0, int) != 0
        self.field_min_conf = opt("field_min_conf", "QUANTUM_FIELD_MIN_CONF", 0.55, float)
        self.field_rounds = opt("field_rounds", "QUANTUM_FIELD_ROUNDS", 2, int)
        self.use_branch_memory = opt("branch_memory", "QUANTUM_BRANCH_MEMORY", 0, int) != 0
        self.branch_margin = opt("branch_margin", "QUANTUM_BRANCH_MARGIN", 1.5, float)
        self.use_memory_coherence = opt("memory_coherence", "QUANTUM_MEMORY_COHERENCE", 1, int) != 0
        self.probe_period = opt("probe_period", "QUANTUM_PROBE_PERIOD", 0, int)
        self.probe_width = opt("probe_width", "QUANTUM_PROBE_WIDTH", 2, int)
        self.probe_confidence = opt("probe_confidence", "QUANTUM_PROBE_CONFIDENCE", 0.95, float)
        self.probe_adaptive = opt("probe_adaptive", "QUANTUM_PROBE_ADAPTIVE", 1, int) != 0
        if self.memory_bypass:
            # Double-buffered pinned CPU gates let the host use last step's eligibility
            # without synchronizing on the current step's GPU confidence computation.
            self._bypass_gate_gpu = torch.zeros((self.max_num_reqs, 2), dtype=torch.float32, device=device)
            self._bypass_gate_cpu = [torch.zeros((self.max_num_reqs, 2), dtype=torch.float32,
                                                 pin_memory=True) for _ in range(2)]
            self._bypass_events = [torch.cuda.Event() for _ in range(2)]
            self._bypass_write_slot = 0
            self._bypass_last_slot = -1
            # Absorbing zero-draft mode: once a request skips the draft model,
            # keep it memory-only until completion. This avoids silently using a
            # draft KV/state trajectory that missed committed catch-up tokens.
            self._bypass_locked = set()
        self.suffix = SuffixSpeculator(vllm_config, device, req_states) if self.use_suffix else None
        self.memory_stream = None
        self.memory_event = None
        if self.suffix is not None and device.type == "cuda" and self.memory_stream_enabled:
            # Memory proposals do not depend on draft-model activations. A side
            # stream lets them execute in parallel with MTP/DSpark drafting.
            self.memory_stream = torch.cuda.Stream(device=device)
            self.memory_event = torch.cuda.Event()
        K = self.num_speculative_steps
        self.prev_drafts = torch.full((self.max_num_reqs, K), -1, dtype=torch.int64, device=device)
        self.prev_len = torch.zeros(self.max_num_reqs, dtype=torch.int64, device=device)
        self.pos_arange = torch.arange(K, device=device)
        self.probe_phase = torch.zeros(self.max_num_reqs, dtype=torch.int32, device=device)
        self.memory_horizon = torch.zeros(self.max_num_reqs, dtype=torch.int32, device=device)
        # Empirical-Bayes prior by exact suffix-match length bucket.
        self.match_prior = torch.tensor([0.20, 0.30, 0.45, 0.55, 0.65, 0.72, 0.82, 0.90, 0.95],
                                        device=device, dtype=torch.float32)
        self.match_prior_alpha = float(os.environ.get("QUANTUM_MATCH_PRIOR_ALPHA", "8"))
        self.match_prior_scale = float(os.environ.get("QUANTUM_MATCH_PRIOR_SCALE", "1"))
        self.suffix_ucb = float(os.environ.get("QUANTUM_SUFFIX_UCB", "0"))
        self.corpus_prior_scale = float(os.environ.get("QUANTUM_CORPUS_PRIOR_SCALE", "1"))
        self.measurements = torch.full((self.max_num_reqs, K + 1), -1, dtype=torch.int64, device=device)
        self.measurement_margins = torch.zeros((self.max_num_reqs, K + 1), dtype=torch.float32, device=device)
        self.measurement_alt = torch.full((self.max_num_reqs, K + 1), -1, dtype=torch.int64, device=device)
        self.ring_width = max(K + 1, (K + 1) * max(1, self.measurement_ring_mult))
        self.ring_measurements = torch.full((self.max_num_reqs, self.ring_width), -1, dtype=torch.int64, device=device)
        self.ring_margins = torch.zeros((self.max_num_reqs, self.ring_width), dtype=torch.float32, device=device)
        self.ring_alt = torch.full((self.max_num_reqs, self.ring_width), -1, dtype=torch.int64, device=device)
        self.ring_pos = torch.full((self.max_num_reqs, self.ring_width), -1, dtype=torch.int64, device=device)
        self.ring_ctx = torch.full((self.max_num_reqs, self.ring_width), -1, dtype=torch.int64, device=device)
        self.measurement_field = None
        if self.use_measurement_field and TRITON_FIELD_AVAILABLE and device.type == "cuda":
            self.measurement_field = ContextMeasurementField(
                self.max_num_reqs, K, device, min_conf=self.field_min_conf)
        self.jacobi_mask = torch.zeros((self.max_num_reqs, K), dtype=torch.bool, device=device)
        self.jacobi_stats = torch.zeros((K, 2), dtype=torch.float32, device=device)
        self.jacobi_prior = float(os.environ.get("QUANTUM_JACOBI_PRIOR", "0.55"))
        self.jacobi_prior_alpha = float(os.environ.get("QUANTUM_JACOBI_PRIOR_ALPHA", "8"))
        self.jacobi_ucb = float(os.environ.get("QUANTUM_JACOBI_UCB", "0"))
        if self.use_measurements:
            global _MEASUREMENTS, _MEASUREMENT_MARGINS, _MEASUREMENT_ALT
            global _RING_MEASUREMENTS, _RING_MARGINS, _RING_ALT, _RING_POS, _RING_CTX, _TOKEN_IDS, _RING_WIDTH, _RING_WAYS
            _MEASUREMENTS = self.measurements
            _MEASUREMENT_MARGINS = self.measurement_margins if (self.use_amplitude or self.use_branch_memory or self.use_measurement_field) else None
            _MEASUREMENT_ALT = self.measurement_alt if self.use_branch_memory else None
            if self.use_measurement_ring:
                _RING_MEASUREMENTS = self.ring_measurements
                _RING_MARGINS = self.ring_margins
                _RING_ALT = self.ring_alt
                _RING_POS = self.ring_pos
                _RING_CTX = self.ring_ctx
                _TOKEN_IDS = self.req_states.all_token_ids.gpu
                _RING_WIDTH = self.ring_width
                _RING_WAYS = max(1, self.measurement_ring_mult)
            else:
                _RING_MEASUREMENTS = _RING_MARGINS = _RING_ALT = _RING_POS = _RING_CTX = None
                _TOKEN_IDS = None
                _RING_WIDTH = 1
                _RING_WAYS = 1
            _measurement_capture_patch()

    def add_request(self, req_index: int) -> None:
        super().add_request(req_index)
        self.prev_drafts[req_index].fill_(-1)
        self.prev_len[req_index] = 0
        self.probe_phase[req_index] = 0
        self.memory_horizon[req_index] = 0
        self.ring_measurements[req_index].fill_(-1)
        self.ring_margins[req_index].zero_()
        self.ring_alt[req_index].fill_(-1)
        self.ring_pos[req_index].fill_(-1)
        self.ring_ctx[req_index].fill_(-1)
        if self.memory_bypass:
            self._bypass_gate_gpu[req_index].zero_()
            self._bypass_locked.discard(int(req_index))
        if self.measurement_field is not None:
            self.measurement_field.keys[req_index].zero_()
        if self.suffix is not None:
            self.suffix.add_request(req_index)

    def on_requests_finished(self, finished_req_ids):
        super().on_requests_finished(finished_req_ids)
        if self.suffix is not None:
            self.suffix.on_requests_finished(finished_req_ids)

    def reset_state(self) -> None:
        super().reset_state()
        self.prev_drafts.fill_(-1)
        self.prev_len.zero_()
        if self.measurement_field is not None:
            self.measurement_field.reset()
        if self.suffix is not None:
            self.suffix.reset_state()

    def propose(self, input_batch, attn_metadata, slot_mappings, last_hidden_states,
                aux_hidden_states, num_sampled, num_rejected, last_sampled,
                next_prefill_tokens, temperature, seeds, dp_sync_state=None,
                dummy_run=False, skip_attn_for_dummy_run=False, mm_inputs=None,
                is_profile=False, num_speculative_tokens=None):
        _wait_measurement_capture(self.device)
        outer_k = self.num_speculative_steps if num_speculative_tokens is None else num_speculative_tokens
        mtp_k = min(self.mtp_len, outer_k)
        n = input_batch.num_reqs
        idx = input_batch.idx_mapping
        K = self.num_speculative_steps
        pre_sd = None
        memory_async = False
        stale_bypass_ok = False
        if self.memory_bypass:
            ids = input_batch.idx_mapping_np[:n]
            locked_bypass_ok = bool(len(ids) and all(int(x) in self._bypass_locked for x in ids))
        else:
            locked_bypass_ok = False
        if self.memory_bypass and self._bypass_last_slot >= 0:
            last_slot = self._bypass_last_slot
            if self._bypass_events[last_slot].query():
                ids = input_batch.idx_mapping_np[:n]
                gates = self._bypass_gate_cpu[last_slot].numpy()[ids]
                stale_bypass_ok = bool(np.all((gates[:, 0] > 0.5)
                                              & (gates[:, 1] >= self.bypass_min_survival)))
        stale_bypass_ok = stale_bypass_ok or locked_bypass_ok
        if (self.memory_bypass and self.suffix is not None and not dummy_run
                and not is_profile and n <= self.suffix_max_batch):
            pre_sd = self.suffix.propose(
                input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states,
                num_sampled, num_rejected, last_sampled, next_prefill_tokens, temperature, seeds,
                dp_sync_state=dp_sync_state, dummy_run=dummy_run,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run, mm_inputs=mm_inputs,
                is_profile=is_profile, num_speculative_tokens=outer_k)
            conf = None
            gate_fused = False
            if (self.suffix.enable_adaptive_verification and self.fused_memory
                    and TRITON_MEMORY_AVAILABLE and pre_sd.is_cuda):
                conf = self.suffix.draft_token_confidence_probs[:n, :outer_k]
                quantum_suffix_tail_fused(
                    pre_sd[:, :outer_k], conf, pre_sd[:, :outer_k], conf,
                    self.suffix.num_valid[:n], self.suffix.last_bucket,
                    self.suffix.accept_stats, self.match_prior, idx,
                    self._bypass_gate_gpu,
                    outer_k=outer_k, tail_start=outer_k,
                    match_prior_alpha=self.match_prior_alpha,
                    match_prior_scale=self.match_prior_scale,
                    corpus_prior_scale=self.corpus_prior_scale,
                    suffix_ucb=self.suffix_ucb)
                gate_fused = True
            if self.suffix.enable_adaptive_verification and not gate_fused:
                bucket = self.suffix.last_bucket[idx].long().clamp_min(0)
                stats = self.suffix.accept_stats[bucket, :outer_k].float()
                acc = stats[:, :, 0]
                obs = stats[:, :, 1]
                prior = self.match_prior[(bucket % 9).clamp(max=8)].unsqueeze(1) * self.match_prior_scale
                alpha = self.match_prior_alpha
                conf = (acc + prior * alpha) / (obs + alpha)
                valid = self.suffix.num_valid[:n].unsqueeze(1) > self.pos_arange[:outer_k].unsqueeze(0)
                conf = torch.where(valid, conf, torch.zeros_like(conf))
                self.suffix.draft_token_confidence_probs[:n, :outer_k] = conf
                survival = conf.clamp_min(1e-3).log().sum(dim=1).exp()
                full = self.suffix.num_valid[:n] >= outer_k
                self._bypass_gate_gpu[idx, 0] = full.float()
                self._bypass_gate_gpu[idx, 1] = survival
            if conf is not None:
                # Publish this step's gate asynchronously for the next step. The host
                # never synchronizes on current GPU state; stale gates merely cause a
                # wasted draft or a missed bypass, never a correctness change.
                wslot = self._bypass_write_slot
                self._bypass_gate_cpu[wslot].copy_(self._bypass_gate_gpu, non_blocking=True)
                self._bypass_events[wslot].record()
                self._bypass_last_slot = wslot
                self._bypass_write_slot ^= 1
                # Batch rows share one draft-model launch, so bypassing is all-or-nothing.
                if stale_bypass_ok:
                    self._bypass_locked.update(int(x) for x in input_batch.idx_mapping_np[:n])
                    drafts = pre_sd[:, :outer_k].clone()
                    chain_conf = conf.clone()
                    if (self.measurement_field is not None and drafts.is_cuda
                            and not is_profile):
                        self.measurement_field.ingest(self.measurements, idx, outer_k, self.measurement_margins)
                        self.measurement_field.query(
                            self.req_states.all_token_ids.gpu,
                            self.req_states.total_len.gpu,
                            drafts[:, :outer_k], chain_conf[:, :outer_k],
                            idx, outer_k, rounds=max(1, self.field_rounds))
                    if self.use_jacobi:
                        pos = self.pos_arange.unsqueeze(0)
                        accepted = (num_sampled.long() - 1).clamp_min(0)
                        verified = accepted + num_rejected.long()
                        observed = ((pos <= accepted.unsqueeze(1)) & (pos < verified.unsqueeze(1))
                                    & self.jacobi_mask[idx])
                        hit = observed & (pos < accepted.unsqueeze(1))
                        self.jacobi_stats[:, 0] += hit.sum(dim=0).float()
                        self.jacobi_stats[:, 1] += observed.sum(dim=0).float()
                        self.jacobi_mask[idx, :] = False
                    fused_bypass_memory = False
                    if (self.use_jacobi and self.fused_memory and TRITON_MEMORY_AVAILABLE
                            and drafts.is_cuda):
                        quantum_memory_tail_fused(
                            drafts[:, :outer_k], chain_conf[:, :outer_k],
                            self.prev_drafts, self.measurements, self.measurement_margins,
                            self.req_states.total_len.gpu, self.prev_len, idx,
                            self.jacobi_stats, self.jacobi_mask,
                            outer_k=outer_k, tail_start=1,
                            jacobi_prior=self.jacobi_prior,
                            prior_alpha=self.jacobi_prior_alpha,
                            jacobi_ucb=self.jacobi_ucb,
                            amplitude_weight=self.amplitude_weight,
                            use_measurements=self.use_measurements,
                            use_amplitude=self.use_amplitude,
                            use_branch=self.use_branch_memory,
                            use_coherence=self.use_memory_coherence,
                            branch_margin=self.branch_margin,
                            measurement_alt=self.measurement_alt, horizon=self.memory_horizon,
                            **_measurement_ring_kwargs(self))
                        fused_bypass_memory = True
                    if self.use_jacobi and not fused_bypass_memory:
                        # A zero-draft step can still use the retrospective fixed-point
                        # field. Unlike the MTP hybrid path there is no protected model
                        # prefix, so memory may replace any position where its posterior
                        # is better than the suffix chain that triggered the bypass.
                        cur = self.req_states.total_len.gpu[idx].long()
                        shift = (cur - self.prev_len[idx]).clamp(0, K - 1)
                        src = self.pos_arange[:outer_k].unsqueeze(0) + shift.unsqueeze(1)
                        valid_draft = (src < K) & (shift.unsqueeze(1) > 0)
                        valid_meas = (src <= K) & (shift.unsqueeze(1) > 0)
                        jac = torch.gather(self.prev_drafts[idx], 1, src.clamp(max=K - 1))
                        live = valid_draft
                        if self.use_measurements:
                            jac_meas = torch.gather(self.measurements[idx], 1, src.clamp(max=K))
                            use_meas = valid_meas & (jac_meas >= 0)
                            jac = torch.where(use_meas, jac_meas, jac)
                            live = use_meas | (valid_draft & ~use_meas)
                            if self.use_memory_coherence:
                                live = live & _causal_coherence_mask(drafts, self.prev_drafts, idx, src, shift, outer_k, K)
                        if self.use_memory_coherence:
                            live = live & _causal_coherence_mask(drafts, self.prev_drafts, idx, src, shift, outer_k, K)
                        js = self.jacobi_stats[:outer_k, :]
                        jc = ((js[:, 0] + self.jacobi_prior * self.jacobi_prior_alpha)
                              / (js[:, 1] + self.jacobi_prior_alpha))
                        jgrid = jc.unsqueeze(0).expand_as(chain_conf)
                        use_jac = live & (jac >= 0) & (jgrid > chain_conf)
                        drafts = torch.where(use_jac, jac, drafts)
                        chain_conf = torch.where(use_jac, jgrid, chain_conf)
                        self.jacobi_mask[idx, :outer_k] = self.jacobi_mask[idx, :outer_k] | use_jac
                    self.draft_token_confidence_probs[:n, :outer_k] = chain_conf
                    if (self.probe_period > 0 and TRITON_MEMORY_AVAILABLE
                            and self.draft_token_confidence_probs.is_cuda):
                        quantum_probe_waveform(
                            self.draft_token_confidence_probs[:n, :outer_k],
                            self.probe_phase, idx, num_sampled, outer_k,
                            self.probe_period, self.probe_width, self.probe_confidence,
                            adaptive=self.probe_adaptive, horizon=self.memory_horizon)
                    if not fused_bypass_memory:
                        self.prev_drafts[idx, :outer_k] = drafts
                    if not fused_bypass_memory:
                        self.prev_len[idx] = self.req_states.total_len.gpu[idx].long()
                        if self.use_measurements:
                            self.measurements.fill_(-1)
                            if self.use_amplitude or self.use_branch_memory:
                                self.measurement_margins.zero_()
                            if self.use_branch_memory:
                                self.measurement_alt.fill_(-1)
                    return drafts
        if (self.suffix is not None and not self.memory_bypass and not dummy_run
                and not is_profile and n <= self.suffix_max_batch
                and self.memory_stream is not None
                and not torch.cuda.is_current_stream_capturing()):
            current_stream = torch.cuda.current_stream(self.device)
            self.memory_stream.wait_stream(current_stream)
            with torch.cuda.stream(self.memory_stream):
                pre_sd = self.suffix.propose(
                    input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states,
                    num_sampled, num_rejected, last_sampled, next_prefill_tokens, temperature, seeds,
                    dp_sync_state=dp_sync_state, dummy_run=dummy_run,
                    skip_attn_for_dummy_run=skip_attn_for_dummy_run, mm_inputs=mm_inputs,
                    is_profile=is_profile, num_speculative_tokens=outer_k)
            self.memory_event.record(self.memory_stream)
            memory_async = True
        drafts = super().propose(
            input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states,
            num_sampled, num_rejected, last_sampled, next_prefill_tokens, temperature, seeds,
            dp_sync_state=dp_sync_state, dummy_run=dummy_run,
            skip_attn_for_dummy_run=skip_attn_for_dummy_run, mm_inputs=mm_inputs,
            is_profile=is_profile, num_speculative_tokens=mtp_k)
        if dummy_run:
            return drafts
        if self.use_jacobi and not dummy_run:
            pos = self.pos_arange.unsqueeze(0)
            accepted = (num_sampled.long() - 1).clamp_min(0)
            verified = accepted + num_rejected.long()
            observed = ((pos <= accepted.unsqueeze(1)) & (pos < verified.unsqueeze(1))
                        & self.jacobi_mask[idx])
            hit = observed & (pos < accepted.unsqueeze(1))
            self.jacobi_stats[:, 0] += hit.sum(dim=0).float()
            self.jacobi_stats[:, 1] += observed.sum(dim=0).float()
            self.jacobi_mask[idx, :] = False
        if mtp_k < outer_k:
            drafts[:, mtp_k:outer_k] = -1
        if memory_async:
            torch.cuda.current_stream(self.device).wait_event(self.memory_event)
        if self.suffix is not None and n <= self.suffix_max_batch:
            sd = pre_sd if pre_sd is not None else self.suffix.propose(
                input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states,
                num_sampled, num_rejected, last_sampled, next_prefill_tokens, temperature, seeds,
                dp_sync_state=dp_sync_state, dummy_run=dummy_run,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run, mm_inputs=mm_inputs,
                is_profile=is_profile, num_speculative_tokens=outer_k)
            suffix_tail_fused = False
            if (self.mix_mode == "tail" and self.suffix.enable_adaptive_verification
                    and self.fused_memory and TRITON_MEMORY_AVAILABLE and drafts.is_cuda
                    and not self.memory_bypass):
                quantum_suffix_tail_fused(
                    drafts[:, :outer_k], self.draft_token_confidence_probs[:n, :outer_k],
                    sd[:n, :outer_k], self.suffix.draft_token_confidence_probs[:n, :outer_k],
                    self.suffix.num_valid[:n], self.suffix.last_bucket,
                    self.suffix.accept_stats, self.match_prior, idx, None,
                    outer_k=outer_k, tail_start=mtp_k,
                    match_prior_alpha=self.match_prior_alpha,
                    match_prior_scale=self.match_prior_scale,
                    corpus_prior_scale=self.corpus_prior_scale,
                    suffix_ucb=self.suffix_ucb)
                suffix_tail_fused = True
            if self.suffix.enable_adaptive_verification and not suffix_tail_fused:
                bucket = self.suffix.last_bucket[idx].long().clamp_min(0)
                stats = self.suffix.accept_stats[bucket, :outer_k].float()
                acc = stats[:, :, 0]
                obs = stats[:, :, 1]
                prior = self.match_prior[(bucket % 9).clamp(max=8)].unsqueeze(1) * self.match_prior_scale
                if self.corpus_prior_scale != 1.0:
                    is_corpus = (bucket // 9 == 1).float().unsqueeze(1)
                    prior = prior * (1.0 + is_corpus * (self.corpus_prior_scale - 1.0))
                alpha = self.match_prior_alpha
                conf = (acc + prior * alpha) / (obs + alpha)
                if self.suffix_ucb:
                    conf = (conf + self.suffix_ucb / torch.sqrt(obs + 1.0)).clamp(max=0.99)
                valid = self.suffix.num_valid[:n].unsqueeze(1) > self.pos_arange[:outer_k].unsqueeze(0)
                self.suffix.draft_token_confidence_probs[:n, :outer_k] = torch.where(
                    valid, conf, torch.zeros_like(conf))
            if self.mix_mode == "confidence":
                # Collapse each request to one coherent world: mixing individual positions
                # would leave MTP suffixes conditioned on tokens they did not actually
                # follow. Compare survival probability of the two complete chains.
                mc = self.draft_token_confidence_probs[:n, :outer_k].clamp_min(1e-3)
                sc = self.suffix.draft_token_confidence_probs[:n, :outer_k].clamp_min(1e-3)
                # Compare in log space: K=12/16 chain survivals routinely underflow
                # fp32 products to zero, which would disable the whole-chain switch.
                ms = mc.log().sum(dim=1)
                ss = sc.log().sum(dim=1)
                # A long exact suffix match is strong evidence even before its online
                # acceptance statistics warm up.
                take = (ss > ms + torch.log1p(torch.tensor(self.mix_margin, device=ms.device)))[:, None]
                drafts[:, :outer_k] = torch.where(take, sd[:n, :outer_k], drafts[:, :outer_k])
                self.draft_token_confidence_probs[:n, :outer_k] = torch.where(
                    take, sc, self.draft_token_confidence_probs[:n, :outer_k])
            elif self.mix_mode == "stitch":
                # Coherent overlap stitching. A raw MTP-prefix/suffix-tail splice is
                # usually conditioned on two different worlds. Here the chains may
                # only diverge at their first disagreement, so every token before the
                # suffix tail is exactly the prefix that suffix continuation followed.
                matches = (sd[:n, :outer_k] == drafts[:, :outer_k]).long()
                overlap = torch.cumprod(matches, dim=1).sum(dim=1)
                tail_pos = self.pos_arange[:outer_k].unsqueeze(0) >= overlap.unsqueeze(1)
                sc0 = self.suffix.draft_token_confidence_probs[:n, :outer_k].clamp_min(1e-3)
                mc0 = self.draft_token_confidence_probs[:n, :outer_k].clamp_min(1e-3)
                # Compare only the divergent tails; the shared overlap cancels exactly.
                # Stitching is therefore cost-aware rather than an unconditional win for
                # suffix memory on natural text where its continuation is weak.
                sl = (sc0.log() * tail_pos).sum(dim=1)
                ml = (mc0.log() * tail_pos).sum(dim=1)
                can_stitch = ((overlap >= self.stitch_min_overlap)
                              & (sl > ml + torch.log1p(torch.tensor(self.mix_margin, device=sl.device))))[:, None]
                use_suffix_tail = can_stitch & tail_pos
                drafts[:, :outer_k] = torch.where(
                    use_suffix_tail, sd[:n, :outer_k], drafts[:, :outer_k])
                sc = self.suffix.draft_token_confidence_probs[:n, :outer_k]
                cur = self.draft_token_confidence_probs[:n, :outer_k]
                self.draft_token_confidence_probs[:n, :outer_k] = torch.where(
                    use_suffix_tail, sc, cur)
            else:
                # MTP owns the high-confidence prefix; suffix memory extends the chain.
                if not suffix_tail_fused:
                    drafts[:, mtp_k:outer_k] = sd[:n, mtp_k:outer_k]
                    self.draft_token_confidence_probs[:n, mtp_k:outer_k] = (
                        self.suffix.draft_token_confidence_probs[:n, mtp_k:outer_k])
        field_active = (self.measurement_field is not None and drafts.is_cuda
                        and not is_profile)
        if field_active:
            # Ingest last verification epoch before the fused memory path clears it.
            self.measurement_field.ingest(self.measurements, idx, outer_k, self.measurement_margins)
        fused_memory_applied = False
        if (self.use_jacobi and mtp_k < outer_k and self.fused_memory
                and TRITON_MEMORY_AVAILABLE and drafts.is_cuda):
            quantum_memory_tail_fused(
                drafts[:, :outer_k], self.draft_token_confidence_probs[:n, :outer_k],
                self.prev_drafts, self.measurements, self.measurement_margins,
                self.req_states.total_len.gpu, self.prev_len, idx,
                self.jacobi_stats, self.jacobi_mask,
                outer_k=outer_k, tail_start=max(mtp_k, 1),
                jacobi_prior=self.jacobi_prior, prior_alpha=self.jacobi_prior_alpha,
                jacobi_ucb=self.jacobi_ucb, amplitude_weight=self.amplitude_weight,
                use_measurements=self.use_measurements, use_amplitude=self.use_amplitude,
                use_branch=self.use_branch_memory,
                use_coherence=self.use_memory_coherence, branch_margin=self.branch_margin,
                measurement_alt=self.measurement_alt, horizon=self.memory_horizon,
                            **_measurement_ring_kwargs(self))
            fused_memory_applied = True
        if self.use_jacobi and mtp_k < outer_k and not fused_memory_applied:
            cur = self.req_states.total_len.gpu[idx].long()
            oldlen = self.prev_len[idx]
            shift = (cur - oldlen).clamp(0, K - 1)
            src = self.pos_arange[:outer_k].unsqueeze(0) + shift.unsqueeze(1)
            valid_draft = (src < K) & (shift.unsqueeze(1) > 0)
            valid_meas = (src <= K) & (shift.unsqueeze(1) > 0)
            old_draft = self.prev_drafts[idx]
            jac = torch.gather(old_draft, 1, src.clamp(max=K - 1))
            live = valid_draft
            if self.use_measurements:
                # Rejected-position target measurements are stronger than old draft
                # tokens: they already include target-model corrections near the fixed point.
                old_meas = self.measurements[idx]
                jac_meas = torch.gather(old_meas, 1, src.clamp(max=K))
                use_meas = valid_meas & (jac_meas >= 0)
                jac = torch.where(use_meas, jac_meas, jac)
                live = use_meas | (valid_draft & ~use_meas)
                if self.use_memory_coherence:
                    live = live & _causal_coherence_mask(drafts, self.prev_drafts, idx, src, shift, outer_k, K)
            # Fixed-point history is most useful beyond the learned MTP prefix. It only
            # overwrites suffix slots where it actually has a live retrospective guess.
            tail = slice(max(mtp_k, 1), outer_k)
            jact = jac[:, tail]
            if self.use_branch_memory and self.use_measurements:
                jact = _runnerup_resonance(
                    jact, drafts[:, tail], self.measurement_alt, self.measurement_margins,
                    idx, src, use_meas, tail, self.branch_margin)
            ok = live[:, tail] & (jact >= 0)
            drafts[:, tail] = torch.where(ok, jact, drafts[:, tail])
            if self.use_memory_coherence:
                live = live & _causal_coherence_mask(drafts, self.prev_drafts, idx, src, shift, outer_k, K)
            jstats = self.jacobi_stats[tail, :]
            jconf = ((jstats[:, 0] + self.jacobi_prior * self.jacobi_prior_alpha)
                     / (jstats[:, 1] + self.jacobi_prior_alpha))
            if self.jacobi_ucb:
                jconf = (jconf + self.jacobi_ucb / torch.sqrt(jstats[:, 1] + 1.0)).clamp(max=0.99)
            jconf_grid = jconf.unsqueeze(0).expand_as(self.draft_token_confidence_probs[:n, tail])
            if self.use_amplitude and self.use_measurements:
                old_margins = self.measurement_margins[idx]
                marg = torch.gather(old_margins, 1, src.clamp(max=K))[:, tail]
                amp = torch.sigmoid((marg - 1.5) * 1.5).clamp(1e-3, 0.99)
                w = self.amplitude_weight
                jconf_grid = torch.exp((1.0 - w) * torch.log(jconf_grid.clamp_min(1e-3))
                                       + w * torch.log(amp))
            self.draft_token_confidence_probs[:n, tail] = torch.where(
                ok, jconf_grid,
                self.draft_token_confidence_probs[:n, tail])
            self.jacobi_mask[idx, tail] = self.jacobi_mask[idx, tail] | ok
        if field_active:
            # Iterate because field substitutions change deeper context keys. The
            # terminal pass stores keys for the closest available fixed point.
            self.measurement_field.query(
                self.req_states.all_token_ids.gpu, self.req_states.total_len.gpu,
                drafts[:, :outer_k], self.draft_token_confidence_probs[:n, :outer_k],
                idx, outer_k, rounds=max(1, self.field_rounds))
        if self.probe_period > 0:
            if TRITON_MEMORY_AVAILABLE and self.draft_token_confidence_probs.is_cuda:
                quantum_probe_waveform(
                    self.draft_token_confidence_probs[:n, :outer_k],
                    self.probe_phase, idx, num_sampled, outer_k,
                    self.probe_period, self.probe_width, self.probe_confidence,
                    adaptive=self.probe_adaptive, horizon=self.memory_horizon)
            else:
                next_phase = self.probe_phase[idx] + 1
                period = torch.full_like(next_phase, self.probe_period)
                if self.probe_adaptive:
                    # Long accepted jumps invalidate more retrospective memory, so the
                    # waveform shortens; rejections leave fresh measurements and wait longer.
                    period = (period - num_sampled.to(torch.int32)).clamp_min(1)
                phase = (next_phase % period) == 0
                self.probe_phase[idx] = torch.where(phase, torch.zeros_like(next_phase), next_phase)
                pos = self.pos_arange[:outer_k].unsqueeze(0)
                if self.probe_adaptive:
                    # Rejection-heavy horizons need wider probes; long jumps already
                    # measure many positions and only need a narrow horizon probe.
                    width = torch.full_like(num_sampled.to(torch.int32), self.probe_width)
                    width = width + (num_sampled <= 1).to(torch.int32) - (num_sampled >= 4).to(torch.int32)
                    width = width.clamp(1, self.probe_width + 2)
                else:
                    width = torch.full_like(num_sampled.to(torch.int32), self.probe_width)
                probe_pos = pos >= (outer_k - width).clamp_min(1).unsqueeze(1)
                boost = phase.unsqueeze(1) & probe_pos
                cur_conf = self.draft_token_confidence_probs[:n, :outer_k]
                self.draft_token_confidence_probs[:n, :outer_k] = torch.where(
                    boost, cur_conf.clamp_min(self.probe_confidence), cur_conf)
        if not fused_memory_applied or field_active:
            self.prev_drafts[idx, :outer_k] = drafts[:, :outer_k]
            self.prev_len[idx] = self.req_states.total_len.gpu[idx].long()
        if self.use_measurements and not fused_memory_applied:
            # Measurements belong to one verification epoch. Positions trimmed by
            # adaptive verification must not reappear later as stale fixed-point guesses.
            self.measurements.fill_(-1)
            if self.use_amplitude or self.use_branch_memory:
                self.measurement_margins.zero_()
            if self.use_branch_memory:
                self.measurement_alt.fill_(-1)
        return drafts


def register():
    try:
        register_speculative_method("quantum", QuantumSpeculatorConfig)
    except ValueError as e:
        if "already registered" not in str(e):
            raise

# --- Experimental DSpark-backed quantum memory extension ---
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator


class QuantumDSparkSpeculatorConfig(DSparkSpeculatorConfig):
    base_method = "quantumd"
    supported_options = DSparkSpeculatorConfig.supported_options | {"speculator_options"}
    speculator_class = "quantum_infer_vllm.spec.QuantumDSparkSpeculator"


class QuantumDSparkSpeculator(DSparkSpeculator):
    """DSpark parallel prefix plus coherent suffix/Jacobi memory tail.

    The DSpark checkpoint has block_size 8. Keep its parallel query block at eight
    tokens while vLLM's outer verification chain can be longer; retrospective
    measurement memory fills the tail without any extra sequential draft pass.
    """

    def __init__(self, vllm_config, device, req_states=None):
        super().__init__(vllm_config, device)
        assert req_states is not None
        self.req_states = req_states
        spec_opts = getattr(vllm_config.speculative_config, "speculator_options", None) or {}

        def opt(name, env_name, default, cast):
            return cast(spec_opts.get(name, os.environ.get(env_name, str(default))))

        self.dspark_len = opt("dspark_len", "QUANTUM_DSPARK_LEN", 8, int)
        self.num_query_per_req = min(self.dspark_len, self.num_speculative_steps)
        self._anchor_idx = (torch.arange(self.max_num_reqs, dtype=torch.int64, device=device)
                            * self.num_query_per_req)
        self.use_suffix = opt("suffix", "QUANTUM_SUFFIX", 1, int) != 0
        self.suffix_max_batch = opt("suffix_max_batch", "QUANTUM_SUFFIX_MAX_BATCH", 32, int)
        self.mix_mode = str(spec_opts.get("mix", os.environ.get("QUANTUM_MIX", "tail")))
        self.mix_margin = opt("mix_margin", "QUANTUM_MIX_MARGIN", 0.10, float)
        self.stitch_min_overlap = opt("stitch_min_overlap", "QUANTUM_STITCH_MIN_OVERLAP", 2, int)
        self.use_jacobi = opt("jacobi", "QUANTUM_JACOBI", 1, int) != 0
        self.use_measurements = opt("measurements", "QUANTUM_MEAS", 1, int) != 0
        self.use_amplitude = False
        self.amplitude_weight = 0.5
        self.suffix = SuffixSpeculator(vllm_config, device, req_states) if self.use_suffix else None
        K = self.num_speculative_steps
        self.prev_drafts = torch.full((self.max_num_reqs, K), -1, dtype=torch.int64, device=device)
        self.prev_len = torch.zeros(self.max_num_reqs, dtype=torch.int64, device=device)
        self.pos_arange = torch.arange(K, device=device)
        self.probe_phase = torch.zeros(self.max_num_reqs, dtype=torch.int32, device=device)
        self.memory_horizon = torch.zeros(self.max_num_reqs, dtype=torch.int32, device=device)
        self.match_prior = torch.tensor([0.20, 0.30, 0.45, 0.55, 0.65, 0.72, 0.82, 0.90, 0.95],
                                        device=device, dtype=torch.float32)
        self.match_prior_alpha = float(os.environ.get("QUANTUM_MATCH_PRIOR_ALPHA", "8"))
        self.match_prior_scale = float(os.environ.get("QUANTUM_MATCH_PRIOR_SCALE", "1"))
        self.memory_stream_enabled = opt("memory_stream", "QUANTUM_MEMORY_STREAM", 1, int) != 0
        self.fused_memory = opt("fused_memory", "QUANTUM_FUSED_MEMORY", 1, int) != 0
        self.use_measurement_ring = opt("measurement_ring", "QUANTUM_MEAS_RING", 1, int) != 0
        self.measurement_ring_mult = opt("measurement_ring_mult", "QUANTUM_MEAS_RING_MULT", 4, int)
        self.cascade_rounds = opt("cascade_rounds", "QUANTUM_CASCADE_ROUNDS", 1, int)
        self.use_measurement_field = opt("measurement_field", "QUANTUM_MEAS_FIELD", 0, int) != 0
        self.field_min_conf = opt("field_min_conf", "QUANTUM_FIELD_MIN_CONF", 0.55, float)
        self.field_rounds = opt("field_rounds", "QUANTUM_FIELD_ROUNDS", 2, int)
        self.use_branch_memory = opt("branch_memory", "QUANTUM_BRANCH_MEMORY", 0, int) != 0
        self.branch_margin = opt("branch_margin", "QUANTUM_BRANCH_MARGIN", 1.5, float)
        self.use_memory_coherence = opt("memory_coherence", "QUANTUM_MEMORY_COHERENCE", 1, int) != 0
        self.probe_period = opt("probe_period", "QUANTUM_PROBE_PERIOD", 0, int)
        self.probe_width = opt("probe_width", "QUANTUM_PROBE_WIDTH", 2, int)
        self.probe_confidence = opt("probe_confidence", "QUANTUM_PROBE_CONFIDENCE", 0.95, float)
        self.probe_adaptive = opt("probe_adaptive", "QUANTUM_PROBE_ADAPTIVE", 1, int) != 0
        self.memory_stream = None
        self.memory_event = None
        if self.suffix is not None and device.type == "cuda" and self.memory_stream_enabled:
            self.memory_stream = torch.cuda.Stream(device=device)
            self.memory_event = torch.cuda.Event()
        self.memory_bypass = opt("memory_bypass", "QUANTUM_MEMORY_BYPASS", 0, int) != 0
        self.bypass_min_survival = opt("bypass_min_survival", "QUANTUM_BYPASS_MIN_SURVIVAL", 0.25, float)
        if self.memory_bypass:
            self._bypass_gate_gpu = torch.zeros((self.max_num_reqs, 2), dtype=torch.float32, device=device)
            self._bypass_gate_cpu = [torch.zeros((self.max_num_reqs, 2), dtype=torch.float32,
                                                 pin_memory=True) for _ in range(2)]
            self._bypass_events = [torch.cuda.Event() for _ in range(2)]
            self._bypass_write_slot = 0
            self._bypass_last_slot = -1
            self._bypass_locked = set()
        self.measurements = torch.full((self.max_num_reqs, K + 1), -1, dtype=torch.int64, device=device)
        self.measurement_margins = torch.zeros((self.max_num_reqs, K + 1), dtype=torch.float32, device=device)
        self.measurement_alt = torch.full((self.max_num_reqs, K + 1), -1, dtype=torch.int64, device=device)
        self.ring_width = max(K + 1, (K + 1) * max(1, self.measurement_ring_mult))
        self.ring_measurements = torch.full((self.max_num_reqs, self.ring_width), -1, dtype=torch.int64, device=device)
        self.ring_margins = torch.zeros((self.max_num_reqs, self.ring_width), dtype=torch.float32, device=device)
        self.ring_alt = torch.full((self.max_num_reqs, self.ring_width), -1, dtype=torch.int64, device=device)
        self.ring_pos = torch.full((self.max_num_reqs, self.ring_width), -1, dtype=torch.int64, device=device)
        self.ring_ctx = torch.full((self.max_num_reqs, self.ring_width), -1, dtype=torch.int64, device=device)
        self.measurement_field = None
        if self.use_measurement_field and TRITON_FIELD_AVAILABLE and device.type == "cuda":
            self.measurement_field = ContextMeasurementField(
                self.max_num_reqs, K, device, min_conf=self.field_min_conf)
        self.jacobi_mask = torch.zeros((self.max_num_reqs, K), dtype=torch.bool, device=device)
        self.jacobi_stats = torch.zeros((K, 2), dtype=torch.float32, device=device)
        self.jacobi_prior = float(os.environ.get("QUANTUM_JACOBI_PRIOR", "0.55"))
        self.jacobi_prior_alpha = float(os.environ.get("QUANTUM_JACOBI_PRIOR_ALPHA", "8"))
        if self.use_measurements:
            global _MEASUREMENTS, _MEASUREMENT_MARGINS, _MEASUREMENT_ALT
            global _RING_MEASUREMENTS, _RING_MARGINS, _RING_ALT, _RING_POS, _RING_CTX, _TOKEN_IDS, _RING_WIDTH, _RING_WAYS
            _MEASUREMENTS = self.measurements
            _MEASUREMENT_MARGINS = self.measurement_margins if (self.use_branch_memory or self.use_measurement_field) else None
            _MEASUREMENT_ALT = self.measurement_alt if self.use_branch_memory else None
            if self.use_measurement_ring:
                _RING_MEASUREMENTS = self.ring_measurements
                _RING_MARGINS = self.ring_margins
                _RING_ALT = self.ring_alt
                _RING_POS = self.ring_pos
                _RING_CTX = self.ring_ctx
                _TOKEN_IDS = self.req_states.all_token_ids.gpu
                _RING_WIDTH = self.ring_width
                _RING_WAYS = max(1, self.measurement_ring_mult)
            else:
                _RING_MEASUREMENTS = _RING_MARGINS = _RING_ALT = _RING_POS = _RING_CTX = None
                _TOKEN_IDS = None
                _RING_WIDTH = 1
                _RING_WAYS = 1
            _measurement_capture_patch()

    def add_request(self, req_index: int) -> None:
        super().add_request(req_index)
        self.prev_drafts[req_index].fill_(-1)
        self.prev_len[req_index] = 0
        self.probe_phase[req_index] = 0
        self.memory_horizon[req_index] = 0
        self.ring_measurements[req_index].fill_(-1)
        self.ring_margins[req_index].zero_()
        self.ring_alt[req_index].fill_(-1)
        self.ring_pos[req_index].fill_(-1)
        self.ring_ctx[req_index].fill_(-1)
        if self.memory_bypass:
            self._bypass_gate_gpu[req_index].zero_()
            self._bypass_locked.discard(int(req_index))
        if self.measurement_field is not None:
            self.measurement_field.keys[req_index].zero_()
        if self.suffix is not None:
            self.suffix.add_request(req_index)

    def on_requests_finished(self, finished_req_ids):
        super().on_requests_finished(finished_req_ids)
        if self.suffix is not None:
            self.suffix.on_requests_finished(finished_req_ids)

    def reset_state(self) -> None:
        super().reset_state()
        self.prev_drafts.fill_(-1)
        self.prev_len.zero_()
        if self.measurement_field is not None:
            self.measurement_field.reset()
        if self.suffix is not None:
            self.suffix.reset_state()

    def propose(self, input_batch, attn_metadata, slot_mappings, last_hidden_states,
                aux_hidden_states, num_sampled, num_rejected, last_sampled,
                next_prefill_tokens, temperature, seeds, dp_sync_state=None,
                dummy_run=False, skip_attn_for_dummy_run=False, mm_inputs=None,
                is_profile=False, num_speculative_tokens=None):
        _wait_measurement_capture(self.device)
        outer_k = self.num_speculative_steps if num_speculative_tokens is None else num_speculative_tokens
        n0 = input_batch.num_reqs
        pre_sd = None
        memory_async = False
        stale_bypass_ok = False
        locked_bypass_ok = False
        if self.memory_bypass:
            ids0 = input_batch.idx_mapping_np[:n0]
            locked_bypass_ok = bool(len(ids0) and all(int(x) in self._bypass_locked for x in ids0))
        if self.memory_bypass and self._bypass_last_slot >= 0:
            last_slot = self._bypass_last_slot
            if self._bypass_events[last_slot].query():
                ids = input_batch.idx_mapping_np[:n0]
                gates = self._bypass_gate_cpu[last_slot].numpy()[ids]
                stale_bypass_ok = bool(np.all((gates[:, 0] > 0.5)
                                              & (gates[:, 1] >= self.bypass_min_survival)))
        stale_bypass_ok = stale_bypass_ok or locked_bypass_ok
        if (self.suffix is not None and not dummy_run and not is_profile
                and n0 <= self.suffix_max_batch and self.memory_stream is not None
                and not torch.cuda.is_current_stream_capturing()):
            current_stream = torch.cuda.current_stream(self.device)
            self.memory_stream.wait_stream(current_stream)
            with torch.cuda.stream(self.memory_stream):
                pre_sd = self.suffix.propose(
                    input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states,
                    num_sampled, num_rejected, last_sampled, next_prefill_tokens, temperature, seeds,
                    dp_sync_state=dp_sync_state, dummy_run=dummy_run,
                    skip_attn_for_dummy_run=skip_attn_for_dummy_run, mm_inputs=mm_inputs,
                    is_profile=is_profile, num_speculative_tokens=outer_k)
            self.memory_event.record(self.memory_stream)
            memory_async = True
        if stale_bypass_ok:
            drafts = None
        else:
            drafts = super().propose(
                input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states,
                num_sampled, num_rejected, last_sampled, next_prefill_tokens, temperature, seeds,
                dp_sync_state=dp_sync_state, dummy_run=dummy_run,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run, mm_inputs=mm_inputs,
                is_profile=is_profile, num_speculative_tokens=num_speculative_tokens)
        if dummy_run:
            return drafts
        n = input_batch.num_reqs
        idx = input_batch.idx_mapping
        K = self.num_speculative_steps
        dlen = min(self.dspark_len, outer_k)
        if drafts is not None and dlen < outer_k:
            drafts[:, dlen:outer_k] = -1
        if self.use_jacobi:
            pos = self.pos_arange.unsqueeze(0)
            accepted = (num_sampled.long() - 1).clamp_min(0)
            verified = accepted + num_rejected.long()
            observed = ((pos <= accepted.unsqueeze(1)) & (pos < verified.unsqueeze(1))
                        & self.jacobi_mask[idx])
            hit = observed & (pos < accepted.unsqueeze(1))
            self.jacobi_stats[:, 0] += hit.sum(dim=0).float()
            self.jacobi_stats[:, 1] += observed.sum(dim=0).float()
            self.jacobi_mask[idx, :] = False
        if memory_async:
            torch.cuda.current_stream(self.device).wait_event(self.memory_event)
        if self.suffix is not None and n <= self.suffix_max_batch:
            sd = pre_sd if pre_sd is not None else self.suffix.propose(
                input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states,
                num_sampled, num_rejected, last_sampled, next_prefill_tokens, temperature, seeds,
                dp_sync_state=dp_sync_state, dummy_run=dummy_run,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run, mm_inputs=mm_inputs,
                is_profile=is_profile, num_speculative_tokens=outer_k)
            suffix_tail_fused = False
            if (self.mix_mode == "tail" and self.suffix.enable_adaptive_verification
                    and self.fused_memory and TRITON_MEMORY_AVAILABLE and drafts.is_cuda
                    and not self.memory_bypass):
                quantum_suffix_tail_fused(
                    drafts[:, :outer_k], self.draft_token_confidence_probs[:n, :outer_k],
                    sd[:n, :outer_k], self.suffix.draft_token_confidence_probs[:n, :outer_k],
                    self.suffix.num_valid[:n], self.suffix.last_bucket,
                    self.suffix.accept_stats, self.match_prior, idx, None,
                    outer_k=outer_k, tail_start=dlen,
                    match_prior_alpha=self.match_prior_alpha,
                    match_prior_scale=self.match_prior_scale,
                    corpus_prior_scale=1.0,
                    suffix_ucb=0.0)
                suffix_tail_fused = True
            if self.suffix.enable_adaptive_verification and not suffix_tail_fused:
                bucket = self.suffix.last_bucket[idx].long().clamp_min(0)
                stats = self.suffix.accept_stats[bucket, :outer_k].float()
                acc, obs = stats[:, :, 0], stats[:, :, 1]
                prior = self.match_prior[(bucket % 9).clamp(max=8)].unsqueeze(1) * self.match_prior_scale
                conf = (acc + prior * self.match_prior_alpha) / (obs + self.match_prior_alpha)
                valid = self.suffix.num_valid[:n].unsqueeze(1) > self.pos_arange[:outer_k].unsqueeze(0)
                conf = torch.where(valid, conf, torch.zeros_like(conf))
                self.suffix.draft_token_confidence_probs[:n, :outer_k] = conf
                if self.memory_bypass:
                    survival = conf.clamp_min(1e-3).log().sum(dim=1).exp()
                    full = self.suffix.num_valid[:n] >= outer_k
                    self._bypass_gate_gpu[idx, 0] = full.float()
                    self._bypass_gate_gpu[idx, 1] = survival
                    wslot = self._bypass_write_slot
                    self._bypass_gate_cpu[wslot].copy_(self._bypass_gate_gpu, non_blocking=True)
                    self._bypass_events[wslot].record()
                    self._bypass_last_slot = wslot
                    self._bypass_write_slot ^= 1
                    if stale_bypass_ok:
                        self._bypass_locked.update(int(x) for x in input_batch.idx_mapping_np[:n])
                        drafts = sd[:n, :outer_k].clone()
                        chain_conf = conf.clone()
                        if (self.measurement_field is not None and drafts.is_cuda
                                and not is_profile):
                            self.measurement_field.ingest(self.measurements, idx, outer_k, self.measurement_margins)
                            self.measurement_field.query(
                                self.req_states.all_token_ids.gpu,
                                self.req_states.total_len.gpu,
                                drafts[:, :outer_k], chain_conf[:, :outer_k],
                                idx, outer_k, rounds=max(1, self.field_rounds))
                        fused_bypass_memory = False
                        if (self.use_jacobi and self.fused_memory and TRITON_MEMORY_AVAILABLE
                                and drafts.is_cuda):
                            quantum_memory_tail_fused(
                                drafts[:, :outer_k], chain_conf[:, :outer_k],
                                self.prev_drafts, self.measurements, self.measurement_margins,
                                self.req_states.total_len.gpu, self.prev_len, idx,
                                self.jacobi_stats, self.jacobi_mask,
                                outer_k=outer_k, tail_start=1,
                                jacobi_prior=self.jacobi_prior,
                                prior_alpha=self.jacobi_prior_alpha,
                                jacobi_ucb=self.jacobi_ucb,
                                amplitude_weight=self.amplitude_weight,
                                use_measurements=self.use_measurements,
                                use_amplitude=self.use_amplitude,
                                use_branch=self.use_branch_memory,
                                use_coherence=self.use_memory_coherence,
                                branch_margin=self.branch_margin,
                                measurement_alt=self.measurement_alt, horizon=self.memory_horizon,
                            **_measurement_ring_kwargs(self))
                            fused_bypass_memory = True
                        if self.use_jacobi and not fused_bypass_memory:
                            cur = self.req_states.total_len.gpu[idx].long()
                            shift = (cur - self.prev_len[idx]).clamp(0, K - 1)
                            src = self.pos_arange[:outer_k].unsqueeze(0) + shift.unsqueeze(1)
                            valid_draft = (src < K) & (shift.unsqueeze(1) > 0)
                            valid_meas = (src <= K) & (shift.unsqueeze(1) > 0)
                            jac = torch.gather(self.prev_drafts[idx], 1, src.clamp(max=K - 1))
                            live = valid_draft
                            if self.use_measurements:
                                jac_meas = torch.gather(self.measurements[idx], 1, src.clamp(max=K))
                                use_meas = valid_meas & (jac_meas >= 0)
                                jac = torch.where(use_meas, jac_meas, jac)
                                if self.use_branch_memory:
                                    srccl = src.clamp(max=K)
                                    alt = torch.gather(self.measurement_alt[idx], 1, srccl)
                                    marg = torch.gather(self.measurement_margins[idx], 1, srccl)
                                    resonate = (use_meas & (alt >= 0) & (marg < self.branch_margin)
                                                & (alt == drafts))
                                    jac = torch.where(resonate, alt, jac)
                                live = use_meas | (valid_draft & ~use_meas)
                                if self.use_memory_coherence:
                                    live = live & _causal_coherence_mask(drafts, self.prev_drafts, idx, src, shift, outer_k, K)
                            if self.use_memory_coherence:
                                live = live & _causal_coherence_mask(drafts, self.prev_drafts, idx, src, shift, outer_k, K)
                            js = self.jacobi_stats[:outer_k, :]
                            jc = ((js[:, 0] + self.jacobi_prior * self.jacobi_prior_alpha)
                                  / (js[:, 1] + self.jacobi_prior_alpha))
                            jgrid = jc.unsqueeze(0).expand_as(chain_conf)
                            use_jac = live & (jac >= 0) & (jgrid > chain_conf)
                            drafts = torch.where(use_jac, jac, drafts)
                            chain_conf = torch.where(use_jac, jgrid, chain_conf)
                            self.jacobi_mask[idx, :outer_k] = self.jacobi_mask[idx, :outer_k] | use_jac
                        self.draft_token_confidence_probs[:n, :outer_k] = chain_conf
                        if (self.probe_period > 0 and TRITON_MEMORY_AVAILABLE
                                and self.draft_token_confidence_probs.is_cuda):
                            quantum_probe_waveform(
                                self.draft_token_confidence_probs[:n, :outer_k],
                                self.probe_phase, idx, num_sampled, outer_k,
                                self.probe_period, self.probe_width, self.probe_confidence,
                                adaptive=self.probe_adaptive, horizon=self.memory_horizon)
                        if not fused_bypass_memory:
                            self.prev_drafts[idx, :outer_k] = drafts
                            self.prev_len[idx] = self.req_states.total_len.gpu[idx].long()
                            if self.use_measurements:
                                self.measurements.fill_(-1)
                            if self.use_branch_memory:
                                self.measurement_margins.zero_()
                                self.measurement_alt.fill_(-1)
                        return drafts
            if self.mix_mode == "confidence":
                mc = self.draft_token_confidence_probs[:n, :outer_k].clamp_min(1e-3)
                sc = self.suffix.draft_token_confidence_probs[:n, :outer_k].clamp_min(1e-3)
                take = (sc.log().sum(dim=1) > mc.log().sum(dim=1)
                        + torch.log1p(torch.tensor(self.mix_margin, device=sc.device)))[:, None]
                drafts[:, :outer_k] = torch.where(take, sd[:n, :outer_k], drafts[:, :outer_k])
                self.draft_token_confidence_probs[:n, :outer_k] = torch.where(
                    take, sc, self.draft_token_confidence_probs[:n, :outer_k])
            elif self.mix_mode == "stitch":
                matches = (sd[:n, :outer_k] == drafts[:, :outer_k]).long()
                overlap = torch.cumprod(matches, dim=1).sum(dim=1)
                tail_pos = self.pos_arange[:outer_k].unsqueeze(0) >= overlap.unsqueeze(1)
                sc0 = self.suffix.draft_token_confidence_probs[:n, :outer_k].clamp_min(1e-3)
                mc0 = self.draft_token_confidence_probs[:n, :outer_k].clamp_min(1e-3)
                sl = (sc0.log() * tail_pos).sum(dim=1)
                ml = (mc0.log() * tail_pos).sum(dim=1)
                can = ((overlap >= self.stitch_min_overlap)
                       & (sl > ml + torch.log1p(torch.tensor(self.mix_margin, device=sl.device))))[:, None]
                use = can & tail_pos
                drafts[:, :outer_k] = torch.where(use, sd[:n, :outer_k], drafts[:, :outer_k])
                cur = self.draft_token_confidence_probs[:n, :outer_k]
                self.draft_token_confidence_probs[:n, :outer_k] = torch.where(use, sc0, cur)
            else:
                if not suffix_tail_fused:
                    drafts[:, dlen:outer_k] = sd[:n, dlen:outer_k]
                    self.draft_token_confidence_probs[:n, dlen:outer_k] = (
                        self.suffix.draft_token_confidence_probs[:n, dlen:outer_k])
        if drafts is None:
            raise RuntimeError("quantumd memory bypass requires adaptive verification confidences")
        field_active = (self.measurement_field is not None and drafts.is_cuda
                        and not is_profile)
        if field_active:
            self.measurement_field.ingest(self.measurements, idx, outer_k, self.measurement_margins)
        fused_memory_applied = False
        if (self.use_jacobi and dlen < outer_k and self.fused_memory
                and TRITON_MEMORY_AVAILABLE and drafts.is_cuda):
            quantum_memory_tail_fused(
                drafts[:, :outer_k], self.draft_token_confidence_probs[:n, :outer_k],
                self.prev_drafts, self.measurements, self.measurement_margins,
                self.req_states.total_len.gpu, self.prev_len, idx,
                self.jacobi_stats, self.jacobi_mask,
                outer_k=outer_k, tail_start=max(dlen, 1),
                jacobi_prior=self.jacobi_prior, prior_alpha=self.jacobi_prior_alpha,
                use_measurements=self.use_measurements, use_amplitude=False,
                use_branch=self.use_branch_memory,
                use_coherence=self.use_memory_coherence, branch_margin=self.branch_margin,
                measurement_alt=self.measurement_alt, horizon=self.memory_horizon,
                            **_measurement_ring_kwargs(self))
            fused_memory_applied = True
        if self.use_jacobi and dlen < outer_k and not fused_memory_applied:
            cur = self.req_states.total_len.gpu[idx].long()
            shift = (cur - self.prev_len[idx]).clamp(0, K - 1)
            src = self.pos_arange[:outer_k].unsqueeze(0) + shift.unsqueeze(1)
            valid_draft = (src < K) & (shift.unsqueeze(1) > 0)
            valid_meas = (src <= K) & (shift.unsqueeze(1) > 0)
            jac = torch.gather(self.prev_drafts[idx], 1, src.clamp(max=K - 1))
            live = valid_draft
            if self.use_measurements:
                jac_meas = torch.gather(self.measurements[idx], 1, src.clamp(max=K))
                use_meas = valid_meas & (jac_meas >= 0)
                jac = torch.where(use_meas, jac_meas, jac)
                live = use_meas | (valid_draft & ~use_meas)
                if self.use_memory_coherence:
                    live = live & _causal_coherence_mask(drafts, self.prev_drafts, idx, src, shift, outer_k, K)
            tail = slice(max(dlen, 1), outer_k)
            jact = jac[:, tail]
            if self.use_branch_memory and self.use_measurements:
                jact = _runnerup_resonance(
                    jact, drafts[:, tail], self.measurement_alt, self.measurement_margins,
                    idx, src, use_meas, tail, self.branch_margin)
            ok = live[:, tail] & (jact >= 0)
            drafts[:, tail] = torch.where(ok, jact, drafts[:, tail])
            if self.use_memory_coherence:
                live = live & _causal_coherence_mask(drafts, self.prev_drafts, idx, src, shift, outer_k, K)
            js = self.jacobi_stats[tail, :]
            jc = ((js[:, 0] + self.jacobi_prior * self.jacobi_prior_alpha)
                  / (js[:, 1] + self.jacobi_prior_alpha))
            jgrid = jc.unsqueeze(0).expand_as(self.draft_token_confidence_probs[:n, tail])
            self.draft_token_confidence_probs[:n, tail] = torch.where(
                ok, jgrid, self.draft_token_confidence_probs[:n, tail])
            self.jacobi_mask[idx, tail] = self.jacobi_mask[idx, tail] | ok
        if field_active:
            self.measurement_field.query(
                self.req_states.all_token_ids.gpu, self.req_states.total_len.gpu,
                drafts[:, :outer_k], self.draft_token_confidence_probs[:n, :outer_k],
                idx, outer_k, rounds=max(1, self.field_rounds))
        if self.probe_period > 0:
            if TRITON_MEMORY_AVAILABLE and self.draft_token_confidence_probs.is_cuda:
                quantum_probe_waveform(
                    self.draft_token_confidence_probs[:n, :outer_k],
                    self.probe_phase, idx, num_sampled, outer_k,
                    self.probe_period, self.probe_width, self.probe_confidence,
                    adaptive=self.probe_adaptive, horizon=self.memory_horizon)
            else:
                next_phase = self.probe_phase[idx] + 1
                period = torch.full_like(next_phase, self.probe_period)
                if self.probe_adaptive:
                    # Long accepted jumps invalidate more retrospective memory, so the
                    # waveform shortens; rejections leave fresh measurements and wait longer.
                    period = (period - num_sampled.to(torch.int32)).clamp_min(1)
                phase = (next_phase % period) == 0
                self.probe_phase[idx] = torch.where(phase, torch.zeros_like(next_phase), next_phase)
                pos = self.pos_arange[:outer_k].unsqueeze(0)
                if self.probe_adaptive:
                    # Rejection-heavy horizons need wider probes; long jumps already
                    # measure many positions and only need a narrow horizon probe.
                    width = torch.full_like(num_sampled.to(torch.int32), self.probe_width)
                    width = width + (num_sampled <= 1).to(torch.int32) - (num_sampled >= 4).to(torch.int32)
                    width = width.clamp(1, self.probe_width + 2)
                else:
                    width = torch.full_like(num_sampled.to(torch.int32), self.probe_width)
                probe_pos = pos >= (outer_k - width).clamp_min(1).unsqueeze(1)
                boost = phase.unsqueeze(1) & probe_pos
                cur_conf = self.draft_token_confidence_probs[:n, :outer_k]
                self.draft_token_confidence_probs[:n, :outer_k] = torch.where(
                    boost, cur_conf.clamp_min(self.probe_confidence), cur_conf)
        if not fused_memory_applied or field_active:
            self.prev_drafts[idx, :outer_k] = drafts[:, :outer_k]
            self.prev_len[idx] = self.req_states.total_len.gpu[idx].long()
        if self.use_measurements and not fused_memory_applied:
            self.measurements.fill_(-1)
            if self.use_branch_memory:
                self.measurement_margins.zero_()
                self.measurement_alt.fill_(-1)
        return drafts


try:
    register_speculative_method("quantumd", QuantumDSparkSpeculatorConfig)
except ValueError as e:
    if "already registered" not in str(e):
        raise
