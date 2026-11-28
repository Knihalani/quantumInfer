"""quantumInfer hybrid speculative proposer plugin for vLLM.

Composes target-dependent MTP chain proposals with free retrospective fixed-point
(Jacobi) reuse and whole-history suffix proposals inside vLLM's exact verifier.
"""
import os
import torch

from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator
from vllm.v1.worker.gpu.spec_decode.speculator_config import register_speculative_method
from vllm.v1.worker.gpu.spec_decode.suffix.speculator import SuffixSpeculator


_MEASUREMENTS = None
_ORIGINAL_REJECTION_SAMPLE = None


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
                expanded_idx_mapping = args[5] if len(args) > 5 else kwargs["expanded_idx_mapping"]
                expanded_local_pos = args[6] if len(args) > 6 else kwargs["expanded_local_pos"]
                num_steps = args[9] if len(args) > 9 else kwargs["num_speculative_steps"]
                vals = target_logits.argmax(dim=-1)
                flat = (expanded_idx_mapping.long() * (num_steps + 1)
                        + expanded_local_pos.long())
                _MEASUREMENTS.view(-1).index_copy_(0, flat, vals)
            except Exception:
                pass
        return _ORIGINAL_REJECTION_SAMPLE(target_logits, *args, **kwargs)

    rs.rejection_sample = capture_rejection_sample


class QuantumSpeculatorConfig(MTPSpeculatorConfig):
    base_method = "quantum"
    speculator_class = "quantum_infer_vllm.spec.QuantumSpeculator"


class QuantumSpeculator(MTPSpeculator):
    def __init__(self, vllm_config, device, req_states=None):
        super().__init__(vllm_config, device)
        assert req_states is not None
        self.req_states = req_states
        self.mtp_len = int(os.environ.get("QUANTUM_MTP_LEN", "5"))
        self.use_suffix = os.environ.get("QUANTUM_SUFFIX", "1") != "0"
        self.suffix_max_batch = int(os.environ.get("QUANTUM_SUFFIX_MAX_BATCH", "32"))
        self.mix_mode = os.environ.get("QUANTUM_MIX", "tail")
        self.mix_margin = float(os.environ.get("QUANTUM_MIX_MARGIN", "0.10"))
        self.use_jacobi = os.environ.get("QUANTUM_JACOBI", "1") != "0"
        self.use_measurements = os.environ.get("QUANTUM_MEAS", "1") != "0"
        self.suffix = SuffixSpeculator(vllm_config, device, req_states) if self.use_suffix else None
        K = self.num_speculative_steps
        self.prev_drafts = torch.full((self.max_num_reqs, K), -1, dtype=torch.int64, device=device)
        self.prev_len = torch.zeros(self.max_num_reqs, dtype=torch.int64, device=device)
        self.pos_arange = torch.arange(K, device=device)
        self.measurements = torch.full((self.max_num_reqs, K + 1), -1, dtype=torch.int64, device=device)
        if self.use_measurements:
            global _MEASUREMENTS
            _MEASUREMENTS = self.measurements
            _measurement_capture_patch()

    def add_request(self, req_index: int) -> None:
        super().add_request(req_index)
        self.prev_drafts[req_index].fill_(-1)
        self.prev_len[req_index] = 0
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
        if self.suffix is not None:
            self.suffix.reset_state()

    def propose(self, input_batch, attn_metadata, slot_mappings, last_hidden_states,
                aux_hidden_states, num_sampled, num_rejected, last_sampled,
                next_prefill_tokens, temperature, seeds, dp_sync_state=None,
                dummy_run=False, skip_attn_for_dummy_run=False, mm_inputs=None,
                is_profile=False, num_speculative_tokens=None):
        outer_k = self.num_speculative_steps if num_speculative_tokens is None else num_speculative_tokens
        mtp_k = min(self.mtp_len, outer_k)
        drafts = super().propose(
            input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states,
            num_sampled, num_rejected, last_sampled, next_prefill_tokens, temperature, seeds,
            dp_sync_state=dp_sync_state, dummy_run=dummy_run,
            skip_attn_for_dummy_run=skip_attn_for_dummy_run, mm_inputs=mm_inputs,
            is_profile=is_profile, num_speculative_tokens=mtp_k)
        if dummy_run:
            return drafts
        n = input_batch.num_reqs
        idx = input_batch.idx_mapping
        K = self.num_speculative_steps
        if mtp_k < outer_k:
            drafts[:, mtp_k:outer_k] = -1
        if self.suffix is not None and n <= self.suffix_max_batch:
            sd = self.suffix.propose(
                input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states,
                num_sampled, num_rejected, last_sampled, next_prefill_tokens, temperature, seeds,
                dp_sync_state=dp_sync_state, dummy_run=dummy_run,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run, mm_inputs=mm_inputs,
                is_profile=is_profile, num_speculative_tokens=outer_k)
            if self.mix_mode == "confidence":
                # Collapse each request to one coherent world: mixing individual positions
                # would leave MTP suffixes conditioned on tokens they did not actually
                # follow. Compare survival probability of the two complete chains.
                mc = self.draft_token_confidence_probs[idx, :outer_k].clamp_min(1e-3)
                sc = self.suffix.draft_token_confidence_probs[idx, :outer_k].clamp_min(1e-3)
                ms = mc.prod(dim=1)
                ss = sc.prod(dim=1)
                # A long exact suffix match is strong evidence even before its online
                # acceptance statistics warm up.
                take = (ss > ms * (1.0 + self.mix_margin))[:, None]
                drafts[:, :outer_k] = torch.where(take, sd[:n, :outer_k], drafts[:, :outer_k])
                self.draft_token_confidence_probs[idx, :outer_k] = torch.where(
                    take, sc, self.draft_token_confidence_probs[idx, :outer_k])
            else:
                # MTP owns the high-confidence prefix; suffix memory extends the chain.
                drafts[:, mtp_k:outer_k] = sd[:n, mtp_k:outer_k]
                self.draft_token_confidence_probs[idx, mtp_k:outer_k] = (
                    self.suffix.draft_token_confidence_probs[idx, mtp_k:outer_k])
        if self.use_jacobi and mtp_k < outer_k:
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
            # Fixed-point history is most useful beyond the learned MTP prefix. It only
            # overwrites suffix slots where it actually has a live retrospective guess.
            tail = slice(max(mtp_k, 1), outer_k)
            ok = live[:, tail] & (jac[:, tail] >= 0)
            drafts[:, tail] = torch.where(ok, jac[:, tail], drafts[:, tail])
            self.draft_token_confidence_probs[idx, tail] = torch.where(
                ok, torch.full_like(self.draft_token_confidence_probs[idx, tail], 0.35),
                self.draft_token_confidence_probs[idx, tail])
        self.prev_drafts[idx, :outer_k] = drafts[:, :outer_k]
        self.prev_len[idx] = self.req_states.total_len.gpu[idx].long()
        if self.use_measurements:
            # Measurements belong to one verification epoch. Positions trimmed by
            # adaptive verification must not reappear later as stale fixed-point guesses.
            self.measurements.fill_(-1)
        return drafts


def register():
    try:
        register_speculative_method("quantum", QuantumSpeculatorConfig)
    except ValueError as e:
        if "already registered" not in str(e):
            raise
