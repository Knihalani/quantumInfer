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
        self.mix_mode = os.environ.get("QUANTUM_MIX", "tail")
        self.mix_margin = float(os.environ.get("QUANTUM_MIX_MARGIN", "0.10"))
        self.use_jacobi = os.environ.get("QUANTUM_JACOBI", "1") != "0"
        self.suffix = SuffixSpeculator(vllm_config, device, req_states) if self.use_suffix else None
        K = self.num_speculative_steps
        self.prev_drafts = torch.full((self.max_num_reqs, K), -1, dtype=torch.int64, device=device)
        self.prev_len = torch.zeros(self.max_num_reqs, dtype=torch.int64, device=device)
        self.pos_arange = torch.arange(K, device=device)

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
        if self.suffix is not None:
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
            valid = (src < K) & (shift.unsqueeze(1) > 0)
            old = self.prev_drafts[idx]
            jac = torch.gather(old, 1, src.clamp(max=K - 1))
            # Fixed-point history is most useful beyond the learned MTP prefix. It only
            # overwrites suffix slots where it actually has a live retrospective guess.
            tail = slice(max(mtp_k, 1), outer_k)
            ok = valid[:, tail] & (jac[:, tail] >= 0)
            drafts[:, tail] = torch.where(ok, jac[:, tail], drafts[:, tail])
            self.draft_token_confidence_probs[idx, tail] = torch.where(
                ok, torch.full_like(self.draft_token_confidence_probs[idx, tail], 0.35),
                self.draft_token_confidence_probs[idx, tail])
        self.prev_drafts[idx, :outer_k] = drafts[:, :outer_k]
        self.prev_len[idx] = self.req_states.total_len.gpu[idx].long()
        return drafts


def register():
    try:
        register_speculative_method("quantum", QuantumSpeculatorConfig)
    except ValueError as e:
        if "already registered" not in str(e):
            raise
