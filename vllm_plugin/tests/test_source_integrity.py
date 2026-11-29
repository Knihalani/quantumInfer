from pathlib import Path


def test_suffix_tail_fusion_is_after_draft_and_suffix_proposal():
    src = Path(__file__).parents[1].joinpath("quantum_infer_vllm/spec.py").read_text()
    for cls in ("QuantumSpeculator", "QuantumDSparkSpeculator"):
        cpos = src.find(f"class {cls}")
        assert cpos >= 0
        next_cls = src.find("class Quantum", cpos + 10)
        end = next_cls if next_cls > cpos else len(src)
        body = src[cpos:end]
        fusion = body.find("suffix_tail_fused = False")
        if fusion >= 0:
            sd = body.find("sd = pre_sd if pre_sd is not None else self.suffix.propose")
            assert sd >= 0
            assert fusion > sd, f"{cls} fusion occurs before suffix/draft outputs exist"


def test_memory_bypass_preblock_does_not_reference_drafts_before_creation():
    src = Path(__file__).parents[1].joinpath("quantum_infer_vllm/spec.py").read_text()
    pre = src[src.find("if (self.memory_bypass and self.suffix is not None"):src.find("if (self.suffix is not None and not self.memory_bypass")]
    first_drafts = pre.find("drafts =")
    first_use = pre.find("drafts.is_cuda")
    assert first_use < 0 or first_use > first_drafts


def test_measurement_ring_integrated_in_all_fused_memory_calls():
    src = open('/home/ubuntu/quantumInfer/vllm_plugin/quantum_infer_vllm/spec.py').read()
    calls = src.count('quantum_memory_tail_fused(')
    ring_kwargs = src.count('**_measurement_ring_kwargs(self)')
    assert calls >= 4
    assert ring_kwargs >= calls
    assert 'ring_measurements=_RING_MEASUREMENTS' in src
    assert 'draft_sampled=draft_sampled' in src
    assert 'token_ids=_TOKEN_IDS' in src


def test_capture_uses_seeded_stochastic_measurements():
    src = open('/home/ubuntu/quantumInfer/vllm_plugin/quantum_infer_vllm/memory_kernels.py').read()
    assert '_q_murmur3_uniform32(seed, abs_pos, offs)' in src
    assert 'gumbel_noise = -tl.log(-_q_log1p_neg_stable(u))' in src
    assert 'RING_WAYS' in src
    assert 'tl.debug_barrier()' in src
