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
