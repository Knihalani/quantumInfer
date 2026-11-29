"""Offline batch generation with the production quantumInfer vLLM plugin."""
from vllm import LLM, SamplingParams

llm = LLM(
    model="zai-org/GLM-5.3",
    tokenizer_mode="glm5_next",
    tensor_parallel_size=8,
    kv_cache_dtype="fp8_e4m3",
    load_format="fastsafetensors",
    speculative_config={
        "method": "quantum",
        "num_speculative_tokens": 12,
        "enable_adaptive_verification": True,
        "speculator_options": {"mtp_len": 2, "jacobi": 1, "suffix": 1, "mix": "tail"},
    },
)

prompts = ["def fibonacci(n):", "Explain why the sky is blue in three sentences."]
params = SamplingParams(temperature=0.0, max_tokens=256)
for output in llm.generate(prompts, params):
    print(output.outputs[0].text)
