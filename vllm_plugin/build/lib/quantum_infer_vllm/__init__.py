"""quantumInfer vLLM speculative-decoding plugin."""


def quantum_infer_plugin():
    from .spec import register
    register()
