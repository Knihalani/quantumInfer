"""Lane C27 engine adapters (copied from exp_c1_engines/adapters.py; TRT-LLM dropped; seeds + text-only added)."""


class VLLM:
    def __init__(self, path, mode, spec=None, max_num_seqs=512, max_model_len=40960, extra=None):
        from vllm import LLM
        self.mode, self.spec = mode, spec
        kw = dict(model=path, dtype="bfloat16", max_model_len=max_model_len, max_num_seqs=max_num_seqs,
                  gpu_memory_utilization=0.90, seed=0, disable_log_stats=False, max_num_batched_tokens=16384)
        if spec:
            kw["speculative_config"] = spec
        kw.update(extra or {})
        self.config = {k: v for k, v in kw.items()}
        self.llm = LLM(**kw)
        try:
            cc = self.llm.llm_engine.vllm_config.cache_config
            self.config["_resolved"] = dict(enable_prefix_caching=cc.enable_prefix_caching,
                                            num_gpu_blocks=cc.num_gpu_blocks, block_size=cc.block_size,
                                            mamba_cache_mode=str(getattr(cc, "mamba_cache_mode", None)),
                                            mamba_ssm_cache_dtype=str(getattr(cc, "mamba_ssm_cache_dtype", None)))
        except Exception as e:  # noqa
            self.config["_resolved"] = repr(e)

    def preemptions(self):
        try:
            return sum(m.value for m in self.llm.get_metrics() if m.name == "vllm:num_preemptions" and hasattr(m, "value"))
        except Exception:  # noqa
            return None

    def gen(self, prompts, n, T, seed=None):
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        if seed is None:
            sp = SamplingParams(temperature=T, top_p=1.0, top_k=-1, max_tokens=n, min_tokens=n, ignore_eos=True)
        else:   # one distinct per-request seed (seed + i)
            sp = [SamplingParams(temperature=T, top_p=1.0, top_k=-1, max_tokens=n, min_tokens=n, ignore_eos=True,
                                 seed=seed + i) for i in range(len(prompts))]
        import threading
        import time as _time
        self.max_running, stop = 0, [False]

        def poll():   # max of the vllm:num_requests_running gauge during this call (actual concurrency)
            while not stop[0]:
                try:
                    for m in self.llm.get_metrics():
                        if m.name == "vllm:num_requests_running" and hasattr(m, "value"):
                            self.max_running = max(self.max_running, int(m.value))
                except Exception:  # noqa
                    pass
                _time.sleep(0.25)
        th = None
        if len(prompts) > 1:
            th = threading.Thread(target=poll, daemon=True)
            th.start()
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], sp, use_tqdm=False)
        stop[0] = True
        if th:
            th.join()
        return [list(o.outputs[0].token_ids) for o in outs]

    def reset_cache(self):
        self.llm.reset_prefix_cache()

    def spec_counters(self):
        if not self.spec:
            return None
        try:
            c = {}
            for m in self.llm.get_metrics():
                if m.name.startswith("vllm:spec_decode") and hasattr(m, "value"):
                    c[m.name] = c.get(m.name, 0) + m.value
            return c
        except Exception as e:  # noqa
            return None

    @staticmethod
    def tpp_from(c0, c1, n_new):
        d = {k: c1.get(k, 0) - c0.get(k, 0) for k in c1}
        drafts = d.get("vllm:spec_decode_num_drafts", 0)
        acc = d.get("vllm:spec_decode_num_accepted_tokens", 0)
        return (1 + acc / drafts) if drafts else None


class SGLang:
    def __init__(self, path, mode, spec=None, max_running=512, ctx=40960, extra=None):
        import sglang as sgl
        self.mode, self.spec = mode, spec
        kw = dict(model_path=path, dtype="bfloat16", context_length=ctx, max_running_requests=max_running,
                  mem_fraction_static=0.85, random_seed=0, log_level="error", cuda_graph_max_bs=max_running,
                  enable_metrics=False)
        if spec:
            kw.update(spec)
        kw.update(extra or {})
        if "cuda_graph_max_bs" in kw:
            kw["cuda_graph_max_bs_decode"] = kw.pop("cuda_graph_max_bs")
        import re as _re
        dropped = []
        for _ in range(10):
            try:
                self.eng = sgl.Engine(**kw)
                break
            except TypeError as e:
                m = _re.search(r"unexpected keyword argument '([^']+)'", str(e))
                if not m or m.group(1) not in kw:
                    raise
                dropped.append(m.group(1))
                kw.pop(m.group(1))
        self.config = dict(kw, _dropped_unknown_args=dropped)
        try:
            info = self.eng.get_server_info()
            keep = ("max_total_num_tokens", "max_running_requests", "max_mamba_cache_size", "mamba_full_memory_ratio",
                    "mamba_radix_cache_strategy", "mamba_ssm_dtype", "chunked_prefill_size", "max_prefill_tokens",
                    "attention_backend", "linear_attn_backend", "disable_radix_cache", "cuda_graph_max_bs_decode",
                    "page_size", "speculative_algorithm", "speculative_num_steps", "speculative_num_draft_tokens",
                    "mem_fraction_static", "language_model_only", "enable_multimodal")
            res = {k: info.get(k) for k in keep if k in info}
            for k, v in info.items():
                if isinstance(v, (int, float, str, bool)) and "mamba" in k:
                    res.setdefault(k, v)
            ii = info.get("internal_states") or [{}]
            for k in ("effective_max_running_requests_per_dp", "decode_cuda_graph_memory_gb", "disable_overlap_schedule",
                      "uses_mamba_radix_cache"):
                if k in ii[0]:
                    res[k] = ii[0][k]
            self.config["_resolved"] = res
        except Exception as e:  # noqa
            self.config["_resolved"] = repr(e)
        self._ct = {"verify": 0, "tokens": 0}
        # SGLang's NGRAM drafter keeps a corpus of all earlier requests/outputs (cleared by flush_cache)
        self.cross_request_memory = bool(spec) and spec.get("speculative_algorithm") == "NGRAM"

    max_running = None

    def preemptions(self):
        return None

    def gen(self, prompts, n, T, seed=None):
        sp = {"temperature": T, "top_p": 1.0, "top_k": -1, "max_new_tokens": n, "min_new_tokens": n,
              "ignore_eos": True}
        # per-request seeds are not passed to SGLang (engine random_seed=0 only); T=1 rows are still exact sampling
        outs = self.eng.generate(input_ids=prompts, sampling_params=sp)
        if isinstance(outs, dict):
            outs = [outs]
        for o in outs:
            mi = o.get("meta_info", {})
            self._ct["verify"] += mi.get("spec_verify_ct", 0) or 0
            self._ct["tokens"] += mi.get("completion_tokens", 0) or 0
        return [o.get("output_ids") or [0] * o["meta_info"]["completion_tokens"] for o in outs]

    def reset_cache(self):
        self.eng.flush_cache()

    def spec_counters(self):
        return dict(self._ct) if self.spec else None

    @staticmethod
    def tpp_from(c0, c1, n_new):
        v = c1["verify"] - c0["verify"]
        return (c1["tokens"] - c0["tokens"]) / v if v else None


