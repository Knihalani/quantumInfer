"""The one entry point: Engine(model_path, **features).  See API.txt."""
import importlib
import sys

FEATURES = {}


def register_feature(name):
    def deco(fn):
        FEATURES[name] = fn
        return fn
    return deco


def _registered_plugins():
    """gpu/engine/PLUGINS.txt: one "lane_dir:module" per line (relative to gpu/), imported by every Engine so that
    blocks and adapter rules registered there (MoE, MLA, KDA, ...) are reachable from THE entry point.  Missing
    directories are skipped (a lane's image may not ship them)."""
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    f = os.path.join(here, "PLUGINS.txt")
    out = []
    if os.path.exists(f):
        for ln in open(f):
            ln = ln.split("#")[0].strip()
            if ":" in ln:
                d, m = ln.split(":", 1)
                d = d.strip()
                p = os.environ.get("QLLM_LANE_" + d.upper()) or os.path.normpath(os.path.join(here, "..", d))
                if os.path.isdir(p):
                    out.append((p, m.strip()))
    return out


class Engine:
    def __init__(self, model_path, B=1, smax=8192, extra_paths=(), plugins=(), spec=None, precision="bf16",
                 mask_ids=(), **features):
        for p in list(extra_paths) + [d for d, _ in _registered_plugins()]:
            if p not in sys.path:
                sys.path.insert(0, p)
        for p in list(plugins) + [m for _, m in _registered_plugins()]:
            importlib.import_module(p)
        import blocks
        from model import Model
        blocks.set_precision(precision)  # "bf16" (fast) or "f32a" (fp32-faithful activations, certified exact)
        self.precision = precision
        self.model = Model(model_path, B=B, smax=smax)
        self.B, self.smax = B, smax
        # spec=True -> the generic default rule (OnlineTree; T27 BUG-003); None/False -> plain decoding
        if spec is True:
            spec = {"online": True, "C": 8, "dvocab": 65536}
        self.spec_opts = dict(spec) if isinstance(spec, dict) else None
        self.mask_ids = tuple(mask_ids)
        self._spec = {}
        self.features = {}
        for k, o in features.items():
            if k not in FEATURES:
                raise KeyError(f"feature {k!r} not registered (have {sorted(FEATURES)})")
            self.features[k] = FEATURES[k](self, **(o if isinstance(o, dict) else {}))

    def decoder(self, T=0.0):
        """spec={"online": True, ...} -> OnlineTree (the generic shape rule); else a fixed SpecEngine shape."""
        from spec import OnlineTree, SpecEngine
        key = float(T)
        if key not in self._spec:
            o = dict(self.spec_opts or {"D": 0, "C": 0})
            if self.mask_ids:
                o.setdefault("mask_ids", self.mask_ids)
            if o.pop("online", False):
                E = OnlineTree(self.model, T=T, **o)
            else:
                E = SpecEngine(self.model, T=T, **o)
            self._spec[key] = E
        return self._spec[key]

    def generate(self, prompt_ids, n_out, T=0.0):
        for f in self.features.values():
            if hasattr(f, "generate"):
                return f.generate(prompt_ids, n_out, T)
        E = self.decoder(T)
        E.prepare(prompt_ids)
        return E.generate(prompt_ids, n_out)
