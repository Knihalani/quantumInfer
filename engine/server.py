"""OpenAI-compatible HTTP server on the one engine (stdlib only).

  python server.py --model <hf snapshot dir> [--port 8000] [--spec '{"D":3,"C":8}'] [--smax 40960]
Routes: GET /v1/models, POST /v1/completions, POST /v1/chat/completions (stream true/false, SSE "data:" chunks,
"[DONE]").  Sampling: temperature (0 = greedy, else exact T sampling through the 23-bit measurement record; seed ->
record sequence id), max_tokens, stop (strings), ignore_eos.  top_p/top_k other than 1/0 are refused (400): the
engine only samples exactly from softmax(z/T).  Requests are served one at a time (single-user engine); batched
serving plugs in as a feature (API.txt section 5) that sets .serve_batch.
"""
import argparse
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Server:
    def __init__(self, model_path, smax=40960, spec=None, name=None, precision="bf16"):
        from __init__ import Engine
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.eng = Engine(model_path, B=1, smax=smax, spec=spec, precision=precision)
        self.name = name or model_path.rstrip("/").split("/")[-1]
        self.lock = threading.Lock()
        self.eos = [t for t in [self.tok.eos_token_id] + list(getattr(self.tok, "additional_special_tokens_ids", []) or [])
                    if t is not None]
        gc = None
        try:
            import os
            gc = json.load(open(os.path.join(model_path, "generation_config.json")))
        except Exception:  # noqa
            pass
        if gc and gc.get("eos_token_id") is not None:
            e = gc["eos_token_id"]
            self.eos = list(e) if isinstance(e, list) else [e]

    def prompt_ids(self, body, chat):
        if chat:
            kw = {}
            ctk = body.get("chat_template_kwargs") or {}
            kw.update(ctk)
            text = self.tok.apply_chat_template(body["messages"], tokenize=False, add_generation_prompt=True, **kw)
            return self.tok(text, add_special_tokens=False).input_ids
        p = body["prompt"]
        if isinstance(p, list) and p and isinstance(p[0], int):
            return p
        return self.tok(p if isinstance(p, str) else p[0], add_special_tokens=False).input_ids

    def run_n(self, body, chat, emit):
        """n > 1 choices: choice i uses record seq id (seed + i), i.e. independent exact samples."""
        n = int(body.get("n", 1) or 1)
        seed = int(body.get("seed", 0) or 0)
        outs = []
        for i in range(n):
            b = dict(body, seed=seed + i)
            outs.append(self.run(b, chat, lambda d, i=i: emit(d, i)))
        return outs

    def run(self, body, chat, emit):
        if body.get("top_p", 1.0) != 1.0 or body.get("top_k", 0) not in (0, -1, None):
            raise ValueError("only exact softmax(z/T) sampling is served: top_p must be 1 and top_k 0/-1")
        ids = self.prompt_ids(body, chat)
        T = float(body.get("temperature", 1.0))
        n = int(body.get("max_tokens", body.get("max_completion_tokens", 256)))
        stops = body.get("stop") or []
        stops = [stops] if isinstance(stops, str) else stops
        stop_ids = () if body.get("ignore_eos") else tuple(self.eos)
        with self.lock:
            E = self.eng.decoder(T)
            E.uid = int(body.get("seed", 0) or 0) & 2047  # record seq id (record.rid_of: (seq mod 2^11) * 2^21 + pos)
            E.prepare(ids)
            state = {"ids": [], "text": "", "done": False}

            def on_tok(new):
                if state["done"]:
                    return
                for t in new:
                    if len(state["ids"]) >= n:
                        state["done"] = True
                        break
                    if t in stop_ids:
                        state["done"] = True
                        state["finish"] = "stop"
                        break
                    state["ids"].append(t)
                txt = self.tok.decode(state["ids"], skip_special_tokens=True)
                for s in stops:
                    k = txt.find(s)
                    if k >= 0:
                        txt = txt[:k]
                        state["done"] = True
                        state["finish"] = "stop"
                delta = txt[len(state["text"]):]
                state["text"] = txt
                if delta:
                    emit(delta)

            r = E.generate(ids, n, on_tokens=on_tok, stop_ids=stop_ids)
        return {"text": state["text"], "n_prompt": len(ids), "n_out": len(state["ids"]),
                "finish": state.get("finish", "length"), "stats": {k: r[k] for k in ("decode_tok_s", "tok_per_pass")}}


def make_handler(S):
    class H(BaseHTTPRequestHandler):
        def _json(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path.rstrip("/") == "/v1/models":
                return self._json(200, {"object": "list", "data": [{"id": S.name, "object": "model"}]})
            if self.path.rstrip("/") == "/health":
                return self._json(200, {"ok": True})
            self._json(404, {"error": "not found"})

        def do_POST(self):
            chat = self.path.rstrip("/") == "/v1/chat/completions"
            if not chat and self.path.rstrip("/") != "/v1/completions":
                return self._json(404, {"error": "not found"})
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
            created = int(time.time())
            obj = "chat.completion" if chat else "text_completion"
            try:
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()

                    def emit(delta, i=0):
                        ch = ({"index": i, "delta": {"content": delta}, "finish_reason": None} if chat else
                              {"index": i, "text": delta, "finish_reason": None})
                        c = {"id": rid, "object": obj + ".chunk" if chat else obj, "created": created,
                             "model": S.name, "choices": [ch]}
                        self.wfile.write(b"data: " + json.dumps(c).encode() + b"\n\n")
                        self.wfile.flush()
                    ress = S.run_n(body, chat, emit)
                    chs = [({"index": i, "delta": {}, "finish_reason": res["finish"]} if chat else
                            {"index": i, "text": "", "finish_reason": res["finish"]}) for i, res in enumerate(ress)]
                    c = {"id": rid, "object": obj + ".chunk" if chat else obj, "created": created, "model": S.name,
                         "choices": chs}
                    self.wfile.write(b"data: " + json.dumps(c).encode() + b"\n\ndata: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    ress = S.run_n(body, chat, lambda d, i=0: None)
                    chs = [({"index": i, "message": {"role": "assistant", "content": res["text"]},
                             "finish_reason": res["finish"]} if chat else
                            {"index": i, "text": res["text"], "finish_reason": res["finish"]})
                           for i, res in enumerate(ress)]
                    npr, nout = ress[0]["n_prompt"], sum(r["n_out"] for r in ress)
                    self._json(200, {"id": rid, "object": obj, "created": created, "model": S.name,
                                     "choices": chs, "usage": {"prompt_tokens": npr, "completion_tokens": nout,
                                                               "total_tokens": npr + nout},
                                     "engine_stats": [r["stats"] for r in ress]})
            except ValueError as e:
                self._json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})

        def log_message(self, *a):
            pass
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--smax", type=int, default=40960)
    ap.add_argument("--spec", default='{"online": true, "C": 8, "dvocab": 65536}')
    ap.add_argument("--precision", default="bf16", choices=["bf16", "f32a"])
    a = ap.parse_args()
    S = Server(a.model, smax=a.smax, spec=json.loads(a.spec), precision=a.precision)
    ThreadingHTTPServer((a.host, a.port), make_handler(S)).serve_forever()


if __name__ == "__main__":
    main()
