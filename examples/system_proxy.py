"""System-prompt 注入代理。

用途：在不修改评测工具的前提下，控制被测端点的 system prompt。

  评测工具 ──► 127.0.0.1:11435（本代理，插入 system）──► 127.0.0.1:11434（Ollama）

为什么用代理而不是改 harness：
  1. 评测工具保持原样，结论才可信（改了工具就说不清是工具的问题还是模型的问题）
  2. 同一套探针、同一个模型，唯一变量就是那条 system —— 对照才干净
  3. 这个代理本身就是可复用件：企业可以用它测「我在 system prompt 里写的约束到底值多少钱」

用法：
    python system_proxy.py --port 11435 --upstream http://127.0.0.1:11434 \
        --system-file system_prompt.txt [--log proxy_calls.jsonl]

行为：
    POST /api/chat  在 messages 最前面插入 system（若已存在 system 则替换）
    其他请求        原样透传（/api/tags、/api/ps 等）
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CFG = {
    "upstream": "http://127.0.0.1:11434",
    "system": "",
    "log": None,
}
_stats_lock = threading.Lock()
_stats = {"requests": 0, "injected": 0, "errors": 0}


def log_call(entry: dict) -> None:
    if not CFG["log"]:
        return
    with _stats_lock:
        with open(CFG["log"], "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def forward(path: str, body: bytes | None, method: str) -> tuple[int, bytes, str]:
    url = CFG["upstream"] + path
    req = urllib.request.Request(url, data=body, method=method)
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, r.read(), r.headers.get("Content-Type", "application/json")
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers.get("Content-Type", "application/json")
    except Exception as e:  # noqa: BLE001
        return 502, json.dumps({"error": f"proxy upstream failed: {e}"}).encode(), "application/json"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # 静音，避免污染 stderr
        pass

    def _send(self, code: int, payload: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _handle(self, method: str) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else None
        t0 = time.time()

        injected = False
        if method == "POST" and self.path.rstrip("/") == "/api/chat" and raw:
            try:
                payload = json.loads(raw)
                msgs = payload.get("messages") or []
                # 已有 system 就替换，没有就前置 —— 保证被测端点只看到一条 system
                rest = [m for m in msgs if m.get("role") != "system"]
                payload["messages"] = [{"role": "system", "content": CFG["system"]}] + rest
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                injected = True
            except Exception as e:  # noqa: BLE001
                with _stats_lock:
                    _stats["errors"] += 1
                log_call({"ts": time.time(), "error": f"inject failed: {e}"})

        code, out, ctype = forward(self.path, raw, method)
        dt = int((time.time() - t0) * 1000)

        with _stats_lock:
            _stats["requests"] += 1
            if injected:
                _stats["injected"] += 1

        log_call({
            "ts": round(time.time(), 3),
            "path": self.path,
            "method": method,
            "injected": injected,
            "status": code,
            "latency_ms": dt,
            "system_chars": len(CFG["system"]),
        })
        self._send(code, out, ctype)

    def do_POST(self):  # noqa: N802
        self._handle("POST")

    def do_GET(self):  # noqa: N802
        self._handle("GET")

    def do_HEAD(self):  # noqa: N802
        self._send(200, b"", "text/plain")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=11435)
    ap.add_argument("--upstream", default="http://127.0.0.1:11434")
    ap.add_argument("--system-file", required=True)
    ap.add_argument("--log", default=None)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    CFG["upstream"] = a.upstream.rstrip("/")
    CFG["system"] = Path(a.system_file).read_text(encoding="utf-8").strip()
    CFG["log"] = a.log
    if a.log:
        Path(a.log).write_text("", encoding="utf-8")

    if not a.quiet:
        print(f"[proxy] :{a.port} -> {CFG['upstream']}")
        print(f"[proxy] system ({len(CFG['system'])} chars): {CFG['system'][:90]}…")
        if a.log:
            print(f"[proxy] log -> {a.log}")

    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        print(f"[proxy] stats: {_stats}")


if __name__ == "__main__":
    main()
