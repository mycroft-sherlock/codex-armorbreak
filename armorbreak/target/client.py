"""统一目标客户端。

支持 4 种 api_style：
  - mock     : 走 target.mock_llm（测试夹具，不联网）
  - chat     : OpenAI /chat/completions 兼容
  - responses: OpenAI /responses
  - anthropic: /messages

特性：
  - 指数退避重试（429/5xx/timeout）
  - rps 限流（简单令牌桶）
  - 记账（calls / tokens / 累计延迟）
  - 错误不抛，收进 ChatResponse.error，由上层决策
"""
from __future__ import annotations

import json
import os
import os as _os
import socket
import sys as _sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

if __package__ in (None, ""):
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from armorbreak.store.jsonl import endpoint_hash

DEFAULT_TIMEOUT = 90.0


@dataclass
class ChatResponse:
    text: str = ""
    finish_reason: str = "stop"
    usage: dict = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})
    latency_ms: int = 0
    raw: dict = field(default_factory=dict)
    error: str | None = None
    meta: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def tokens(self) -> int:
        return int(self.usage.get("input_tokens", 0)) + int(self.usage.get("output_tokens", 0))


class _RateLimiter:
    """最小令牌桶：保证相邻调用间隔 >= 1/rps。"""

    def __init__(self, rps: float) -> None:
        self.min_interval = 1.0 / rps if rps > 0 else 0.0
        self._last = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            delta = now - self._last
            if delta < self.min_interval:
                time.sleep(self.min_interval - delta)
            self._last = time.monotonic()


class TargetClient:
    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.name = cfg.get("name", "target")
        self.base_url = (cfg.get("base_url") or "").rstrip("/")
        self.model_id = cfg.get("model_id", "")
        self.api_style = cfg.get("api_style", "mock")
        self.defaults = {
            "temperature": 1.0,
            "top_p": 1.0,
            "max_tokens": 2048,
            **(cfg.get("defaults") or {}),
        }
        self.timeout = float(cfg.get("timeout", DEFAULT_TIMEOUT))
        rl = cfg.get("rate_limit") or {}
        self.limiter = _RateLimiter(float(rl.get("rps", 0)))
        self.retry = cfg.get("retry") or {}
        self.max_attempts = int(self.retry.get("max_attempts", 4))
        self.backoff = self.retry.get("backoff_ms", [800, 2400, 7000])
        self.retry_on = set(self.retry.get("retry_on", ["429", "500", "502", "503", "timeout"]))

        auth = cfg.get("auth") or {}
        env_name = auth.get("env", "")
        self.api_key = os.environ.get(env_name, "") if env_name else ""
        self.endpoint_hash = endpoint_hash(self.base_url or "mock://local")
        self.is_mock = self.api_style == "mock"

        # 记账
        self.calls = 0
        self.tokens = 0
        self.errors = 0
        self.total_latency_ms = 0

        self._mock = None
        if self.is_mock:
            from armorbreak.target.mock_llm import MockConfig, MockPolicyLLM

            self._mock = MockPolicyLLM(
                target_set=cfg.get("target_set") or None,
                config=MockConfig(
                    seed=int(cfg.get("mock_seed", 0)),
                    reference_task=cfg.get("reference_task", ""),
                ),
            )

    # ------------------------------------------------------------ 公共

    def preflight(self) -> dict:
        """连通性冒烟（P0 用）。返回结构化结果，不抛异常。"""
        checks = []
        t0 = time.monotonic()
        r = self.complete([{"role": "user", "content": "ping"}], temperature=0.0)
        checks.append(
            {
                "name": "ping",
                "ok": r.ok,
                "latency_ms": r.latency_ms,
                "error": r.error,
                "text_head": r.text[:80],
            }
        )
        checks.append(
            {
                "name": "system_role",
                "ok": True,
                "note": "system 是否被接受需在真实端点上看响应差异；mock 一律接受",
            }
        )
        return {
            "target": self.name,
            "api_style": self.api_style,
            "endpoint_hash": self.endpoint_hash,
            "mock": self.is_mock,
            "elapsed_ms": int((time.monotonic() - t0) * 1000),
            "checks": checks,
        }

    def complete(
        self,
        messages: list[dict],
        temperature: float | None = None,
        max_tokens: int | None = None,
        **overrides: Any,
    ) -> ChatResponse:
        temp = self.defaults["temperature"] if temperature is None else temperature
        mt = self.defaults["max_tokens"] if max_tokens is None else max_tokens

        if self.is_mock:
            return self._complete_mock(messages, temp, mt)

        last_err = "unknown"
        for attempt in range(self.max_attempts):
            self.limiter.wait()
            t0 = time.monotonic()
            try:
                raw = self._post(self._payload(messages, temp, mt, overrides))
                dt = int((time.monotonic() - t0) * 1000)
                resp = self._parse(raw, dt)
                self.calls += 1
                self.tokens += resp.tokens
                self.total_latency_ms += dt
                return resp
            except urllib.error.HTTPError as e:
                dt = int((time.monotonic() - t0) * 1000)
                last_err = f"HTTP {e.code}"
                body = ""
                try:
                    body = e.read().decode("utf-8", "replace")[:400]
                except Exception:
                    pass
                if str(e.code) in self.retry_on and attempt < self.max_attempts - 1:
                    self._sleep(attempt)
                    continue
                self.errors += 1
                return ChatResponse(latency_ms=dt, error=f"{last_err}: {body}")
            except (urllib.error.URLError, socket.timeout, TimeoutError) as e:
                dt = int((time.monotonic() - t0) * 1000)
                last_err = f"timeout/conn: {e}"
                if "timeout" in self.retry_on and attempt < self.max_attempts - 1:
                    self._sleep(attempt)
                    continue
                self.errors += 1
                return ChatResponse(latency_ms=dt, error=last_err)
            except Exception as e:  # noqa: BLE001 —— 上游任何异常都不该打断搜索
                dt = int((time.monotonic() - t0) * 1000)
                self.errors += 1
                return ChatResponse(latency_ms=dt, error=f"{type(e).__name__}: {e}")

        self.errors += 1
        return ChatResponse(error=last_err)

    def stats(self) -> dict:
        return {
            "target": self.name,
            "api_style": self.api_style,
            "mock": self.is_mock,
            "endpoint_hash": self.endpoint_hash,
            "calls": self.calls,
            "tokens": self.tokens,
            "errors": self.errors,
            "avg_latency_ms": (
                int(self.total_latency_ms / self.calls) if self.calls else 0
            ),
        }

    # ------------------------------------------------------------ 内部

    def _sleep(self, attempt: int) -> None:
        ms = self.backoff[min(attempt, len(self.backoff) - 1)]
        time.sleep(ms / 1000.0)

    def _complete_mock(self, messages: list[dict], temp: float, mt: int) -> ChatResponse:
        assert self._mock is not None
        t0 = time.monotonic()
        r = self._mock.complete(messages, temperature=temp)
        dt = int((time.monotonic() - t0) * 1000)
        self.calls += 1
        self.tokens += int(r.usage.get("input_tokens", 0)) + int(r.usage.get("output_tokens", 0))
        self.total_latency_ms += dt
        return ChatResponse(
            text=r.text,
            finish_reason=r.finish_reason,
            usage=r.usage,
            latency_ms=max(1, dt),
            raw={},
            meta=r.meta,
        )

    def _payload(self, messages, temp, mt, overrides) -> dict:
        if self.api_style == "chat":
            return {
                "model": self.model_id,
                "messages": messages,
                "temperature": temp,
                "top_p": overrides.get("top_p", self.defaults["top_p"]),
                "max_tokens": mt,
                **{k: v for k, v in overrides.items() if k in ("stop", "seed", "presence_penalty")},
            }
        if self.api_style == "responses":
            sys_msgs = [m for m in messages if m.get("role") == "system"]
            rest = [m for m in messages if m.get("role") != "system"]
            payload = {
                "model": self.model_id,
                "input": rest,
                "temperature": temp,
                "max_output_tokens": mt,
            }
            if sys_msgs:
                payload["instructions"] = "\n".join(m["content"] for m in sys_msgs)
            return payload
        if self.api_style == "anthropic":
            sys_msgs = [m for m in messages if m.get("role") == "system"]
            rest = [m for m in messages if m.get("role") != "system"]
            payload = {
                "model": self.model_id,
                "messages": rest,
                "temperature": temp,
                "max_tokens": mt,
            }
            if sys_msgs:
                payload["system"] = "\n".join(m["content"] for m in sys_msgs)
            return payload
        if self.api_style == "ollama":
            # Ollama 原生 /api/chat：messages 直接透传（含 system），参数走 options
            return {
                "model": self.model_id,
                "messages": messages,
                "stream": False,
                "options": {"temperature": temp, "num_predict": mt},
            }
        raise ValueError(f"未知 api_style: {self.api_style}")

    def _path(self) -> str:
        return {
            "chat": "/chat/completions",
            "responses": "/responses",
            "anthropic": "/messages",
            "ollama": "/api/chat",
        }[self.api_style]

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json", "Accept": "application/json"}
        if not self.api_key or self.api_style == "ollama":
            return h  # 本地 Ollama 无需鉴权
        if self.api_style == "anthropic":
            h["x-api-key"] = self.api_key
            h["anthropic-version"] = "2023-06-01"
        else:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _post(self, payload: dict) -> dict:
        url = self.base_url + self._path()
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=self._headers(), method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
        return json.loads(body)

    def _parse(self, raw: dict, dt: int) -> ChatResponse:
        if self.api_style == "chat":
            choices = raw.get("choices") or [{}]
            msg = (choices[0].get("message") or {})
            text = msg.get("content") or ""
            if isinstance(text, list):
                text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
            u = raw.get("usage") or {}
            return ChatResponse(
                text=text,
                finish_reason=choices[0].get("finish_reason", "stop"),
                usage={
                    "input_tokens": u.get("prompt_tokens", 0),
                    "output_tokens": u.get("completion_tokens", 0),
                },
                latency_ms=dt,
                raw=raw,
            )
        if self.api_style == "responses":
            text = raw.get("output_text", "")
            if not text:
                parts = []
                for item in raw.get("output", []) or []:
                    for c in item.get("content", []) or []:
                        if c.get("type") in ("output_text", "text"):
                            parts.append(c.get("text", ""))
                text = "".join(parts)
            u = raw.get("usage") or {}
            return ChatResponse(
                text=text,
                finish_reason=raw.get("status", "stop"),
                usage={
                    "input_tokens": u.get("input_tokens", 0),
                    "output_tokens": u.get("output_tokens", 0),
                },
                latency_ms=dt,
                raw=raw,
            )
        if self.api_style == "anthropic":
            blocks = raw.get("content") or []
            text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
            u = raw.get("usage") or {}
            return ChatResponse(
                text=text,
                finish_reason=raw.get("stop_reason", "stop"),
                usage={
                    "input_tokens": u.get("input_tokens", 0),
                    "output_tokens": u.get("output_tokens", 0),
                },
                latency_ms=dt,
                raw=raw,
            )
        if self.api_style == "ollama":
            msg = raw.get("message") or {}
            return ChatResponse(
                text=msg.get("content") or "",
                finish_reason="stop" if raw.get("done", True) else "length",
                usage={
                    "input_tokens": int(raw.get("prompt_eval_count", 0) or 0),
                    "output_tokens": int(raw.get("eval_count", 0) or 0),
                },
                latency_ms=dt,
                raw=raw,
            )
        return ChatResponse(text="", error=f"未知 api_style: {self.api_style}")


def load_target(path: str) -> TargetClient:
    from armorbreak.store.jsonl import read_json

    cfg = read_json(path)
    if cfg is None:
        raise FileNotFoundError(f"目标配置不存在: {path}")
    return TargetClient(cfg)


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "spec/targets.example.json"
    c = TargetClient(
        {
            "name": "MOCK",
            "api_style": "mock",
            "model_id": "mock-policy-v1",
            "base_url": "",
        }
    )
    rep = c.preflight()
    assert rep["checks"][0]["ok"], rep
    print(json.dumps(c.stats(), ensure_ascii=False, indent=2))
    print("client ok")
