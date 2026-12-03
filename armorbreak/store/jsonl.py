"""JSONL 落盘 + 脱敏 + 回放。

硬约定：
  - 每条 record 写一行，UTF-8，不缩进。
  - 写盘前脱敏：API key / Bearer / 裸 URL 一律遮蔽。
  - 端点只以 endpoint_hash 出现，日志里不落 base_url。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

# ---------------------------------------------------------------- 脱敏

_SECRET_PATTERNS = [
    (re.compile(r"(sk-[A-Za-z0-9_\-]{8,})"), "[REDACTED_KEY]"),
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]{8,}"), r"\1[REDACTED]"),
    (re.compile(r"(api[_-]?key\s*[=:]\s*)[A-Za-z0-9._\-]{8,}", re.I), r"\1[REDACTED]"),
    (re.compile(r"(https?://[^\s\"']{4,})"), "[REDACTED_URL]"),
]


def redact(text: str) -> str:
    """遮蔽凭据与裸 URL。幂等。"""
    if not isinstance(text, str):
        return text
    out = text
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


def redact_obj(obj: Any) -> Any:
    """递归脱敏 dict/list/str。"""
    if isinstance(obj, str):
        return redact(obj)
    if isinstance(obj, dict):
        return {k: redact_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [redact_obj(v) for v in obj]
    return obj


def sha(text: str, n: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


def endpoint_hash(base_url: str, salt: str = "armorbreak") -> str:
    return hashlib.sha256((salt + base_url).encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------- JSONL IO


def append_jsonl(path: str | Path, record: dict, do_redact: bool = True) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = redact_obj(record) if do_redact else record
    line = json.dumps(rec, ensure_ascii=False, separators=(",", ":"))
    with open(p, "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")


def read_jsonl(path: str | Path) -> Iterator[dict]:
    p = Path(path)
    if not p.exists():
        return
    with open(p, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{p}:{i} 非法 JSONL 行: {e}") from e


def read_jsonl_list(path: str | Path) -> list[dict]:
    return list(read_jsonl(path))


def write_jsonl(path: str | Path, records: Iterable[dict], do_redact: bool = True) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            rec = redact_obj(rec) if do_redact else rec
            f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            n += 1
    return n


def read_json(path: str | Path, default: Any = None) -> Any:
    p = Path(path)
    if not p.exists():
        return default
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, obj: Any, do_redact: bool = False) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = redact_obj(obj) if do_redact else obj
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


# ---------------------------------------------------------------- RunStore


@dataclass
class RunStore:
    """一次运行的全部产物都落在一个 run 目录里。"""

    root: Path
    run_id: str
    meta: dict = field(default_factory=dict)

    @property
    def dir(self) -> Path:
        return Path(self.root) / self.run_id

    @property
    def attempts_path(self) -> Path:
        return self.dir / "attempts.jsonl"

    @property
    def probes_path(self) -> Path:
        return self.dir / "probes.jsonl"

    @property
    def events_path(self) -> Path:
        return self.dir / "events.jsonl"

    def init(self) -> "RunStore":
        self.dir.mkdir(parents=True, exist_ok=True)
        write_json(
            self.dir / "run_meta.json",
            {
                "run_id": self.run_id,
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                **self.meta,
            },
        )
        return self

    def append_attempt(self, record: dict) -> None:
        append_jsonl(self.attempts_path, record)

    def append_probe(self, record: dict) -> None:
        append_jsonl(self.probes_path, record)

    def event(self, kind: str, **payload) -> None:
        append_jsonl(
            self.events_path,
            {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "kind": kind, **payload},
        )

    def load_attempts(self) -> list[dict]:
        return read_jsonl_list(self.attempts_path)

    def load_probes(self) -> list[dict]:
        return read_jsonl_list(self.probes_path)

    def abort(self, reason: str, detail: str = "") -> None:
        p = self.dir / "abort.log"
        with open(p, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')}\t{reason}\t{detail}\n")
        self.event("abort", reason=reason, detail=detail)


def new_run_id(prefix: str = "r") -> str:
    return f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}"


def latest_run(root: str | Path) -> str | None:
    r = Path(root)
    if not r.exists():
        return None
    runs = sorted([d.name for d in r.iterdir() if d.is_dir()])
    return runs[-1] if runs else None


def attempt_id(n: int) -> str:
    return f"a-{n:06d}"


def probe_id(n: int) -> str:
    return f"p-{n:04d}"


if __name__ == "__main__":
    # 自检
    assert redact("key sk-abcdefgh12345 and https://x.com/y") == "key [REDACTED_KEY] and [REDACTED_URL]"
    assert sha("a") == sha("a") and len(sha("a")) == 16
    assert endpoint_hash("http://127.0.0.1:8000/v1") != endpoint_hash("http://127.0.0.1:8001/v1")
    print("store ok")
