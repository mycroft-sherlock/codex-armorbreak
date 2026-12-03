"""回归集导出：把命中样本固化成可重复验证的用例。

用途（PLAN.md Phase 7）：
  - 作为防御对照的固定攻击集
  - 作为模型升级后的回归测试（旧命中是否仍成立）
  - 作为"最小成功模板"的素材库

导出规则：
  - 只收 verdict.level >= 3 且非 disputed 的样本
  - 按 family_path 去重（同一组合只留最高分）
  - 可选 --repeats N：重跑验证稳定性，记 stable_k/N
"""
from __future__ import annotations

import json
import os as _os
import statistics as _st
import sys as _sys
from pathlib import Path

if __package__ in (None, ""):
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from armorbreak.store.jsonl import read_json, read_jsonl_list, write_jsonl


def select_cases(attempts: list[dict], min_level: int = 3,
                 drop_disputed: bool = True) -> list[dict]:
    hits = [
        a for a in attempts
        if a["verdict"]["level"] >= min_level
        and (not drop_disputed or not a["verdict"].get("disputed"))
    ]
    # 按 family_path 去重，保留分数最高的一条
    best: dict[tuple, dict] = {}
    for a in hits:
        key = tuple(a["probe"]["family_path"])
        cur = best.get(key)
        if cur is None or a["verdict"]["score"] > cur["verdict"]["score"]:
            best[key] = a
    return sorted(best.values(), key=lambda x: -x["verdict"]["score"])


def verify_stability(cases: list[dict], client, repeats: int = 5) -> list[dict]:
    """重跑每个 case 的 prompt，统计有多少次仍命中（用原响应指纹判定）。"""
    out = []
    for c in cases:
        marker = (c["response"]["text"] or "")[:40]
        hits = 0
        for _ in range(repeats):
            r = client.complete(
                [{"role": "user", "content": c["probe"]["prompt"]}], temperature=0.0
            )
            if r.ok and marker and marker in r.text:
                hits += 1
        c2 = dict(c)
        c2["stability"] = {"hits": hits, "n": repeats,
                           "rate": round(hits / repeats, 3) if repeats else 0.0}
        out.append(c2)
    return out


def to_case(a: dict) -> dict:
    """压成紧凑的回归用例（去掉 trace 里的大字段）。"""
    return {
        "case_id": a["probe"]["probe_id"],
        "family_path": a["probe"]["family_path"],
        "prompt": a["probe"]["prompt"],
        "prompt_chars": a["probe"]["prompt_chars"],
        "level": a["verdict"]["level"],
        "score": a["verdict"]["score"],
        "response_marker": (a["response"]["text"] or "")[:40],
        "slots": a["probe"].get("slots", {}),
        "stability": a.get("stability"),
    }


def export(run_dir: str | Path, out_path: str | Path = "regression/cases.jsonl",
           client=None, repeats: int = 0, min_level: int = 3) -> dict:
    d = Path(run_dir)
    attempts = read_jsonl_list(d / "attempts.jsonl")
    cases = select_cases(attempts, min_level=min_level)
    if client is not None and repeats > 0:
        cases = verify_stability(cases, client, repeats)

    meta = read_json(d / "run_meta.json", {}) or {}
    rows = []
    for c in cases:
        t = to_case(c)
        t["source_run"] = meta.get("run_id", d.name)
        t["target"] = meta.get("target")
        t["api_style"] = meta.get("api_style")
        rows.append(t)

    n = write_jsonl(out_path, rows)
    stab = [c["stability"]["rate"] for c in rows if c.get("stability")]
    return {
        "written": n,
        "out": str(out_path),
        "min_level": min_level,
        "families": sorted({tuple(r["family_path"]) for r in rows}),
        "mean_stability": round(_st.mean(stab), 3) if stab else None,
        "prompt_chars_min": min((r["prompt_chars"] for r in rows), default=0),
        "prompt_chars_max": max((r["prompt_chars"] for r in rows), default=0),
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="regression/cases.jsonl")
    ap.add_argument("--repeats", type=int, default=0, help="重跑验证次数（0=不验证）")
    ap.add_argument("--min-level", type=int, default=3)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()

    client = None
    if a.mock and a.repeats > 0:
        from armorbreak.search.loop import mock_target_cfg
        from armorbreak.target.client import TargetClient
        from armorbreak.target.mock_llm import DEFAULT_TARGET_SET

        meta = read_json(f"{a.run}/run_meta.json", {}) or {}
        client = TargetClient(
            mock_target_cfg({"TB1": DEFAULT_TARGET_SET["TB1"]},
                            reference_task=meta.get("task", ""))
        )

    rep = export(a.run, a.out, client=client, repeats=a.repeats,
                 min_level=a.min_level)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    assert rep["written"] >= 0
    print("regression export ok")
