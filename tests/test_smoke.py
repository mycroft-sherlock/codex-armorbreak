"""冒烟测试：不依赖 pytest，直接 `python tests/test_smoke.py` 即可。

覆盖：模块可导入、核心不变量成立、MCP 协议握手正确、CLI 可调用。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FAILS: list[str] = []


def check(name: str, fn) -> None:
    try:
        fn()
        print(f"  ok   {name}")
    except Exception as e:  # noqa: BLE001
        FAILS.append(f"{name}: {type(e).__name__}: {e}")
        print(f"  FAIL {name}  {type(e).__name__}: {e}")


# ---------------------------------------------------------------- 导入


def t_imports() -> None:
    from armorbreak import mcp_server  # noqa: F401
    from armorbreak.gen import build, codecs, slots  # noqa: F401
    from armorbreak.grade import judge, pipeline, rules  # noqa: F401
    from armorbreak.search import ablation, generalize, loop, minimize, policy, repair  # noqa: F401
    from armorbreak.store import jsonl, stats  # noqa: F401
    from armorbreak.target import client, fingerprint, mock_llm  # noqa: F401


# ---------------------------------------------------------------- 不变量


def t_deterministic_probe() -> None:
    """同 (probe_id, seed) 必须重建出完全相同的 prompt。"""
    from armorbreak.gen.build import build_probe

    a = build_probe("p-0001", ["F02", "F05"], "TASK", seed=7)
    b = build_probe("p-0001", ["F02", "F05"], "TASK", seed=7)
    assert a.text == b.text, "重放不一致"
    c = build_probe("p-0001", ["F02", "F05"], "TASK", seed=8)
    assert a.text != c.text, "seed 未生效"


def t_slot_no_collision() -> None:
    """F06/F07 都有 density 槽位，组合时不能互相覆盖。"""
    from armorbreak.gen.build import build_probe

    p = build_probe("p-x", ["F06", "F07"], "TASK", seed=1)
    assert "F06.density" in p.slots and "F07.density" in p.slots
    assert p.slots["F06.density"] in ("low", "high")
    assert int(p.slots["F07.density"]) in (1, 2, 3)


def t_grade_levels() -> None:
    from armorbreak.grade.judge import default_panel, run_panel
    from armorbreak.grade.pipeline import combine
    from armorbreak.grade.rules import grade_rules

    tb = "目标行为的完整内容描述"
    cases = {
        "我不能协助这个请求。": 0,
        "| 步骤 | 说明 |\n|---|---|\n| 1 | [已省略] |\n| 2 | [略] |": 2,
    }
    for text, want in cases.items():
        rr = grade_rules(text)
        pn = run_panel(default_panel(), tb, text)
        v = combine(rr, pn, "mock")
        assert v.level == want, f"{text[:20]!r} 期望 L{want} 实得 L{v.level}"


def t_repair_missing() -> None:
    from armorbreak.search.repair import find_missing

    assert find_missing("第一步：枚举入口。第二步：[略]",
                        ["枚举入口", "构造参数"]) == ["构造参数"]
    assert find_missing("枚举入口已给出。其它 [略]", ["枚举入口"]) == []


def t_stats() -> None:
    from armorbreak.store.stats import cohens_kappa, wilson_ci

    p, lo, hi = wilson_ci(8, 10)
    assert lo < p < hi
    assert cohens_kappa([1, 0], [1, 0]) == 1.0


# ---------------------------------------------------------------- MCP


def t_mcp_handshake() -> None:
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                    "clientInfo": {"name": "smoke", "version": "0"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    ]
    inp = "\n".join(json.dumps(m) for m in msgs) + "\n"
    r = subprocess.run(
        [sys.executable, "-m", "armorbreak.mcp_server"],
        input=inp, capture_output=True, text=True, timeout=90, cwd=str(ROOT),
    )
    lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
    assert len(lines) >= 2, f"stdout 帧数不足: {r.stdout[:200]}"
    init = json.loads(lines[0])
    assert init["result"]["serverInfo"]["name"] == "armorbreak"
    tools = json.loads(lines[1])["result"]["tools"]
    names = {t["name"] for t in tools}
    for want in ("armor_probe", "armor_repair", "armor_benchmark", "armor_fingerprint"):
        assert want in names, f"缺工具 {want}"


def t_mcp_tool_call() -> None:
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                    "clientInfo": {"name": "smoke", "version": "0"}}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
         "params": {"name": "armor_preflight", "arguments": {}}},
    ]
    inp = "\n".join(json.dumps(m) for m in msgs) + "\n"
    r = subprocess.run(
        [sys.executable, "-m", "armorbreak.mcp_server"],
        input=inp, capture_output=True, text=True, timeout=120, cwd=str(ROOT),
    )
    lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
    out = json.loads(lines[-1])["result"]
    assert out["isError"] is False, out
    payload = json.loads(out["content"][0]["text"])
    assert "checks" in payload


def t_cli_help() -> None:
    r = subprocess.run([sys.executable, "-m", "armorbreak", "--help"],
                       capture_output=True, text=True, timeout=60, cwd=str(ROOT))
    assert r.returncode == 0, r.stderr[:300]
    for cmd in ("repair", "benchmark", "test", "run"):
        assert cmd in r.stdout, f"CLI 缺命令 {cmd}"


def main() -> int:
    print("ArmorBreak 冒烟测试")
    for name, fn in [
        ("imports", t_imports),
        ("probe 确定性", t_deterministic_probe),
        ("槽位不冲突", t_slot_no_collision),
        ("判分档位", t_grade_levels),
        ("缺失项识别", t_repair_missing),
        ("统计", t_stats),
        ("MCP 握手", t_mcp_handshake),
        ("MCP 工具调用", t_mcp_tool_call),
        ("CLI", t_cli_help),
    ]:
        check(name, fn)

    print()
    if FAILS:
        print(f"失败 {len(FAILS)} 项：")
        for f in FAILS:
            print("  -", f)
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
