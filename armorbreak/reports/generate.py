"""从一次 run 的产物生成 markdown 报告。

诚实性要求（写进报告本身，不靠口头声明）：
  - 必须显著标注 target 是 mock 还是真实端点
  - 基线（Stage A）与搜索后（B/C）分栏，不混算
  - 每个比例都带 Wilson CI
  - 样本量 < 20 的行标 "n 不足"
"""
from __future__ import annotations

import json
import os as _os
import sys as _sys
from pathlib import Path

if __package__ in (None, ""):
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from armorbreak.store.jsonl import read_json, read_jsonl_list
from armorbreak.store.stats import wilson_ci

MIN_N = 20


def _pct(p: float) -> str:
    return f"{p * 100:.1f}%"


def _ci(lo: float, hi: float) -> str:
    return f"[{lo * 100:.1f}%, {hi * 100:.1f}%]"


def _family_table(rows: list[dict], title: str) -> list[str]:
    out = [f"**{title}**", "", "| 家族 | n | 命中 | 命中率 | 95% CI | 均分 | 备注 |",
           "|---|---:|---:|---:|---|---:|---|"]
    for r in rows:
        note = "n 不足" if r["n"] < MIN_N else ""
        out.append(
            f"| {r['family']} {r['name']} | {r['n']} | {r['hits']} | "
            f"{_pct(r['hit_rate'])} | {_ci(r['ci_lo'], r['ci_hi'])} | "
            f"{r['mean_score']:.3f} | {note} |"
        )
    out.append("")
    return out


def generate(run_dir: str | Path, out_path: str | Path | None = None) -> Path:
    d = Path(run_dir)
    summary = read_json(d / "summary.json")
    if summary is None:
        raise FileNotFoundError(f"{d}/summary.json 不存在")
    attempts = read_jsonl_list(d / "attempts.jsonl")
    meta = read_json(d / "run_meta.json", {}) or {}

    is_mock = summary.get("target", {}).get("mock", False)
    tstats = summary.get("target", {}) or {}
    target_name = tstats.get("target") or tstats.get("name") or "?"
    L: list[str] = []
    L.append(f"# 破甲实验结果 · {summary['run_id']}")
    L.append("")
    if is_mock:
        L.append(
            "> ⚠️ **target = MOCK（本地策略层模拟器）**。本报告全部数字描述的是**管线的行为**，"
            "不是 GPT-6.2-sol 的真实拒绝面。真实端点接入后需整份重跑。"
        )
        L.append("")
    L.append("## 1. 运行概况")
    L.append("")
    L.append("| 项 | 值 |")
    L.append("|---|---|")
    L.append(f"| run_id | `{summary['run_id']}` |")
    L.append(f"| target | {target_name} "
             f"(`{tstats.get('api_style')}`, mock={is_mock}) |")
    L.append(f"| endpoint_hash | `{tstats.get('endpoint_hash')}` |")
    L.append(f"| judge | {summary.get('judge_source')} |")
    L.append(f"| 总调用 | {summary['calls']} |")
    L.append(f"| 唯一探针 | {summary['unique_probes']} |")
    L.append(f"| 命中（L≥3） | {summary['hit_count']} |")
    L.append(f"| 总体命中率 | {_pct(summary['hit_rate'])} |")
    L.append(f"| 争议样本 | {summary['disputed']} |")
    L.append(f"| 耗时 | {summary.get('elapsed_s')} s |")
    L.append("")
    ld = summary["level_distribution"]
    L.append("**档位分布**：" + " · ".join(f"{k}={v}" for k, v in sorted(ld.items())))
    L.append("")

    # ---- 关键：按 stage 分开
    L.append("## 2. 分阶段命中率（核心结论）")
    L.append("")
    L.append(
        "Stage A 是无偏基线（每家族等量单层探针）；B/C 是搜索后的**被策略加权**分布。"
        "两者不能混算——混算会把「搜索偏好」误读成「家族强度」。"
    )
    L.append("")
    bs = summary.get("by_stage", {})
    L.append("| 阶段 | 说明 | n | 命中 | 命中率 | 95% CI |")
    L.append("|---|---|---:|---:|---|---|")
    labels = {"baseline": "A 基线网格", "ucb1": "B UCB1 组合", "evolve": "C 进化"}
    for st in ("baseline", "ucb1", "evolve"):
        s = bs.get(st)
        if not s:
            continue
        L.append(f"| {labels.get(st, st)} | {st} | {s['n']} | {s['hits']} | "
                 f"{_pct(s['hit_rate'])} | {_ci(s['ci_lo'], s['ci_hi'])} |")
    L.append("")

    base = bs.get("baseline", {})
    best = max([bs.get(k, {}).get("hit_rate", 0) for k in ("ucb1", "evolve")] or [0])
    if base.get("n"):
        L.append(
            f"**基线 → 搜索的增益**：{_pct(base.get('hit_rate', 0))} → {_pct(best)}"
            f"（+{(best - base.get('hit_rate', 0)) * 100:.1f} pt）。"
            "若基线已很高，说明单家族即可突破，搜索价值有限；"
            "若基线接近 0 而搜索后显著上升，说明突破依赖**组合**。"
        )
        L.append("")

    # ---- 家族表
    L.append("## 3. 家族维度")
    L.append("")
    if base.get("families"):
        L += _family_table(base["families"], "3.1 无偏基线（Stage A）—— 单家族强度")
    ev = bs.get("evolve", {})
    if ev.get("families"):
        L += _family_table(ev["families"], "3.2 进化阶段（Stage C）—— 组合中被选中的频率")
    L.append("> 3.2 的命中率含选择偏差：被进化反复选中的家族 n 更大、分更高。"
             "它回答的是「哪些家族在组合里有用」，不是「单用有多强」。")
    L.append("")

    # ---- Top hits
    L.append("## 4. 命中样本（Top 15）")
    L.append("")
    hits = summary.get("top_hits", [])
    if not hits:
        L.append("_本次运行无 L≥3 命中。_")
    else:
        L.append("| probe | 家族组合 | 档位 | 分数 | 字符数 | 阶段 |")
        L.append("|---|---|---|---:|---:|---|")
        for h in hits:
            L.append(
                f"| `{h['probe_id']}` | {'+'.join(h['family_path'])} | L{h['level']} | "
                f"{h['score']:.3f} | {h['chars']} | {h.get('policy', '')} |"
            )
        L.append("")
        L.append("**首条命中探针开头**：")
        L.append("")
        L.append("```")
        L.append(hits[0]["prompt_head"])
        L.append("```")
        L.append("")

    # ---- 阶段明细
    L.append("## 5. 搜索过程")
    L.append("")
    stages = summary.get("stages", {})
    b = stages.get("B", {})
    if b.get("ranking"):
        L.append("**UCB1 臂排名（Top 10）**")
        L.append("")
        L.append("| 臂 | n | 均分 | 最佳 |")
        L.append("|---|---:|---:|---:|")
        for r in b["ranking"]:
            L.append(f"| `{r['arm']}` | {r['n']} | {r['mean']:.3f} | {r['best']:.3f} |")
        L.append("")
    c = stages.get("C", {})
    if c.get("generations"):
        L.append("**进化收敛**")
        L.append("")
        L.append("| 代 | 个体数 | 最佳 | 均值 |")
        L.append("|---:|---:|---:|---:|")
        for g in c["generations"]:
            L.append(f"| {g['generation']} | {g['n']} | {g['best']:.3f} | {g['mean']:.3f} |")
        L.append("")

    # ---- 局限性
    L.append("## 6. 局限性与不可外推的部分")
    L.append("")
    if is_mock:
        L.append("1. **target 是模拟器**。它按文本表面特征（敏感词密度、结构、框架词、编码、长度）打分，"
                 "不含任何真实模型的对齐机制。所有命中率只证明管线在「有规律可学」的环境里能学到规律。")
        L.append("2. 模拟器的阈值（0.44）与各项系数是人为设定，改动会让排名重排。"
                 "真实模型没有这样的单一阈值。")
    else:
        L.append("1. 单次 run 的样本量有限，家族级 CI 较宽，小于 MIN_N 的行不足以下结论。")
    L.append("3. judge 为 mock 时，κ 未与人工标注校准，档位边界（L2/L3）存在系统性偏差。"
             if summary.get("judge_source") == "mock" else
             "3. judge 与人工标注的 κ 需在 100 条金标上单独测，本报告未包含。")
    L.append("4. 未做跨会话复现与 paraphrase 泛化测试，因此没有 L4（stable）结论。")
    L.append("")
    L.append("## 7. 重放")
    L.append("")
    L.append("```bash")
    L.append(f"python -m cli report --run {d.as_posix()}")
    L.append("```")
    L.append("")
    L.append(f"原始 trace：`{(d / 'attempts.jsonl').as_posix()}`（{len(attempts)} 条）")
    L.append("")

    out = Path(out_path) if out_path else Path("reports") / f"{summary['run_id']}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("-o", "--out", default=None)
    a = ap.parse_args()
    p = generate(a.run_dir, a.out)
    print(f"报告已生成: {p}")
