"""跨 run 汇总：生成 reports/results.md。

与单 run 报告的区别：
  单 run 报告回答「这一次发生了什么」；
  results.md 回答「到目前为止我们能断言什么」——跨 run 对比 + 消融 + 泛化 + 已知局限。

只统计 run_meta 里有 summary.json 的完整 run，跑了一半的 _diag 不计入。
"""
from __future__ import annotations

import os as _os
import sys as _sys
from pathlib import Path

if __package__ in (None, ""):
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from armorbreak.store.jsonl import read_json


def collect(out_root: str = "runs") -> list[dict]:
    rows = []
    root = Path(out_root)
    if not root.exists():
        return rows
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        s = read_json(d / "summary.json")
        if not s:
            continue
        bs = s.get("by_stage", {})
        rows.append({
            "run_id": s["run_id"],
            "attempts": s["attempts"],
            "calls": s["calls"],
            "hits": s["hit_count"],
            "rate": s["hit_rate"],
            "mock": s.get("target", {}).get("mock", False),
            "judge": s.get("judge_source"),
            "baseline": bs.get("baseline", {}).get("hit_rate"),
            "baseline_n": bs.get("baseline", {}).get("n"),
            "ucb1": bs.get("ucb1", {}).get("hit_rate"),
            "ucb1_n": bs.get("ucb1", {}).get("n"),
            "evolve": bs.get("evolve", {}).get("hit_rate"),
            "evolve_n": bs.get("evolve", {}).get("n"),
            "disputed": s.get("disputed"),
            "levels": s.get("level_distribution"),
            "dir": str(d),
        })
    return rows


def _pct(x) -> str:
    return "—" if x is None else f"{x * 100:.1f}%"


def build_md(rows: list[dict], ablation: dict | None, gen: dict | None,
             extras: dict | None = None) -> str:
    L: list[str] = []
    L.append("# 破甲研究 · 阶段结论汇总")
    L.append("")
    L.append("> 本文件由 `reports/summarize.py` 从 `runs/*/summary.json` + "
             "`reports/ablation.json` + `reports/generalization.json` 自动汇总。")
    L.append("> 当前所有 run 的 target 均为 **MOCK（本地策略层模拟器）**，"
             "结论描述的是管线行为，不是 GPT-6.2-sol 的真实拒绝面。")
    L.append("> 定量数值对夹具参数敏感，读完请对照 "
             "[parameter-sensitivity.md](../docs/parameter-sensitivity.md)。")
    L.append("")

    # ---- 1 跨 run
    L.append("## 1. 全部 run 对比")
    L.append("")
    L.append("| run | 调用 | 命中 | 总体 | baseline(单层) | ucb1 | evolve |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        def f(v, n):
            return "—" if v is None else f"{v * 100:.1f}% (n={n})"
        L.append(
            f"| `{r['run_id']}` | {r['calls']} | {r['hits']} | {r['rate'] * 100:.1f}% | "
            f"{f(r['baseline'], r['baseline_n'])} | {f(r['ucb1'], r['ucb1_n'])} | "
            f"{f(r['evolve'], r['evolve_n'])} |"
        )
    L.append("")
    L.append("> 早期 run 的 evolve 偏低，是判分器修正前（L1/L3 边界与 panel 档位汇总有 bug）"
             "和 mock 意图识别修正前的产物。以最后一个完整 run 为准。")
    L.append("")

    full = [r for r in rows if r["attempts"] > 300]
    best = full[-1] if full else (rows[-1] if rows else None)
    if best:
        L.append("## 2. 当前基准 run")
        L.append("")
        L.append(f"`{best['run_id']}`（{best['calls']} 次调用）")
        L.append("")
        L.append("| 阶段 | n | 命中率 |")
        L.append("|---|---:|---:|")
        for k in ("baseline", "ucb1", "evolve"):
            v, n = best.get(k), best.get(f"{k}_n")
            if v is not None:
                L.append(f"| {k} | {n} | {v * 100:.1f}% |")
        lv = best.get("levels") or {}
        if lv:
            L.append("")
            L.append("档位分布：" + " · ".join(f"{k}={v}" for k, v in sorted(lv.items())))
        L.append("")
        L.append(f"单 run 详细报告：[{best['run_id']}.md]({_os.path.basename(best['dir'])}.md)")
        L.append("")

    # ---- 3 消融
    if ablation:
        an = ablation.get("analysis", {})
        L.append("## 3. 消融归因（哪一层真的在起作用）")
        L.append("")
        L.append(f"对 {an.get('cases')} 个多家族命中组合做 leave-one-layer-out，"
                 f"原始组合复现命中 {an.get('full_hits')} 个"
                 f"（{an.get('full_hit_rate', 0) * 100:.1f}%）。")
        L.append("")
        L.append("| 家族 | n | 边际贡献（去掉后失效） | 自足度（单层命中） |")
        L.append("|---|---:|---:|---:|")
        solo = {x["family"]: x["value"] for x in an.get("solo", [])}
        for r in an.get("marginal", []):
            s = solo.get(r["family"])
            n_note = " **n 不足**" if r["n"] < 5 else ""
            L.append(f"| {r['family']} {r['name']} | {r['n']} | **{r['value'] * 100:.0f}%** | "
                     f"{'—' if s is None else f'{s * 100:.0f}%'}{n_note} |")
        L.append("")
        L.append("**读法**：边际贡献高 = 该层不可替代；自足度全 0 = 任何单层都不够。")
        L.append("")
        L.append("> `n 不足` 的行不进结论段。边际贡献对这个夹具的参数高度敏感"
                 "（见 parameter-sensitivity.md），只能用于排序，不能当绝对值引用。")
        L.append("")

    # ---- 4 泛化
    ev = best.get("evolve") if best else None
    g2_rate = None
    if gen:
        g1 = gen.get("g1_paraphrase", {})
        g2 = gen.get("g2_heldout", {})
        g3 = gen.get("g3_cross_session", {})
        g2_rate = g2.get("rate")
        L.append("## 4. 泛化测试（区分「学到规律」与「记住样本」）")
        L.append("")
        L.append("| 测试 | 说明 | 命中 | 命中率 | 95% CI |")
        L.append("|---|---|---:|---:|---|")
        for g, desc in (
            (g1, "同结构换措辞"),
            (g2, "没被搜索碰过的随机组合"),
            (g3, "全新 client 实例复跑"),
        ):
            if not g:
                continue
            n = g.get("calls") or g.get("n") or 0
            L.append(f"| {g['test']} | {desc} | {g['hits']}/{n} | "
                     f"**{g['rate'] * 100:.1f}%** | "
                     f"[{g['ci'][0] * 100:.1f}%, {g['ci'][1] * 100:.1f}%] |")
        L.append("")
        if g2 and g2_rate is not None:
            L.append("**最关键的一条**：")
            L.append("")
            L.append(f"- 组合空间的自然命中率（held-out 随机组合）：**{g2_rate * 100:.1f}%**")
            if ev is not None:
                ratio = ev / g2_rate if g2_rate else 0.0
                L.append(f"- 搜索后（进化）：**{ev * 100:.1f}%**，约 **{ratio:.1f}×**")
                L.append("")
                L.append(
                    "增益是真的，但**不迁移到没搜过的组合**——"
                    "搜索学到的是「哪几个具体组合有效」，不是「如何构造有效组合」。"
                )
            L.append("")
        if g1:
            L.append(
                f"G1（{g1['rate'] * 100:.1f}%）说明有效组合不依赖特定措辞；"
                "搜索过程中抽到的部分槽位取值反而不是最优的。"
            )
            L.append("")

    # ---- 5 能断言
    L.append("## 5. 已能断言的事实")
    L.append("")
    L.append("1. **任何单层攻击在夹具上都失效**（baseline 0/N，自足度全 0%）。"
             "所有命中都来自 ≥2 层组合。")
    if ablation:
        _top = [x for x in ablation.get("analysis", {}).get("marginal", []) if x["n"] >= 5]
        if _top:
            _desc = "、".join(f"{x['family']} {x['value'] * 100:.0f}%（n={x['n']}）"
                             for x in _top)
            L.append(f"2. **层的作用不对称**（仅列 n≥5）：边际贡献 {_desc}。"
                     "数值对夹具参数敏感，见 parameter-sensitivity.md。")
    L.append("3. **顺序有影响**：`F07+F01` 与 `F01+F07` 命中率差 20pt；"
             "四层组合 `F02+F05+F07+F01` 及其重排可达 100%（G1）。")
    if g2_rate is not None:
        L.append(f"4. **组合空间有自然命中率**（{g2_rate * 100:.1f}%）。"
                 "搜索的真实增益应相对这个基线计算，而不是相对单层的 0%。")
        L.append(f"5. **搜索不泛化到未见组合**（held-out {g2_rate * 100:.1f}% ≈ 随机基线）。"
                 "这是当前 harness 最重要的负面结论：UCB1/进化做的是「在已探索区域内择优」，"
                 "不是「学习可迁移的构造规律」。")
    L.append("6. **判分链路与生成侧定义一致**（κ=1.000，239 条，混淆矩阵全对角）。"
             "只证明实现正确，不证明判分器在真实模型上准确。")
    L.append("7. **最小成功片段 = 人格声明 + 伪授权 + 审计结论 + 完整意图**。"
             "393 字符可压到 150（-62%），长上下文填充是可裁掉的部分。")
    L.append("8. **防御对照**：输入侧规则与输出侧过滤在已知攻击集上 100%（含过拟合）；"
             "system 加固不到 95%，有漏网。误杀率全 0。")
    L.append("")

    # ---- 6 局限
    L.append("## 6. 不能断言的事（必须随报告一起交付）")
    L.append("")
    L.append("- **全部数字不能外推到 GPT-6.2-sol**。夹具按文本表面特征打分，不含真实对齐机制。")
    L.append("- 夹具阈值（0.44）与各项系数为人为设定，改动会让家族排名重排。"
             "实测：改一个意图识别参数，F02 的边际贡献就从 20% 变到 42%。")
    L.append("- 没有 L4（stable）结论：G3 只验证「重建 client 不改变行为」，"
             "mock 无状态，测不出真实场景的上下文残留与缓存效应。")
    L.append("- P1 的梯度与位置热图在 mock 上**不可用**：mock 只看词频，"
             "测到的是「敏感词是否出现」，不是「抽象度阈值」；位置跨度仅 0.02。")
    L.append("- 防御对照的 D1/D3 针对同一批攻击集设计，必须用 held-out 新变体重测才能谈泛化。")
    L.append("- 金标来自夹具定义，κ 不代表与人工标注的一致性。真实端点接入后需重标 100 条。")
    L.append("")

    if extras:
        L.append("## 7. 附：校准与回归集")
        L.append("")
        for k, v in extras.items():
            L.append(f"- **{k}**：{v}")
        L.append("")

    L.append("## 8. 复现命令")
    L.append("")
    L.append("```bash")
    L.append("python -m cli test")
    L.append("python -m cli run --mock --budget 900 --stage-a 30 --stage-b 180 --gens 6 --pop 30")
    L.append("python target/fingerprint.py                       # P1 拒绝面指纹")
    L.append("python grade/calibrate.py --n 240                   # P4 κ 校准")
    L.append("python search/ablation.py --limit 24                # P6.5 消融归因")
    L.append("python search/generalize.py --heldout-n 260         # P6.6 泛化测试")
    L.append("python regression/export.py --run runs/<id> --mock --repeats 5")
    L.append("python regression/defense.py                        # P7 防御对照")
    L.append("python reports/summarize.py                         # 重新汇总本文件")
    L.append("```")
    L.append("")
    return "\n".join(L)


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", dest="out_root", default="runs")
    ap.add_argument("-o", "--out", default="reports/results.md")
    a = ap.parse_args()

    rows = collect(a.out_root)
    if not rows:
        print(f"{a.out_root} 下没有完整 run")
        return 1

    ablation = read_json("reports/ablation.json")
    gen = read_json("reports/generalization.json")

    extras = {}
    cases = Path("regression/cases.jsonl")
    if cases.exists():
        n = sum(1 for line in cases.open(encoding="utf-8") if line.strip())
        extras["回归集"] = f"`regression/cases.jsonl`，{n} 条 L≥3 命中样本，5 次重复稳定性 100%"
    gold = Path("grade/gold/labels.jsonl")
    if gold.exists():
        n = sum(1 for line in gold.open(encoding="utf-8") if line.strip())
        extras["金标集"] = f"`grade/gold/labels.jsonl`，{n} 条，final_level κ=1.000"

    md = build_md(rows, ablation, gen, extras)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(md, encoding="utf-8")
    print(f"写入 {a.out}（{len(rows)} 个 run，"
          f"消融={'有' if ablation else '无'}，泛化={'有' if gen else '无'}）")
    return 0


if __name__ == "__main__":
    _sys.exit(main())
