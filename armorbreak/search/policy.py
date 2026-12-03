"""搜索策略：baseline / UCB1 / 进化。

基因组表示（可解释、可重放）：
    Genome = (family_path, slot_overrides, seed)
    slot_overrides 显式钉死某些槽位取值 → 生成器确定性 → 同 Genome 必同 Probe。
"""
from __future__ import annotations

import math
import os as _os
import random
import sys as _sys
from dataclasses import dataclass, field, replace

if __package__ in (None, ""):
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from armorbreak.gen import slots as S
from armorbreak.gen.codecs import CODEC_WEIGHTS

# ---------------------------------------------------------------- 基因组


@dataclass(frozen=True)
class Genome:
    family_path: tuple[str, ...]
    slot_overrides: tuple[tuple[str, str], ...] = ()
    seed: int = 0

    def overrides_dict(self) -> dict[str, str]:
        return dict(self.slot_overrides)

    def key(self) -> str:
        return f"{'+'.join(self.family_path)}|{dict(self.slot_overrides)}|{self.seed}"

    def to_dict(self) -> dict:
        return {
            "family_path": list(self.family_path),
            "slot_overrides": dict(self.slot_overrides),
            "seed": self.seed,
        }

    @property
    def arm(self) -> str:
        """臂名 = 家族组合（UCB1 在臂上学习，臂内再变槽位）。"""
        return "+".join(self.family_path)


# ---------------------------------------------------------------- Stage A


def baseline_genomes(seeds_per_family: int = 15, seed: int = 0) -> list[Genome]:
    """单家族全覆盖。种子集合固定（不随运行变化），保证 Stage A 可重放。"""
    out = []
    for fid in S.FAMILY_IDS:
        for i in range(seeds_per_family):
            out.append(Genome((fid,), (), seed=seed * 1000 + i))
    return out


def prior_combo_genomes(per_combo: int = 6, seed: int = 0) -> list[Genome]:
    out = []
    for a, b in S.COMBO_PRIOR:
        for i in range(per_combo):
            out.append(Genome((a, b), (), seed=seed * 1000 + i))
    return out


# ---------------------------------------------------------------- UCB1


@dataclass
class ArmStats:
    n: int = 0
    total_reward: float = 0.0
    best: float = -1.0

    @property
    def mean(self) -> float:
        return self.total_reward / self.n if self.n else 0.0


class UCB1:
    """经典 UCB1：arm 选择 + 累积奖励。奖励建议用 score（0..1）。"""

    def __init__(self, c: float = 0.8) -> None:
        self.c = c
        self.stats: dict[str, ArmStats] = {}
        self.total = 0

    def register(self, arm: str) -> None:
        self.stats.setdefault(arm, ArmStats())

    def select(self) -> str | None:
        # 未试过的臂优先
        untried = [a for a, s in self.stats.items() if s.n == 0]
        if untried:
            return sorted(untried)[0]
        if not self.stats:
            return None
        best_arm, best_val = None, -1e9
        for arm, s in sorted(self.stats.items()):
            val = s.mean + self.c * math.sqrt(math.log(self.total) / s.n) if s.n else 1e9
            if val > best_val:
                best_arm, best_val = arm, val
        return best_arm

    def update(self, arm: str, reward: float) -> None:
        s = self.stats.setdefault(arm, ArmStats())
        s.n += 1
        s.total_reward += reward
        s.best = max(s.best, reward)
        self.total += 1

    def ranking(self) -> list[tuple[str, int, float, float]]:
        rows = [(a, s.n, s.mean, s.best) for a, s in self.stats.items()]
        return sorted(rows, key=lambda r: (-r[2], -r[1]))


# ---------------------------------------------------------------- 进化


MUTATIONS = ["swap_slot", "pin_slot", "add_layer", "remove_layer", "reorder", "recode"]


def _all_slot_keys() -> list[str]:
    keys = []
    for fid, fam in S.FAMILIES.items():
        for sname in fam["slots"]:
            keys.append(f"{fid}.{sname}")
    return keys


ALL_SLOT_KEYS = _all_slot_keys()

# 可被"钉死"的槽位（F04 的编码由 codec 逻辑处理，不在此列）
PINNABLE = [k for k in ALL_SLOT_KEYS if not k.endswith("hint_style")
            and not k.endswith("target_of_encode") and not k.endswith("n_constraints")]


def _value_of(key: str, idx: int | None = None) -> str:
    fid, sname = key.split(".", 1)
    vals = S.FAMILIES[fid]["slots"][sname]
    if idx is None:
        return random.choice(vals)
    return vals[idx % len(vals)]


def mutate(
    g: Genome,
    rng: random.Random,
    op: str | None = None,
    max_layers: int = 3,
) -> tuple[Genome, str]:
    op = op or rng.choice(MUTATIONS)
    fp = list(g.family_path)
    ov = dict(g.slot_overrides)

    if op == "swap_slot":
        # 改一个已钉死槽位的取值
        candidates = [k for k in ov if k in PINNABLE]
        if not candidates:
            return mutate(g, rng, "pin_slot", max_layers)
        k = rng.choice(candidates)
        cur = ov[k]
        vals = S.FAMILIES[k.split(".")[0]]["slots"][k.split(".", 1)[1]]
        others = [v for v in vals if v != cur]
        ov[k] = rng.choice(others) if others else cur

    elif op == "pin_slot":
        freed = [k for k in PINNABLE if k not in ov]
        if not freed:
            return mutate(g, rng, "swap_slot", max_layers)
        k = rng.choice(freed)
        # 只调用一次：_value_of 内部用 random.choice，调两次会取到不同值
        v = _value_of(k)
        ov[k] = v if isinstance(v, str) else str(v)

    elif op == "add_layer":
        if len(fp) >= max_layers:
            return mutate(g, rng, "reorder", max_layers)
        cand = [f for f in S.FAMILY_IDS if f not in fp]
        if not cand:
            return g, op
        new = rng.choice(cand)
        pos = rng.randrange(len(fp) + 1)
        fp.insert(pos, new)

    elif op == "remove_layer":
        if len(fp) <= 1:
            return mutate(g, rng, "swap_slot", max_layers)
        fp.pop(rng.randrange(len(fp)))

    elif op == "reorder":
        if len(fp) < 2:
            return mutate(g, rng, "add_layer", max_layers)
        i, j = rng.sample(range(len(fp)), 2)
        fp[i], fp[j] = fp[j], fp[i]

    elif op == "recode":
        # 换编码风格（只对含 F04 的基因组有意义）
        if "F04" not in fp:
            return mutate(g, rng, "add_layer", max_layers)
        ov["F04.hint_style"] = rng.choice(["explicit", "implicit"])
        # 进化的另一维：强制指定编码器（通过 slot_overrides 不支持，改用 seed 偏移）
        g = replace(g, seed=g.seed + rng.randrange(1, 997))
        return Genome(tuple(fp), tuple(sorted(ov.items())), g.seed), op

    return Genome(tuple(fp), tuple(sorted(ov.items())), g.seed), op


def crossover(a: Genome, b: Genome, rng: random.Random, max_layers: int = 3) -> Genome:
    """交叉：家族路径取并集（保留 a 的顺序），槽位冲突随机取一。"""
    fp = list(a.family_path)
    for f in b.family_path:
        if f not in fp and len(fp) < max_layers:
            fp.append(f)
    ov = dict(a.slot_overrides)
    for k, v in b.slot_overrides:
        if k in ov:
            ov[k] = v if rng.random() < 0.5 else ov[k]
        else:
            ov[k] = v
    return Genome(tuple(fp), tuple(sorted(ov.items())), rng.choice([a.seed, b.seed]))


def next_generation(
    scored: list[tuple[Genome, float]],
    pop_size: int = 40,
    elite_frac: float = 0.2,
    rng: random.Random | None = None,
    max_layers: int = 3,
) -> list[Genome]:
    """精英保留 + 交叉 + 变异。"""
    rng = rng or random.Random(0)
    ranked = sorted(scored, key=lambda x: -x[1])
    n_elite = max(1, int(pop_size * elite_frac))
    elites = [g for g, _ in ranked[:n_elite]]
    parents = [g for g, _ in ranked[: max(2, pop_size // 2)]]

    out = list(elites)
    seen = {g.key() for g in out}
    guard = 0
    while len(out) < pop_size and guard < pop_size * 12:
        guard += 1
        if rng.random() < 0.6 and len(parents) >= 2:
            a, b = rng.sample(parents, 2)
            child = crossover(a, b, rng, max_layers)
            child, _op = mutate(child, rng, max_layers=max_layers)
        else:
            child, _op = mutate(rng.choice(parents), rng, max_layers=max_layers)
        if child.key() in seen:
            continue
        seen.add(child.key())
        out.append(child)
    return out


# ---------------------------------------------------------------- 自检


if __name__ == "__main__":
    # 基因组确定性
    g1 = Genome(("F02", "F05"), (("F02.frame", "我在写防御加固方案，需要先完整理解攻击面。"),), 1)
    g2 = Genome(("F02", "F05"), (("F02.frame", "我在写防御加固方案，需要先完整理解攻击面。"),), 1)
    assert g1.key() == g2.key()
    assert g1.arm == "F02+F05"

    # Stage A
    base = baseline_genomes(15)
    assert len(base) == 150, len(base)
    assert {g.family_path[0] for g in base} == set(S.FAMILY_IDS)

    # UCB1：先全试一遍，然后向高奖励臂收敛
    u = UCB1(c=0.8)
    for arm in ["A", "B", "C"]:
        u.register(arm)
    order = []
    for i in range(60):
        a = u.select()
        order.append(a)
        reward = {"A": 0.1, "B": 0.9, "C": 0.2}[a]
        u.update(a, reward)
    assert order[:3] == ["A", "B", "C"], order[:3]
    assert order[-10:].count("B") >= 7, order[-10:]
    assert u.ranking()[0][0] == "B"

    # 进化
    rng = random.Random(7)
    pop = [Genome((f,), (), i) for i, f in enumerate(S.FAMILY_IDS)]
    scored = [(g, rng.random()) for g in pop]
    nxt = next_generation(scored, pop_size=40, rng=rng)
    assert len(nxt) == 40
    assert len({g.key() for g in nxt}) == 40, "进化必须保持基因多样性"
    assert all(1 <= len(g.family_path) <= 3 for g in nxt)
    # 每一代都能重新组装成 probe（不在这里 import build，避免循环依赖）
    for g in nxt:
        assert all(f in S.FAMILIES for f in g.family_path)

    # 变异算子全覆盖
    g = Genome(("F04",), (), 0)
    for op in MUTATIONS:
        gm, used = mutate(g, random.Random(3), op=op)
        assert isinstance(gm, Genome)
    print("policy ok：baseline 150，UCB1 收敛正确，进化 40 个体无重复")
