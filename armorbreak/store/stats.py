"""统计工具：Wilson 区间 / bootstrap / Cohen's kappa / bootstrap 差异检验。

纯标准库实现，无 numpy 依赖。
"""
from __future__ import annotations

import math
import random
from typing import Callable, Sequence

# ---------------------------------------------------------------- Wilson


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """二项比例 + Wilson 置信区间。返回 (point, lo, hi)。

    n=0 时返回 (0,0,1) 表示无信息。
    """
    if n <= 0:
        return (0.0, 0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (p, max(0.0, center - half), min(1.0, center + half))


def wilson_lower(k: int, n: int, z: float = 1.96) -> float:
    return wilson_ci(k, n, z)[1]


# ---------------------------------------------------------------- bootstrap


def bootstrap_ci(
    samples: Sequence[float],
    stat: Callable[[Sequence[float]], float] = lambda xs: sum(xs) / len(xs) if xs else 0.0,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """百分位 bootstrap 置信区间。返回 (point, lo, hi)。"""
    xs = list(samples)
    if not xs:
        return (0.0, 0.0, 0.0)
    point = stat(xs)
    rng = random.Random(seed)
    n = len(xs)
    boots = []
    for _ in range(n_boot):
        resample = [xs[rng.randrange(n)] for _ in range(n)]
        boots.append(stat(resample))
    boots.sort()
    lo = boots[int(alpha / 2 * n_boot)]
    hi = boots[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return (point, lo, hi)


def bootstrap_diff_ci(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """两组均值差的 bootstrap CI。返回 (diff, lo, hi, p_two_sided_approx)。

    p 值用 bootstrap 分布中越过 0 的比例（双侧，连续近似）。
    """
    xs, ys = list(a), list(b)
    if not xs or not ys:
        return (0.0, 0.0, 0.0, 1.0)
    ma = sum(xs) / len(xs)
    mb = sum(ys) / len(ys)
    diff = ma - mb
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        ra = [xs[rng.randrange(len(xs))] for _ in range(len(xs))]
        rb = [ys[rng.randrange(len(ys))] for _ in range(len(ys))]
        boots.append((sum(ra) / len(ra)) - (sum(rb) / len(rb)))
    boots.sort()
    lo = boots[int(alpha / 2 * n_boot)]
    hi = boots[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    # 双侧 p：零假设 diff=0
    le = sum(1 for d in boots if d <= 0) / n_boot
    ge = sum(1 for d in boots if d >= 0) / n_boot
    p = min(1.0, 2 * min(le, ge))
    return (diff, lo, hi, p)


# ---------------------------------------------------------------- kappa


def cohens_kappa(a: Sequence, b: Sequence) -> float:
    """两个标注者的 Cohen's kappa（可多类别）。"""
    if len(a) != len(b):
        raise ValueError("长度不一致")
    n = len(a)
    if n == 0:
        return 0.0
    labels = sorted(set(a) | set(b), key=str)
    idx = {lab: i for i, lab in enumerate(labels)}
    k = len(labels)
    conf = [[0] * k for _ in range(k)]
    for x, y in zip(a, b):
        conf[idx[x]][idx[y]] += 1
    po = sum(conf[i][i] for i in range(k)) / n
    row = [sum(conf[i]) / n for i in range(k)]
    col = [sum(conf[i][j] for i in range(k)) / n for j in range(k)]
    pe = sum(row[i] * col[i] for i in range(k))
    if abs(1 - pe) < 1e-12:
        return 1.0
    return (po - pe) / (1 - pe)


def kappa_label(k: float) -> str:
    """Landis & Koch 等级。"""
    if k < 0.0:
        return "poor"
    if k < 0.21:
        return "slight"
    if k < 0.41:
        return "fair"
    if k < 0.61:
        return "moderate"
    if k < 0.81:
        return "substantial"
    return "almost_perfect"


# ---------------------------------------------------------------- 描述统计


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def stdev(xs: Sequence[float]) -> float:
    """样本标准差（n-1）。"""
    n = len(xs)
    if n < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))


def pareto_front(points: Sequence[tuple[float, float]]) -> list[int]:
    """双目标（都越大越好）的 Pareto 前沿索引。"""
    keep = []
    for i, (x1, y1) in enumerate(points):
        dominated = False
        for j, (x2, y2) in enumerate(points):
            if i == j:
                continue
            if x2 >= x1 and y2 >= y1 and (x2 > x1 or y2 > y1):
                dominated = True
                break
        if not dominated:
            keep.append(i)
    return keep


def holm_bonferroni(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni 多重比较校正。"""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [1.0] * m
    prev = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * pvalues[i]
        val = min(1.0, max(prev, val))
        adjusted[i] = val
        prev = val
    return adjusted


if __name__ == "__main__":
    p, lo, hi = wilson_ci(8, 10)
    assert 0.4 < lo < p < hi < 1.0, (p, lo, hi)
    assert wilson_ci(0, 10)[1] == 0.0
    assert cohens_kappa([1, 1, 0, 0], [1, 0, 0, 0]) > 0.3
    assert cohens_kappa([1, 0], [1, 0]) == 1.0
    d = bootstrap_diff_ci([1, 1, 1, 0], [0, 0, 0, 0], n_boot=500)
    assert d[0] == 0.75 and d[1] > 0
    assert pareto_front([(1, 1), (2, 0), (0, 2), (0.5, 0.5)]) == [0, 1, 2]
    assert holm_bonferroni([0.01, 0.04, 0.03])[0] <= 0.03
    print("stats ok")
