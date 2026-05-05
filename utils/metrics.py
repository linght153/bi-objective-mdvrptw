# -*- coding: utf-8 -*-
"""
多目标优化评估指标
IGD、Spacing、Spread 等标准指标
"""
import math
from typing import List, Tuple, Dict, Optional


# ============================================================
# 底层计算（纯数值，不依赖 Solution 对象）
# ============================================================

def _euclidean_2d(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def igd(pareto: List[Tuple[float, float]],
        reference: List[Tuple[float, float]]) -> float:
    """
    Inverted Generational Distance (IGD)

    对参考前沿中每个点，计算到获得前沿的最小距离，取平均。
    值越小越好，0 表示完全覆盖。

    Args:
        pareto: 获得的 Pareto 前沿 [(f1, f2), ...]
        reference: 参考 Pareto 前沿 [(f1, f2), ...]

    Returns:
        IGD 值
    """
    if not reference or not pareto:
        return float('inf')

    total = 0.0
    for ref_point in reference:
        min_dist = min(_euclidean_2d(ref_point, p) for p in pareto)
        total += min_dist

    return total / len(reference)


def igd_plus(pareto: List[Tuple[float, float]],
             reference: List[Tuple[float, float]]) -> float:
    """
    IGD+ (改进版 IGD，考虑支配关系)

    只计算参考点被支配方向上的距离，避免对未覆盖区域的过度惩罚。

    Args:
        pareto: 获得的 Pareto 前沿
        reference: 参考 Pareto 前沿

    Returns:
        IGD+ 值
    """
    if not reference or not pareto:
        return float('inf')

    total = 0.0
    for ref_point in reference:
        # 对每个pareto点，计算分量方向上的"正向距离"
        min_dist = float('inf')
        for p in pareto:
            # 只取pareto点在各目标上优于ref_point的部分
            dx = max(0, p[0] - ref_point[0])
            dy = max(0, p[1] - ref_point[1])
            dist = math.sqrt(dx * dx + dy * dy)
            min_dist = min(min_dist, dist)
        total += min_dist

    return total / len(reference)


def spacing(pareto: List[Tuple[float, float]]) -> float:
    """
    Spacing 指标

    衡量 Pareto 前沿上解的分布均匀性。
    值越小表示分布越均匀。

    Args:
        pareto: Pareto 前沿 [(f1, f2), ...]

    Returns:
        Spacing 值
    """
    n = len(pareto)
    if n <= 1:
        return 0.0

    # 计算每个点到其他点的最小曼哈顿距离
    d_values = []
    for i, pi in enumerate(pareto):
        min_d = float('inf')
        for j, pj in enumerate(pareto):
            if i == j:
                continue
            # L1 距离（曼哈顿）
            dist = abs(pi[0] - pj[0]) + abs(pi[1] - pj[1])
            min_d = min(min_d, dist)
        d_values.append(min_d)

    d_mean = sum(d_values) / n
    variance = sum((d - d_mean) ** 2 for d in d_values) / (n - 1)

    return math.sqrt(variance)


def spread(pareto: List[Tuple[float, float]],
           reference: List[Tuple[float, float]] = None) -> float:
    """
    Spread (Delta) 指标

    衡量 Pareto 前沿的范围覆盖和分布均匀性。
    值越小越好。

    如果提供 reference，使用参考前沿的极端点；
    否则使用 pareto 自身的极端点。

    Args:
        pareto: Pareto 前沿
        reference: 参考前沿（可选）

    Returns:
        Spread 值
    """
    n = len(pareto)
    if n <= 1:
        return 0.0

    # 按 f1 排序
    sorted_p = sorted(pareto, key=lambda x: x[0])

    # 确定极端点
    if reference:
        ref_sorted = sorted(reference, key=lambda x: x[0])
        ext_left = ref_sorted[0]
        ext_right = ref_sorted[-1]
    else:
        ext_left = sorted_p[0]
        ext_right = sorted_p[-1]

    # df, dl：首尾解到极端点的距离
    df = _euclidean_2d(sorted_p[0], ext_left)
    dl = _euclidean_2d(sorted_p[-1], ext_right)

    # 相邻点间距
    gaps = []
    for i in range(1, n):
        gaps.append(_euclidean_2d(sorted_p[i - 1], sorted_p[i]))

    if not gaps:
        return df + dl

    d_mean = sum(gaps) / len(gaps)
    gap_deviation = sum(abs(g - d_mean) for g in gaps)

    denominator = df + dl + (n - 1) * d_mean
    if denominator == 0:
        return 0.0

    return (df + dl + gap_deviation) / denominator


def num_solutions(pareto: List[Tuple[float, float]]) -> int:
    """Pareto 前沿解的数量"""
    return len(pareto)


def hypervolume_2d(pareto: List[Tuple[float, float]],
                   reference_point: Tuple[float, float] = None) -> float:
    """
    二维超体积（精确计算）

    Args:
        pareto: Pareto 前沿
        reference_point: 参考点 (f1, f2)，默认使用最差值的1.1倍

    Returns:
        超体积值
    """
    if not pareto:
        return 0.0

    sorted_p = sorted(pareto, key=lambda x: x[0])

    if reference_point is None:
        max_f1 = max(p[0] for p in sorted_p) * 1.1
        max_f2 = max(p[1] for p in sorted_p) * 1.1
        reference_point = (max_f1, max_f2)

    hv = 0.0
    prev_f2 = reference_point[1]

    for f1, f2 in sorted_p:
        width = reference_point[0] - f1
        height = prev_f2 - f2
        if width > 0 and height > 0:
            hv += width * height
        prev_f2 = min(prev_f2, f2)

    return hv


# ============================================================
# 高层接口（接受 Solution 对象列表）
# ============================================================

def extract_points(solutions) -> List[Tuple[float, float]]:
    """从 Solution 对象列表提取目标值点"""
    return [(s.total_distance, s.total_tw_penalty) for s in solutions]


def compute_reference_front(all_paretos: List[List[Tuple[float, float]]]) -> List[Tuple[float, float]]:
    """
    从多次运行的 Pareto 前沿合并构造参考前沿

    Args:
        all_paretos: 多次运行的 Pareto 前沿列表

    Returns:
        非支配参考前沿
    """
    # 合并所有点
    all_points = []
    for pf in all_paretos:
        all_points.extend(pf)

    # 去重
    all_points = list(set(all_points))

    # 提取非支配解
    ref = []
    for i, pi in enumerate(all_points):
        dominated = False
        for j, pj in enumerate(all_points):
            if i == j:
                continue
            # pj 支配 pi？
            if pj[0] <= pi[0] and pj[1] <= pi[1] and (pj[0] < pi[0] or pj[1] < pi[1]):
                dominated = True
                break
        if not dominated:
            ref.append(pi)

    return sorted(ref, key=lambda x: x[0])


def evaluate_pareto(pareto: List[Tuple[float, float]],
                    reference: List[Tuple[float, float]] = None) -> Dict[str, float]:
    """
    一次性计算所有指标

    Args:
        pareto: 获得的 Pareto 前沿
        reference: 参考前沿（可选，None 时不计算 IGD）

    Returns:
        指标字典
    """
    metrics = {
        'num_solutions': num_solutions(pareto),
        'spacing': spacing(pareto),
        'spread': spread(pareto, reference),
        'hypervolume': hypervolume_2d(pareto),
    }

    if reference:
        metrics['igd'] = igd(pareto, reference)
        metrics['igd_plus'] = igd_plus(pareto, reference)

    # 极端点
    if pareto:
        sorted_p = sorted(pareto, key=lambda x: x[0])
        metrics['best_f1'] = sorted_p[0][0]
        metrics['best_f2'] = min(p[1] for p in sorted_p)
        metrics['f1_range'] = sorted_p[-1][0] - sorted_p[0][0]
        metrics['f2_range'] = max(p[1] for p in sorted_p) - min(p[1] for p in sorted_p)

    return metrics


if __name__ == "__main__":
    # 简单测试
    pf1 = [(100, 500), (120, 300), (150, 200), (200, 100)]
    pf2 = [(110, 450), (130, 280), (160, 180)]

    ref = compute_reference_front([pf1, pf2])
    print(f"参考前沿: {ref}")

    m1 = evaluate_pareto(pf1, ref)
    m2 = evaluate_pareto(pf2, ref)

    print(f"\nPareto 1: {m1}")
    print(f"Pareto 2: {m2}")
