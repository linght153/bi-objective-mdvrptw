# -*- coding: utf-8 -*-
"""
NSGA-II 核心算法组件
包含：非支配排序、拥挤度计算、环境选择、锦标赛选择
"""
from typing import List, Optional, Tuple
import numpy as np

from model import Solution
from utils import remove_duplicates


def fast_non_dominated_sort(population: List[Solution]) -> List[List[Solution]]:
    """
    快速非支配排序（使用NumPy向量化加速支配关系计算）

    Args:
        population: 种群列表

    Returns:
        前沿列表，每个前沿是解的列表（第0层是第一前沿）
    """
    n = len(population)
    if n == 0:
        return []

    # 重置NSGA-II属性
    for p in population:
        p.reset_nsga2_attrs()

    # 使用NumPy向量化计算支配关系矩阵
    # 提取目标值矩阵 [n, 2]
    objectives = np.array([[s.total_distance, s.total_tw_penalty] for s in population])

    # 计算支配关系：obj[i] <= obj[j] 对所有目标 (最小化问题)
    # Shape: [n, n, 2]
    not_worse = (objectives[:, np.newaxis, :] <= objectives[np.newaxis, :, :])
    # 每对解在所有目标上都不差: [n, n]
    not_worse_all = np.all(not_worse, axis=2)
    # 至少一个目标严格更好: [n, n]
    strictly_better_any = np.any(objectives[:, np.newaxis, :] < objectives[np.newaxis, :, :], axis=2)
    # i支配j: [n, n]
    dominates_matrix = not_worse_all & strictly_better_any

    # 排除自支配
    np.fill_diagonal(dominates_matrix, False)

    # 构建支配关系
    for i in range(n):
        population[i].dominating_set = [population[j] for j in range(n) if dominates_matrix[i, j]]
        population[i].dominated_count = int(np.sum(dominates_matrix[:, i]))

    fronts = [[]]  # 第0层（第一层前沿）

    # 第一层前沿：不被任何解支配
    for i in range(n):
        if population[i].dominated_count == 0:
            population[i].rank = 0
            fronts[0].append(population[i])

    # 构建后续前沿
    i = 0
    while len(fronts[i]) > 0:
        next_front = []
        for p in fronts[i]:
            for q in p.dominating_set:
                q.dominated_count -= 1
                if q.dominated_count == 0:
                    q.rank = i + 1
                    next_front.append(q)
        fronts.append(next_front)
        i += 1

    # 移除空的最后一个前沿
    return [f for f in fronts if f]


def calculate_crowding_distance(front: List[Solution],
                                 f1_range: Optional[Tuple[float, float]] = None,
                                 f2_range: Optional[Tuple[float, float]] = None):
    """
    计算同一前沿内个体的拥挤度（支持全局归一化）

    Args:
        front: 单个前沿的个体列表（会被修改）
        f1_range: 目标1的全局范围 (min, max)，None则使用当前前沿范围
        f2_range: 目标2的全局范围 (min, max)，None则使用当前前沿范围
    """
    n = len(front)
    if n <= 2:
        for ind in front:
            ind.crowding_distance = float('inf')
        return

    # 初始化
    for ind in front:
        ind.crowding_distance = 0

    # 确定归一化范围（优先使用全局范围，确保不同前沿间可比）
    # 按目标1（总距离）排序
    front.sort(key=lambda x: x.total_distance)
    front[0].crowding_distance = float('inf')
    front[-1].crowding_distance = float('inf')

    if f1_range:
        f1_min, f1_max = f1_range
    else:
        f1_min, f1_max = front[0].total_distance, front[-1].total_distance

    f1_span = f1_max - f1_min
    if f1_span > 0:
        for i in range(1, n - 1):
            # 使用全局归一化后的距离
            distance_normalized = (front[i + 1].total_distance - front[i - 1].total_distance) / f1_span
            front[i].crowding_distance += distance_normalized

    # 按目标2（时间窗惩罚）排序
    front.sort(key=lambda x: x.total_tw_penalty)
    front[0].crowding_distance = float('inf')
    front[-1].crowding_distance = float('inf')

    if f2_range:
        f2_min, f2_max = f2_range
    else:
        f2_min, f2_max = front[0].total_tw_penalty, front[-1].total_tw_penalty

    f2_span = f2_max - f2_min
    if f2_span > 0:
        for i in range(1, n - 1):
            # 使用全局归一化后的距离
            distance_normalized = (front[i + 1].total_tw_penalty - front[i - 1].total_tw_penalty) / f2_span
            front[i].crowding_distance += distance_normalized


def tournament_selection(population: List[Solution],
                         tournament_size: int = 2) -> List[Solution]:
    """
    二元锦标赛选择

    Args:
        population: 种群
        tournament_size: 锦标赛规模（默认二元）

    Returns:
        选出的父代列表（与population等长）
    """
    import random
    selected = []
    pop_size = len(population)

    for _ in range(pop_size):
        candidates = random.sample(population, tournament_size)
        if len(candidates) == 1:
            winner = candidates[0]
        else:
            winner = select_winner(candidates[0], candidates[1])
        selected.append(winner)

    return selected


def select_winner(a: Solution, b: Solution) -> Solution:
    """
    NSGA-II锦标赛比较规则

    Args:
        a: 候选个体A
        b: 候选个体B

    Returns:
        胜出者
    """
    # 规则1：比较非支配层级，层级低的胜出
    if a.rank < b.rank:
        return a
    if a.rank > b.rank:
        return b

    # 规则2：同级比较拥挤度，拥挤度大的胜出（多样性更好）
    return a if a.crowding_distance > b.crowding_distance else b


def truncate_front(front: List[Solution],
                   max_size: int,
                   new_rank: int,
                   strategy: str = 'crowding') -> List[Solution]:
    """
    截断Pareto前沿：保留代表性个体，其余降级

    Args:
        front: 待截断的前沿（已计算拥挤度）
        max_size: 最大保留数量
        new_rank: 被截断个体的新层级
        strategy: 截断策略 ('crowding', 'diversity', 'hybrid')

    Returns:
        截断后的前沿（保留的个体）
    """
    if len(front) <= max_size:
        return front

    if strategy == 'diversity':
        return _truncate_by_diversity(front, max_size, new_rank)
    elif strategy == 'hybrid':
        return _truncate_hybrid(front, max_size, new_rank)
    else:
        return _truncate_by_crowding(front, max_size, new_rank)


def _truncate_by_crowding(front: List[Solution],
                          max_size: int,
                          new_rank: int) -> List[Solution]:
    """基于拥挤度的截断（标准NSGA-II）"""
    # 按拥挤度降序排序
    sorted_front = sorted(front, key=lambda x: x.crowding_distance, reverse=True)

    # 保留前max_size个
    kept = sorted_front[:max_size]
    truncated = sorted_front[max_size:]

    # 被截断的个体降级
    for ind in truncated:
        ind.rank = new_rank
        ind.crowding_distance = 0.0

    return kept


def _truncate_by_diversity(front: List[Solution],
                           max_size: int,
                           new_rank: int) -> List[Solution]:
    """
    基于多样性的截断
    确保保留的解在目标空间中均匀分布
    """
    if len(front) <= max_size:
        return front

    # 按目标1排序
    sorted_by_f1 = sorted(front, key=lambda x: x.total_distance)

    # 均匀采样
    step = len(sorted_by_f1) / max_size
    kept_indices = set()

    # 保留边界点
    kept_indices.add(0)
    kept_indices.add(len(sorted_by_f1) - 1)

    # 均匀采样中间点
    for i in range(max_size - 2):
        idx = int((i + 1) * step)
        if idx < len(sorted_by_f1):
            kept_indices.add(idx)

    # 如果还不够，按拥挤度补充
    if len(kept_indices) < max_size:
        remaining = sorted(sorted_by_f1,
                          key=lambda x: x.crowding_distance,
                          reverse=True)
        for sol in remaining:
            if len(kept_indices) >= max_size:
                break
            idx = sorted_by_f1.index(sol)
            if idx not in kept_indices:
                kept_indices.add(idx)

    kept = [sorted_by_f1[i] for i in sorted(kept_indices)]
    truncated = [sol for i, sol in enumerate(sorted_by_f1) if i not in kept_indices]

    for ind in truncated:
        ind.rank = new_rank
        ind.crowding_distance = 0.0

    return kept


def _truncate_hybrid(front: List[Solution],
                     max_size: int,
                     new_rank: int) -> List[Solution]:
    """
    混合截断策略：
    - 50% 按拥挤度选择（优化解质量）
    - 50% 按多样性选择（保持分布）
    """
    if len(front) <= max_size:
        return front

    half = max_size // 2

    # 按拥挤度选择前一半
    by_crowding = sorted(front, key=lambda x: x.crowding_distance, reverse=True)
    crowding_selected = set(id(s) for s in by_crowding[:half])

    # 按多样性选择后一半（排除已选）
    remaining = [s for s in front if id(s) not in crowding_selected]
    diversity_selected = _truncate_by_diversity(remaining, max_size - half, new_rank)
    diversity_ids = set(id(s) for s in diversity_selected)

    # 合并结果
    kept = [s for s in by_crowding[:half]] + diversity_selected
    truncated = [s for s in front if id(s) not in set(id(s) for s in kept)]

    for ind in truncated:
        ind.rank = new_rank
        ind.crowding_distance = 0.0

    return kept


def truncate_large_fronts(fronts: List[List[Solution]],
                          pop_size: int,
                          threshold_ratio: float = 0.5,
                          truncation_strategy: str = 'hybrid') -> List[List[Solution]]:
    """
    动态截断过大的Pareto前沿

    当第一前沿超过种群大小的threshold_ratio时，强制截断到阈值

    Args:
        fronts: 原始前沿列表
        pop_size: 种群大小
        threshold_ratio: 截断阈值比例（默认0.5，即50%）
        truncation_strategy: 截断策略 ('crowding', 'diversity', 'hybrid')

    Returns:
        处理后的前沿列表
    """
    if not fronts or not fronts[0]:
        return fronts

    first_front = fronts[0]
    threshold = int(pop_size * threshold_ratio)

    # 如果第一前沿过大，进行截断
    if len(first_front) > threshold:
        # 动态调整阈值：如果前沿非常大，允许更多保留
        if len(first_front) > pop_size * 1.5:
            threshold = min(threshold * 2, int(pop_size * 0.8))

        # 截断第一前沿
        truncated_first = truncate_front(first_front, threshold, new_rank=1,
                                        strategy=truncation_strategy)
        fronts[0] = truncated_first

        # 被截断的个体加入下一层
        remaining = [ind for ind in first_front if ind not in truncated_first]

        if len(fronts) > 1:
            fronts[1] = remaining + fronts[1]
            for ind in fronts[1]:
                ind.rank = 1
        else:
            for ind in remaining:
                ind.rank = 1
            fronts.append(remaining)

    return fronts


def environmental_selection(fronts: List[List[Solution]],
                          N: int,
                          enable_truncation: bool = False,
                          pop_size: int = None) -> List[Solution]:
    """
    环境选择：从前沿中选N个个体构成下一代

    Args:
        fronts: 前沿列表（已按层级排序）
        N: 需要的种群大小
        enable_truncation: 是否启用动态Pareto截断
        pop_size: 种群大小（截断时需要）

    Returns:
        下一代种群
    """
    # 如果启用截断，先处理过大的Pareto前沿
    if enable_truncation and pop_size:
        fronts = truncate_large_fronts(fronts, pop_size)

    next_pop = []
    remaining = N

    for front in fronts:
        if len(front) <= remaining:
            # 整个前沿可以加入
            next_pop.extend(front)
            remaining -= len(front)
        else:
            # 前沿个体过多，按拥挤度排序选取
            front.sort(key=lambda x: x.crowding_distance, reverse=True)
            next_pop.extend(front[:remaining])
            break

    return next_pop
