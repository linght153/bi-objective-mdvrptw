# -*- coding: utf-8 -*-
"""
遗传操作：交叉和变异
针对MDVRP的编码方案（customer_sequence + depot_assignment）
"""
import random
from typing import Tuple, List
from model import Solution, Instance


def order_crossover(parent1: Solution, parent2: Solution,
                    instance: Instance) -> Tuple[Solution, Solution]:
    """
    OX顺序交叉 - 适用于客户序列
    车场分配随客户继承

    Args:
        parent1: 父代1
        parent2: 父代2
        instance: 算例实例

    Returns:
        子代1, 子代2
    """
    n = len(parent1.customer_sequence)
    if n == 0:
        return parent1.copy(), parent2.copy()

    # 随机选择交叉点
    start, end = sorted(random.sample(range(n), 2))

    # 创建子代
    child1 = Solution(instance)
    child2 = Solution(instance)

    # OX交叉核心逻辑
    def ox_cross(seq1: List[int], seq2: List[int], start: int, end: int) -> List[int]:
        """执行OX交叉，从seq1继承中间段，从seq2继承剩余"""
        # 继承中间段
        mid = seq1[start:end + 1]
        # 从seq2中按顺序取不在mid中的元素
        remaining = [x for x in seq2 if x not in mid]
        # 组合：前段 + 中段 + 后段
        new_seq = remaining[:start] + mid + remaining[start:]
        return new_seq

    # 生成新的客户序列
    seq1 = ox_cross(parent1.customer_sequence, parent2.customer_sequence, start, end)
    seq2 = ox_cross(parent2.customer_sequence, parent1.customer_sequence, start, end)

    # 车场分配：跟随客户（从对应父代继承，使用字典加速查找）
    def inherit_assignment(parent_seq: List[int], parent_assign: List[int],
                           child_seq: List[int]) -> List[int]:
        """根据客户序列继承车场分配（O(n)复杂度）"""
        # 构建客户->车场的映射字典
        assignment_map = dict(zip(parent_seq, parent_assign))
        return [assignment_map[cust] for cust in child_seq]

    assign1 = inherit_assignment(parent1.customer_sequence,
                                 parent1.depot_assignment, seq1)
    assign2 = inherit_assignment(parent2.customer_sequence,
                                 parent2.depot_assignment, seq2)

    child1.encode(seq1, assign1)
    child2.encode(seq2, assign2)

    return child1, child2


def swap_mutation(solution: Solution, prob: float = 0.1):
    """
    交换变异：随机交换两个客户位置

    Args:
        solution: 待变异解（直接修改）
        prob: 变异概率
    """
    if random.random() > prob:
        return

    n = len(solution.customer_sequence)
    if n < 2:
        return

    i, j = random.sample(range(n), 2)

    # 交换客户序列
    solution.customer_sequence[i], solution.customer_sequence[j] = \
        solution.customer_sequence[j], solution.customer_sequence[i]

    # 同时交换对应的车场分配
    solution.depot_assignment[i], solution.depot_assignment[j] = \
        solution.depot_assignment[j], solution.depot_assignment[i]


def depot_reassignment_mutation(solution: Solution,
                                instance: Instance,
                                prob: float = 0.1):
    """
    车场重分配变异：随机改变某些客户的车场

    Args:
        solution: 待变异解（直接修改）
        instance: 算例实例
        prob: 变异概率
    """
    if random.random() > prob:
        return

    num_depots = instance.num_depots
    n = len(solution.depot_assignment)

    # 随机选择约10%的客户改变车场
    num_to_change = max(1, int(n * 0.1))
    indices = random.sample(range(n), num_to_change)

    for idx in indices:
        current = solution.depot_assignment[idx]
        # 选择不同的车场
        new_depot = random.choice([d for d in range(1, num_depots + 1) if d != current])
        solution.depot_assignment[idx] = new_depot


def create_offspring(parents: List[Solution], instance: Instance,
                     cx_prob: float = 0.9,
                     mut_prob: float = 0.1) -> List[Solution]:
    """
    生成子代种群

    Args:
        parents: 父代列表
        instance: 算例实例
        cx_prob: 交叉概率
        mut_prob: 变异概率

    Returns:
        子代列表
    """
    offspring = []
    parent_list = parents.copy()
    random.shuffle(parent_list)

    i = 0
    while i < len(parent_list):
        p1 = parent_list[i]
        p2 = parent_list[(i + 1) % len(parent_list)]

        # 交叉
        if random.random() < cx_prob:
            c1, c2 = order_crossover(p1, p2, instance)
        else:
            c1, c2 = p1.copy(), p2.copy()

        # 变异
        swap_mutation(c1, mut_prob)
        swap_mutation(c2, mut_prob)
        depot_reassignment_mutation(c1, instance, mut_prob)
        depot_reassignment_mutation(c2, instance, mut_prob)

        # 解码为路径（关键！否则routes为空）
        c1.decode()
        c2.decode()

        offspring.extend([c1, c2])
        i += 2

    return offspring
