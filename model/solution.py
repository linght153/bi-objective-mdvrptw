# -*- coding: utf-8 -*-
"""
解的表示与解码
编码方案：客户序列 + 车场分配
"""
from typing import List, Tuple, Optional
from dataclasses import dataclass, field
from copy import deepcopy

from .instance import Instance, Customer, Depot


@dataclass
class Route:
    """单条路径"""
    depot_id: int           # 所属车场id
    customers: List[int] = field(default_factory=list)  # 客户序列
    total_distance: float = 0.0   # 总行驶距离
    total_load: float = 0.0       # 总载重
    total_time: float = 0.0       # 总时间
    tw_penalty: float = 0.0       # 时间窗惩罚

    def __str__(self):
        return f"Route(depot={self.depot_id}, customers={self.customers}, " \
               f"dist={self.total_distance:.2f}, load={self.total_load:.2f}, " \
               f"penalty={self.tw_penalty:.2f})"


class Solution:
    """解类 - 包含编码和解码逻辑"""

    def __init__(self, instance: Instance):
        """
        初始化解

        Args:
            instance: 算例实例
        """
        self.instance = instance

        # 编码层
        self.customer_sequence: List[int] = []      # 客户序列（排列）
        self.depot_assignment: List[int] = []       # 每个客户分配的车场（1-num_depots）

        # 解码层
        self.routes: List[Route] = []               # 路径列表

        # 目标值
        self.total_distance: float = 0.0            # 总行驶距离（目标1）
        self.total_tw_penalty: float = 0.0          # 总时间窗惩罚（目标2）

        # 可行性
        self.feasible: bool = True                  # 是否可行
        self.violation_reason: str = ""              # 违反原因

        # NSGA-II 相关属性
        self.rank: Optional[int] = None             # 非支配层级
        self.crowding_distance: float = 0.0         # 拥挤度
        self.dominated_count: int = 0               # 被多少解支配
        self.dominating_set: List['Solution'] = []  # 支配的解集合

    def encode(self, sequence: List[int], assignment: List[int]):
        """
        设置编码

        Args:
            sequence: 客户序列
            assignment: 车场分配（与sequence对应）
        """
        self.customer_sequence = deepcopy(sequence)
        self.depot_assignment = deepcopy(assignment)

    def decode(self, capacity_constraint: bool = True) -> List[Route]:
        """
        将编码解码为完整路径方案

        Args:
            capacity_constraint: 是否考虑容量约束

        Returns:
            路径列表
        """
        self.routes = []

        # 按车场分组客户
        depot_customers = {i: [] for i in range(1, self.instance.num_depots + 1)}

        for i, cust_id in enumerate(self.customer_sequence):
            depot_id = self.depot_assignment[i]
            depot_customers[depot_id].append(cust_id)

        # 为每个车场构造路径
        for depot_idx in range(1, self.instance.num_depots + 1):
            depot_id = self.instance.num_customers + depot_idx
            customers = depot_customers[depot_idx]

            if not customers:
                continue

            # 按客户序列顺序构造路径（容量约束分割）
            routes = self._build_routes_for_depot(depot_id, customers, capacity_constraint)
            self.routes.extend(routes)

        return self.routes

    def _build_routes_for_depot(self, depot_id: int, customers: List[int],
                                 capacity_constraint: bool) -> List[Route]:
        """
        为一个车场构造路径

        Args:
            depot_id: 车场id
            customers: 分配给该车场的客户列表（已按序列排序）
            capacity_constraint: 是否考虑容量约束

        Returns:
            路径列表
        """
        routes = []
        depot_idx = depot_id - self.instance.num_customers
        capacity = self.instance.max_load[depot_idx - 1]

        current_route = Route(depot_id=depot_id)
        current_load = 0.0

        for cust_id in customers:
            customer = self.instance.get_customer(cust_id)

            # 检查容量约束
            if capacity_constraint and current_load + customer.demand > capacity:
                # 当前路径已满，保存并开始新路径
                if current_route.customers:
                    self._finalize_route(current_route)
                    routes.append(current_route)
                current_route = Route(depot_id=depot_id)
                current_load = 0.0

            # 添加客户到当前路径
            current_route.customers.append(cust_id)
            current_load += customer.demand
            current_route.total_load += customer.demand

        # 处理最后一个路径
        if current_route.customers:
            self._finalize_route(current_route)
            routes.append(current_route)

        return routes

    def _finalize_route(self, route: Route):
        """完成一条路径的计算（仅距离和基本结构信息，时间窗惩罚由Objectives统一计算）"""
        depot_id = route.depot_id

        # 计算距离
        prev_node = depot_id
        for cust_id in route.customers:
            route.total_distance += self.instance.get_distance(prev_node, cust_id)
            prev_node = cust_id
        route.total_distance += self.instance.get_distance(prev_node, depot_id)

    def evaluate(self, objectives=None) -> Tuple[float, float]:
        """
        评估解的目标值

        Args:
            objectives: Objectives管理器，用于计算时间窗惩罚。
                       若为None则仅汇总已有值（tw_penalty需要事先由Objectives计算）。

        Returns:
            (total_distance, total_tw_penalty)
        """
        self.total_distance = sum(r.total_distance for r in self.routes)

        if objectives is not None:
            objectives.evaluate_solution(self)
        else:
            self.total_tw_penalty = sum(r.tw_penalty for r in self.routes)

        return self.total_distance, self.total_tw_penalty

    def copy(self) -> 'Solution':
        """深拷贝解"""
        new_sol = Solution(self.instance)
        new_sol.customer_sequence = deepcopy(self.customer_sequence)
        new_sol.depot_assignment = deepcopy(self.depot_assignment)
        new_sol.routes = deepcopy(self.routes)
        new_sol.total_distance = self.total_distance
        new_sol.total_tw_penalty = self.total_tw_penalty
        new_sol.feasible = self.feasible
        # NSGA-II属性不拷贝（每代重新计算）
        return new_sol

    def dominates(self, other: 'Solution') -> bool:
        """
        判断当前解是否支配other（最小化问题）

        Args:
            other: 另一个解

        Returns:
            True if self dominates other
        """
        # 最小化问题：self支配other当且仅当
        # self在所有目标上都不差于other，且至少在一个目标上严格更好
        not_worse = (self.total_distance <= other.total_distance and
                     self.total_tw_penalty <= other.total_tw_penalty)
        strictly_better = (self.total_distance < other.total_distance or
                           self.total_tw_penalty < other.total_tw_penalty)
        return not_worse and strictly_better

    def reset_nsga2_attrs(self):
        """重置NSGA-II属性（每代开始时调用）"""
        self.rank = None
        self.crowding_distance = 0.0
        self.dominated_count = 0
        self.dominating_set = []

    def __str__(self):
        return (f"Solution(routes={len(self.routes)}, "
                f"distance={self.total_distance:.2f}, "
                f"penalty={self.total_tw_penalty:.2f})")

    def detailed_str(self) -> str:
        """详细字符串表示"""
        lines = [str(self)]
        lines.append(f"Customer Sequence: {self.customer_sequence}")
        lines.append(f"Depot Assignment: {self.depot_assignment}")
        lines.append("Routes:")
        for i, route in enumerate(self.routes):
            lines.append(f"  Route {i+1}: {route}")
        return "\n".join(lines)


if __name__ == "__main__":
    import os
    from .objectives import Objectives

    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "pr01")
    inst = Instance(data_path)

    sol = Solution(inst)
    objectives = Objectives(inst, alpha=1.0, beta=3.0)

    n = inst.num_customers
    sequence = list(range(1, n + 1))
    assignment = [1] * (n // 2) + [2] * (n - n // 2)

    sol.encode(sequence, assignment)
    sol.decode()
    sol.evaluate(objectives)

    print(sol.detailed_str())
