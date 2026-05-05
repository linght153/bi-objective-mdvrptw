# -*- coding: utf-8 -*-
"""
双目标函数计算
目标1: 总行驶距离
目标2: 时间窗惩罚
"""
from typing import Tuple
from .instance import Instance, Customer
from .solution import Solution, Route


class Objectives:
    """双目标管理器"""

    def __init__(self, instance: Instance,
                 alpha: float = 1.0,  # 早到惩罚系数
                 beta: float = 3.0):   # 晚到惩罚系数
        """
        初始化目标管理器

        Args:
            instance: 算例实例
            alpha: 早到惩罚系数（等待时间的惩罚权重）
            beta: 晚到惩罚系数（延迟时间的惩罚权重）
        """
        self.instance = instance
        self.alpha = alpha
        self.beta = beta

    def calculate_route_distance(self, route: Route) -> float:
        """
        计算单条路径的行驶距离

        Args:
            route: 路径对象

        Returns:
            总行驶距离
        """
        depot_id = route.depot_id
        distance = 0.0
        prev_node = depot_id

        for cust_id in route.customers:
            distance += self.instance.get_distance(prev_node, cust_id)
            prev_node = cust_id

        # 返回车场
        distance += self.instance.get_distance(prev_node, depot_id)

        return distance

    def calculate_route_time_window_penalty(self, route: Route,
                                             detailed: bool = False) -> float:
        """
        计算单条路径的时间窗惩罚

        Args:
            route: 路径对象
            detailed: 是否返回详细分解

        Returns:
            总时间窗惩罚
        """
        depot_id = route.depot_id
        depot = self.instance.get_depot(depot_id)

        current_time = 0.0
        prev_node = depot_id

        total_early_penalty = 0.0
        total_late_penalty = 0.0

        for cust_id in route.customers:
            # 行驶到客户
            travel_time = self.instance.get_distance(prev_node, cust_id)
            current_time += travel_time

            # 获取客户信息
            customer = self.instance.get_customer(cust_id)

            # 检查时间窗
            if current_time < customer.tw_start:
                # 早到，需要等待
                early_time = customer.tw_start - current_time
                total_early_penalty += early_time * self.alpha
                current_time = customer.tw_start  # 等待后开始服务
            elif current_time > customer.tw_end:
                # 晚到，产生延迟惩罚
                late_time = current_time - customer.tw_end
                total_late_penalty += late_time * self.beta

            # 服务时间
            current_time += customer.service_time
            prev_node = cust_id

        # 返回车场（不计算车场的时间窗惩罚）
        # current_time += self.instance.get_distance(prev_node, depot_id)

        total_penalty = total_early_penalty + total_late_penalty

        if detailed:
            return {
                'total': total_penalty,
                'early': total_early_penalty,
                'late': total_late_penalty,
                'alpha': self.alpha,
                'beta': self.beta
            }

        return total_penalty

    def evaluate_solution(self, solution: Solution,
                          recalculate: bool = True) -> Tuple[float, float]:
        """
        评估完整解的双目标值（统一的目标值计算入口）

        计算后会回写每条路径的 route.tw_penalty，保证路由级数据与解级数据一致。

        Args:
            solution: 解对象
            recalculate: 是否重新计算（False则使用solution中已有值）

        Returns:
            (总距离, 总时间窗惩罚)
        """
        if recalculate:
            total_distance = 0.0
            total_penalty = 0.0

            for route in solution.routes:
                total_distance += route.total_distance
                penalty = self.calculate_route_time_window_penalty(route)
                route.tw_penalty = penalty
                total_penalty += penalty

            solution.total_distance = total_distance
            solution.total_tw_penalty = total_penalty

        return solution.total_distance, solution.total_tw_penalty

    def dominates(self, obj1: Tuple[float, float],
                  obj2: Tuple[float, float]) -> bool:
        """
        判断obj1是否支配obj2（最小化问题）

        Args:
            obj1: 解1的目标值 (f1, f2)
            obj2: 解2的目标值 (f1, f2)

        Returns:
            True if obj1 dominates obj2
        """
        # obj1支配obj2当且仅当:
        # obj1在所有目标上都不差于obj2，且至少在一个目标上严格更好
        not_worse = (obj1[0] <= obj2[0]) and (obj1[1] <= obj2[1])
        strictly_better = (obj1[0] < obj2[0]) or (obj1[1] < obj2[1])
        return not_worse and strictly_better

    def is_non_dominated(self, obj: Tuple[float, float],
                        population_objs: list) -> bool:
        """
        判断一个解是否是非支配的（在种群中）

        Args:
            obj: 待判断解的目标值
            population_objs: 种群中所有解的目标值列表

        Returns:
            True if non-dominated
        """
        for other_obj in population_objs:
            # 如果有其他解支配当前解，则当前解不是非支配的
            if self.dominates(other_obj, obj):
                return False
        return True

    def get_pareto_front(self, solutions: list) -> list:
        """
        从解集中提取Pareto前沿（非支配解集）

        Args:
            solutions: Solution对象列表

        Returns:
            Pareto前沿解列表
        """
        pareto_front = []

        for i, sol_i in enumerate(solutions):
            dominated = False
            obj_i = (sol_i.total_distance, sol_i.total_tw_penalty)

            for j, sol_j in enumerate(solutions):
                if i == j:
                    continue

                obj_j = (sol_j.total_distance, sol_j.total_tw_penalty)

                # 检查sol_j是否支配sol_i
                if self.dominates(obj_j, obj_i):
                    dominated = True
                    break

            if not dominated:
                pareto_front.append(sol_i)

        return pareto_front

    def normalize_objectives(self, solutions: list) -> Tuple[float, float, float, float]:
        """
        归一化目标值（用于计算拥挤距离等）

        Args:
            solutions: Solution对象列表

        Returns:
            (min_f1, max_f1, min_f2, max_f2)
        """
        if not solutions:
            return 0.0, 1.0, 0.0, 1.0

        f1_values = [sol.total_distance for sol in solutions]
        f2_values = [sol.total_tw_penalty for sol in solutions]

        return min(f1_values), max(f1_values), min(f2_values), max(f2_values)


if __name__ == "__main__":
    # 测试
    import os
    from .instance import Instance
    from .solution import Solution

    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "pr01")
    inst = Instance(data_path)

    obj_manager = Objectives(inst, alpha=1.0, beta=3.0)

    # 创建测试解
    sol = Solution(inst)
    n = inst.num_customers
    sol.encode(list(range(1, n + 1)), [1] * n)
    sol.decode()

    f1, f2 = obj_manager.evaluate_solution(sol)
    print(f"解的目标值: f1={f1:.2f}, f2={f2:.2f}")

    # 测试支配关系
    print(f"\n支配关系测试:")
    print(f"(100, 50) 支配 (120, 60)? {obj_manager.dominates((100, 50), (120, 60))}")
    print(f"(120, 60) 支配 (100, 50)? {obj_manager.dominates((120, 60), (100, 50))}")
    print(f"(100, 60) 支配 (120, 50)? {obj_manager.dominates((100, 60), (120, 50))}")  # 不可比较
