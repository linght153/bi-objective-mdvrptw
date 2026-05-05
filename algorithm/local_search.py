# -*- coding: utf-8 -*-
"""
局部搜索算子模块
实现 2-opt、or-opt、relocate、swap 等邻域搜索
用于提升 NSGA-II 解的质量
"""
import random
from typing import List, Tuple, Optional
from copy import deepcopy

from model import Instance, Solution, Route, Objectives


class LocalSearchOperator:
    """局部搜索算子基类"""

    def __init__(self, instance: Instance, objectives: Objectives):
        self.instance = instance
        self.objectives = objectives

    def _calculate_route_cost(self, route: Route) -> Tuple[float, float]:
        """计算路径的距离和时间窗惩罚"""
        distance = 0.0
        prev_node = route.depot_id
        for cust_id in route.customers:
            distance += self.instance.get_distance(prev_node, cust_id)
            prev_node = cust_id
        distance += self.instance.get_distance(prev_node, route.depot_id)

        penalty = self.objectives.calculate_route_time_window_penalty(route)
        return distance, penalty

    def _build_route_from_customers(self, depot_id: int,
                                     customers: List[int]) -> Route:
        """从客户列表构建新路径并计算目标值"""
        route = Route(depot_id=depot_id, customers=customers)
        # 计算载重
        route.total_load = sum(
            self.instance.get_customer(c).demand for c in customers
        )
        # 计算距离
        prev_node = depot_id
        for cust_id in customers:
            route.total_distance += self.instance.get_distance(prev_node, cust_id)
            prev_node = cust_id
        route.total_distance += self.instance.get_distance(prev_node, depot_id)
        # 计算时间窗惩罚
        route.tw_penalty = self.objectives.calculate_route_time_window_penalty(route)
        return route


class TwoOpt(LocalSearchOperator):
    """
    2-opt 算子：路径内反转一段子路径
    适用于单条路径的局部优化
    """

    def improve_route(self, route: Route) -> Tuple[Route, bool]:
        """
        对单条路径尝试 2-opt 改进

        Args:
            route: 待改进的路径

        Returns:
            (改进后的路径, 是否有改进)
        """
        customers = route.customers
        n = len(customers)
        if n < 2:
            return route, False

        best_cost = route.total_distance + route.tw_penalty
        best_customers = customers.copy()
        improved = False

        for i in range(n - 1):
            for j in range(i + 1, n):
                # 反转 i 到 j 之间的子路径
                new_customers = customers[:i] + customers[i:j+1][::-1] + customers[j+1:]

                # 构建新路径并计算成本
                new_route = self._build_route_from_customers(route.depot_id, new_customers)
                new_cost = new_route.total_distance + new_route.tw_penalty

                # 检查容量约束
                if new_route.total_load > self.instance.max_load[route.depot_id - self.instance.num_customers - 1]:
                    continue

                if new_cost < best_cost - 1e-6:
                    best_cost = new_cost
                    best_customers = new_customers
                    improved = True

        if improved:
            new_route = self._build_route_from_customers(route.depot_id, best_customers)
            return new_route, True
        return route, False


class OrOpt(LocalSearchOperator):
    """
    Or-opt 算子：将一段连续客户（1-3个）移动到另一个位置
    适用于单条路径的局部优化
    """

    def improve_route(self, route: Route,
                      segment_sizes: List[int] = None) -> Tuple[Route, bool]:
        """
        对单条路径尝试 or-opt 改进

        Args:
            route: 待改进的路径
            segment_sizes: 尝试的段长度列表，默认 [1, 2, 3]

        Returns:
            (改进后的路径, 是否有改进)
        """
        if segment_sizes is None:
            segment_sizes = [1, 2, 3]

        customers = route.customers
        n = len(customers)
        if n < 2:
            return route, False

        best_cost = route.total_distance + route.tw_penalty
        best_customers = customers.copy()
        improved = False

        for seg_size in segment_sizes:
            if seg_size > n:
                continue

            for i in range(n - seg_size + 1):
                # 提取段
                segment = customers[i:i + seg_size]
                remaining = customers[:i] + customers[i + seg_size:]

                # 尝试插入到每个位置
                for j in range(len(remaining) + 1):
                    new_customers = remaining[:j] + segment + remaining[j:]

                    # 跳过与原位置相同的情况
                    if new_customers == customers:
                        continue

                    # 构建新路径并计算成本
                    new_route = self._build_route_from_customers(route.depot_id, new_customers)
                    new_cost = new_route.total_distance + new_route.tw_penalty

                    # 检查容量约束
                    if new_route.total_load > self.instance.max_load[route.depot_id - self.instance.num_customers - 1]:
                        continue

                    if new_cost < best_cost - 1e-6:
                        best_cost = new_cost
                        best_customers = new_customers
                        improved = True

        if improved:
            new_route = self._build_route_from_customers(route.depot_id, best_customers)
            return new_route, True
        return route, False


class Relocate(LocalSearchOperator):
    """
    Relocate 算子：将一个客户从一条路径移动到另一条路径
    适用于跨路径优化
    """

    def improve_solution(self, solution: Solution) -> Tuple[Solution, bool]:
        """
        尝试在解的路径间 relocate 客户

        Args:
            solution: 待改进的解

        Returns:
            (改进后的解, 是否有改进)
        """
        routes = solution.routes
        if len(routes) < 2:
            return solution, False

        improved = False
        best_solution = solution.copy()

        # 尝试将每个客户从其当前路径移动到其他路径
        for route_idx, route in enumerate(routes):
            if len(route.customers) == 0:
                continue

            for cust_pos, cust_id in enumerate(route.customers):
                customer = self.instance.get_customer(cust_id)

                # 尝试移动到其他路径
                for target_idx, target_route in enumerate(routes):
                    if target_idx == route_idx:
                        continue

                    # 检查目标路径容量
                    depot_idx = target_route.depot_id - self.instance.num_customers
                    capacity = self.instance.max_load[depot_idx - 1]
                    if target_route.total_load + customer.demand > capacity:
                        continue

                    # 尝试插入到目标路径的每个位置
                    for insert_pos in range(len(target_route.customers) + 1):
                        # 创建新的路径配置
                        new_routes = self._relocate_customer(
                            routes, route_idx, cust_pos, target_idx, insert_pos
                        )

                        if new_routes is None:
                            continue

                        # 计算新解的目标值
                        new_solution = self._build_solution_from_routes(solution, new_routes)
                        new_cost = new_solution.total_distance + new_solution.total_tw_penalty
                        old_cost = best_solution.total_distance + best_solution.total_tw_penalty

                        if new_cost < old_cost - 1e-6:
                            best_solution = new_solution
                            improved = True
                            # 重新获取路径列表（因为 Solution 结构可能变化）
                            routes = best_solution.routes
                            break  # 重新开始搜索

                    if improved:
                        break
                if improved:
                    break
            if improved:
                break

        return best_solution, improved

    def _relocate_customer(self, routes: List[Route],
                           source_idx: int, cust_pos: int,
                           target_idx: int, insert_pos: int) -> Optional[List[Route]]:
        """将客户从源路径移动到目标路径"""
        new_routes = []

        for i, route in enumerate(routes):
            if i == source_idx:
                # 源路径：移除客户
                new_customers = route.customers[:cust_pos] + route.customers[cust_pos + 1:]
                if new_customers:  # 路径非空
                    new_route = self._build_route_from_customers(route.depot_id, new_customers)
                    new_routes.append(new_route)
            elif i == target_idx:
                # 目标路径：插入客户
                new_customers = route.customers[:insert_pos] + \
                                [routes[source_idx].customers[cust_pos]] + \
                                route.customers[insert_pos:]
                new_route = self._build_route_from_customers(route.depot_id, new_customers)
                new_routes.append(new_route)
            else:
                new_routes.append(route)

        return new_routes

    def _build_solution_from_routes(self, original_solution: Solution,
                                     routes: List[Route]) -> Solution:
        """从路径列表构建新解"""
        new_solution = Solution(self.instance)

        # 重建客户序列和车场分配
        customer_sequence = []
        depot_assignment = []

        for route in routes:
            depot_idx = route.depot_id - self.instance.num_customers
            for cust_id in route.customers:
                customer_sequence.append(cust_id)
                depot_assignment.append(depot_idx)

        new_solution.encode(customer_sequence, depot_assignment)
        new_solution.decode()
        self.objectives.evaluate_solution(new_solution)

        return new_solution


class Swap(LocalSearchOperator):
    """
    Swap 算子：交换两个客户（可跨路径）
    """

    def improve_solution(self, solution: Solution) -> Tuple[Solution, bool]:
        """
        尝试交换两个客户的位置

        Args:
            solution: 待改进的解

        Returns:
            (改进后的解, 是否有改进)
        """
        routes = solution.routes
        if not routes:
            return solution, False

        improved = False
        best_solution = solution.copy()

        # 收集所有客户及其位置信息
        customer_locations = []
        for route_idx, route in enumerate(routes):
            for cust_pos, cust_id in enumerate(route.customers):
                customer_locations.append((route_idx, cust_pos, cust_id))

        # 尝试交换每对客户
        for i in range(len(customer_locations)):
            for j in range(i + 1, len(customer_locations)):
                route_i, pos_i, cust_i = customer_locations[i]
                route_j, pos_j, cust_j = customer_locations[j]

                # 如果在同一路径的相同位置，跳过
                if route_i == route_j and pos_i == pos_j:
                    continue

                # 创建交换后的新路径配置
                new_routes = self._swap_customers(
                    routes, route_i, pos_i, route_j, pos_j
                )

                if new_routes is None:
                    continue

                # 计算新解的目标值
                new_solution = self._build_solution_from_routes(solution, new_routes)
                new_cost = new_solution.total_distance + new_solution.total_tw_penalty
                old_cost = best_solution.total_distance + best_solution.total_tw_penalty

                if new_cost < old_cost - 1e-6:
                    best_solution = new_solution
                    improved = True
                    routes = best_solution.routes
                    # 重新收集客户位置
                    customer_locations = []
                    for route_idx, route in enumerate(routes):
                        for cust_pos, cust_id in enumerate(route.customers):
                            customer_locations.append((route_idx, cust_pos, cust_id))

        return best_solution, improved

    def _swap_customers(self, routes: List[Route],
                        route_i: int, pos_i: int,
                        route_j: int, pos_j: int) -> Optional[List[Route]]:
        """交换两个客户"""
        new_routes = []

        for idx, route in enumerate(routes):
            if idx == route_i:
                new_customers = route.customers.copy()
                if route_i == route_j:
                    # 同一路径内交换
                    new_customers[pos_i], new_customers[pos_j] = \
                        new_customers[pos_j], new_customers[pos_i]
                else:
                    # 跨路径交换
                    new_customers[pos_i] = routes[route_j].customers[pos_j]

                    # 检查容量
                    customer = self.instance.get_customer(routes[route_j].customers[pos_j])
                    depot_idx = route.depot_id - self.instance.num_customers
                    capacity = self.instance.max_load[depot_idx - 1]
                    old_demand = self.instance.get_customer(route.customers[pos_i]).demand
                    if route.total_load - old_demand + customer.demand > capacity:
                        return None

                new_route = self._build_route_from_customers(route.depot_id, new_customers)
                new_routes.append(new_route)

            elif idx == route_j and route_i != route_j:
                new_customers = route.customers.copy()
                new_customers[pos_j] = routes[route_i].customers[pos_i]

                # 检查容量
                customer = self.instance.get_customer(routes[route_i].customers[pos_i])
                depot_idx = route.depot_id - self.instance.num_customers
                capacity = self.instance.max_load[depot_idx - 1]
                old_demand = self.instance.get_customer(route.customers[pos_j]).demand
                if route.total_load - old_demand + customer.demand > capacity:
                    return None

                new_route = self._build_route_from_customers(route.depot_id, new_customers)
                new_routes.append(new_route)
            else:
                new_routes.append(route)

        return new_routes

    def _build_solution_from_routes(self, original_solution: Solution,
                                     routes: List[Route]) -> Solution:
        """从路径列表构建新解"""
        new_solution = Solution(self.instance)

        customer_sequence = []
        depot_assignment = []

        for route in routes:
            depot_idx = route.depot_id - self.instance.num_customers
            for cust_id in route.customers:
                customer_sequence.append(cust_id)
                depot_assignment.append(depot_idx)

        new_solution.encode(customer_sequence, depot_assignment)
        new_solution.decode()
        self.objectives.evaluate_solution(new_solution)

        return new_solution


class LocalSearch:
    """
    局部搜索管理器
    整合多种局部搜索算子，提供统一接口
    """

    def __init__(self, instance: Instance, objectives: Objectives,
                 max_iterations: int = 10):
        """
        初始化局部搜索管理器

        Args:
            instance: 算例实例
            objectives: 目标函数管理器
            max_iterations: 最大迭代次数
        """
        self.instance = instance
        self.objectives = objectives
        self.max_iterations = max_iterations

        # 初始化各算子
        self.two_opt = TwoOpt(instance, objectives)
        self.or_opt = OrOpt(instance, objectives)
        self.relocate = Relocate(instance, objectives)
        self.swap = Swap(instance, objectives)

    def improve_solution(self, solution: Solution) -> Solution:
        """
        对解进行局部搜索改进

        Args:
            solution: 待改进的解

        Returns:
            改进后的解
        """
        current = solution.copy()
        best_cost = current.total_distance + current.total_tw_penalty

        for iteration in range(self.max_iterations):
            improved = False

            # 1. 路径内 2-opt 改进
            for i, route in enumerate(current.routes):
                new_route, route_improved = self.two_opt.improve_route(route)
                if route_improved:
                    current.routes[i] = new_route
                    improved = True

            # 2. 路径内 or-opt 改进
            for i, route in enumerate(current.routes):
                new_route, route_improved = self.or_opt.improve_route(route)
                if route_improved:
                    current.routes[i] = new_route
                    improved = True

            # 3. 跨路径 relocate 改进
            current, relocate_improved = self.relocate.improve_solution(current)
            if relocate_improved:
                improved = True

            # 4. 跨路径 swap 改进
            current, swap_improved = self.swap.improve_solution(current)
            if swap_improved:
                improved = True

            # 重新评估解的目标值
            self.objectives.evaluate_solution(current)
            new_cost = current.total_distance + current.total_tw_penalty

            # 检查是否有改进
            if new_cost < best_cost - 1e-6:
                best_cost = new_cost
            elif not improved:
                break  # 没有改进，提前终止

        return current

    def improve_population(self, population: List[Solution],
                           improve_ratio: float = 0.3) -> List[Solution]:
        """
        对种群中的部分解进行局部搜索改进

        Args:
            population: 解列表
            improve_ratio: 改进比例（0-1）

        Returns:
            改进后的解列表
        """
        improved_population = []
        num_to_improve = max(1, int(len(population) * improve_ratio))

        # 选择要改进的解（优先选择 Pareto 前沿的解）
        solutions_to_improve = population[:num_to_improve]

        for i, sol in enumerate(population):
            if i < num_to_improve:
                improved_sol = self.improve_solution(sol)
                improved_population.append(improved_sol)
            else:
                improved_population.append(sol)

        return improved_population


def apply_local_search(solution: Solution, instance: Instance,
                       objectives: Objectives,
                       max_iterations: int = 5) -> Solution:
    """
    便捷函数：对单个解应用局部搜索

    Args:
        solution: 待改进的解
        instance: 算例实例
        objectives: 目标函数管理器
        max_iterations: 最大迭代次数

    Returns:
        改进后的解
    """
    ls = LocalSearch(instance, objectives, max_iterations)
    return ls.improve_solution(solution)


if __name__ == "__main__":
    import os

    # 测试
    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "pr01")
    from model import Instance, Objectives
    from algorithm import InitialSolutionGenerator

    inst = Instance(data_path)
    obj = Objectives(inst, alpha=1.0, beta=3.0)

    print("测试局部搜索算子")
    print("=" * 60)

    # 生成初始解
    generator = InitialSolutionGenerator(inst, obj, random_seed=42)
    solutions = generator.generate_all(num_per_strategy=2)
    sol = solutions[0]

    print(f"\n初始解: 距离={sol.total_distance:.2f}, 惩罚={sol.total_tw_penalty:.2f}")
    print(f"路径数: {len(sol.routes)}")

    # 应用局部搜索
    ls = LocalSearch(inst, obj, max_iterations=5)
    improved_sol = ls.improve_solution(sol)

    print(f"\n改进后: 距离={improved_sol.total_distance:.2f}, 惩罚={improved_sol.total_tw_penalty:.2f}")
    print(f"路径数: {len(improved_sol.routes)}")

    improvement = (sol.total_distance + sol.total_tw_penalty) - \
                  (improved_sol.total_distance + improved_sol.total_tw_penalty)
    print(f"\n总成本改进: {improvement:.2f}")
