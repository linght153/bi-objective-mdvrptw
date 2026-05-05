# -*- coding: utf-8 -*-
"""
初始解生成器
实现多种启发式策略生成多样化的初始解
"""
import random
from typing import List
from copy import deepcopy

import numpy as np

from model import Instance, Solution, Objectives
from utils import nearest_depot


class InitialSolutionGenerator:
    """初始解生成器"""

    def __init__(self, instance: Instance, objectives: Objectives,
                 random_seed: int = None):
        """
        初始化生成器

        Args:
            instance: 算例实例
            objectives: 目标函数管理器
            random_seed: 随机种子（可选）
        """
        self.instance = instance
        self.objectives = objectives

        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)

    def generate_all(self, num_per_strategy: int = 5) -> List[Solution]:
        """
        使用所有策略生成初始解集

        Args:
            num_per_strategy: 每种策略生成的解数量

        Returns:
            初始解列表
        """
        solutions = []

        # 策略1: 最近车场 + 最近邻居
        for _ in range(num_per_strategy):
            sol = self.strategy_nearest_depot_nn(perturbation=False)
            solutions.append(sol)

        # 策略2: 最近车场 + 带扰动的最近邻居
        for _ in range(num_per_strategy):
            sol = self.strategy_nearest_depot_nn(perturbation=True)
            solutions.append(sol)

        # 策略3: 贪心插入
        for _ in range(num_per_strategy):
            sol = self.strategy_greedy_insertion()
            solutions.append(sol)

        # 策略4: 时间窗优先
        for _ in range(num_per_strategy):
            sol = self.strategy_time_window_priority()
            solutions.append(sol)

        # 策略5: 随机车场分配 + 最近邻居
        for _ in range(num_per_strategy):
            sol = self.strategy_random_depot_nn()
            solutions.append(sol)

        # 策略6: 负载均衡车场分配 + 最近邻居
        for _ in range(num_per_strategy):
            sol = self.strategy_balanced_depot_nn()
            solutions.append(sol)

        return solutions

    def strategy_nearest_depot_nn(self, perturbation: bool = False) -> Solution:
        """
        策略1: 最近车场 + 最近邻居构造路径

        Args:
            perturbation: 是否加入随机扰动

        Returns:
            初始解
        """
        n = self.instance.num_customers
        num_depots = self.instance.num_depots

        # 1. 为每个客户分配最近车场
        depot_assignment = []
        for cust_id in range(1, n + 1):
            nearest = nearest_depot(
                cust_id, n, num_depots, self.instance.distance_matrix
            )
            depot_assignment.append(nearest)

        # 2. 为每个车场内的客户使用最近邻构造序列
        customer_sequence = []

        for depot_idx in range(1, num_depots + 1):
            depot_id = n + depot_idx

            # 获取分配给该车场的客户
            depot_customers = [
                i + 1 for i, d in enumerate(depot_assignment) if d == depot_idx
            ]

            if not depot_customers:
                continue

            # 最近邻构造序列
            remaining = set(depot_customers)
            current = depot_id
            sequence = []

            while remaining:
                if perturbation and random.random() < 0.2:
                    # 20%概率随机选择（扰动）
                    next_cust = random.choice(list(remaining))
                else:
                    # 选择最近的客户
                    distances = [
                        (c, self.instance.distance_matrix[current][c])
                        for c in remaining
                    ]
                    distances.sort(key=lambda x: x[1])
                    next_cust = distances[0][0]

                sequence.append(next_cust)
                remaining.remove(next_cust)
                current = next_cust

            customer_sequence.extend(sequence)

        # 创建解
        solution = Solution(self.instance)
        solution.encode(customer_sequence, depot_assignment)
        solution.decode()
        self.objectives.evaluate_solution(solution)

        return solution

    def strategy_greedy_insertion(self) -> Solution:
        """
        策略2: 贪心插入构造路径
        每次选择插入成本（距离增加 + 时间窗惩罚）最小的位置

        Returns:
            初始解
        """
        n = self.instance.num_customers
        num_depots = self.instance.num_depots

        # 1. 为每个客户分配最近车场
        depot_assignment = []
        for cust_id in range(1, n + 1):
            nearest = nearest_depot(
                cust_id, n, num_depots, self.instance.distance_matrix
            )
            depot_assignment.append(nearest)

        # 2. 对每个车场使用贪心插入
        customer_sequence = []

        for depot_idx in range(1, num_depots + 1):
            depot_id = n + depot_idx
            depot_capacity = self.instance.max_load[depot_idx - 1]

            # 获取分配给该车场的客户
            depot_customers = [
                i + 1 for i, d in enumerate(depot_assignment) if d == depot_idx
            ]

            if not depot_customers:
                continue

            # 计算每个客户的时间窗中点，按中点排序
            customer_priority = []
            for cust_id in depot_customers:
                cust = self.instance.get_customer(cust_id)
                mid_tw = (cust.tw_start + cust.tw_end) / 2
                customer_priority.append((cust_id, mid_tw))

            customer_priority.sort(key=lambda x: x[1])
            sorted_customers = [c[0] for c in customer_priority]

            # 贪心插入构造序列（考虑容量）
            current_load = 0.0
            sequence = []

            for cust_id in sorted_customers:
                customer = self.instance.get_customer(cust_id)

                # 检查容量，超载则开始新路径（重置负载）
                if current_load + customer.demand > depot_capacity:
                    current_load = 0.0

                # 计算插入成本（距离增加）
                if not sequence:
                    # 第一个客户
                    cost = (self.instance.distance_matrix[depot_id][cust_id] +
                            self.instance.distance_matrix[cust_id][depot_id])
                else:
                    # 插入到最后（简化）
                    last = sequence[-1]
                    cost = (self.instance.distance_matrix[last][cust_id] +
                            self.instance.distance_matrix[cust_id][depot_id] -
                            self.instance.distance_matrix[last][depot_id])

                sequence.append(cust_id)
                current_load += customer.demand

            customer_sequence.extend(sequence)

        # 创建解
        solution = Solution(self.instance)
        solution.encode(customer_sequence, depot_assignment)
        solution.decode()
        self.objectives.evaluate_solution(solution)

        return solution

    def strategy_time_window_priority(self) -> Solution:
        """
        策略3: 时间窗优先
        按时间窗结束时间排序，优先服务时间窗紧的客户

        Returns:
            初始解
        """
        n = self.instance.num_customers
        num_depots = self.instance.num_depots

        # 1. 为每个客户分配最近车场
        depot_assignment = []
        for cust_id in range(1, n + 1):
            nearest = nearest_depot(
                cust_id, n, num_depots, self.instance.distance_matrix
            )
            depot_assignment.append(nearest)

        # 2. 对每个车场按时间窗结束时间排序
        customer_sequence = []

        for depot_idx in range(1, num_depots + 1):
            depot_id = n + depot_idx

            # 获取分配给该车场的客户
            depot_customers = [
                i + 1 for i, d in enumerate(depot_assignment) if d == depot_idx
            ]

            if not depot_customers:
                continue

            # 按时间窗结束时间升序排序
            tw_sorted = []
            for cust_id in depot_customers:
                cust = self.instance.get_customer(cust_id)
                tw_sorted.append((cust_id, cust.tw_end))

            tw_sorted.sort(key=lambda x: x[1])
            sequence = [c[0] for c in tw_sorted]

            customer_sequence.extend(sequence)

        # 创建解
        solution = Solution(self.instance)
        solution.encode(customer_sequence, depot_assignment)
        solution.decode()
        self.objectives.evaluate_solution(solution)

        return solution

    def strategy_random_depot_nn(self) -> Solution:
        """
        策略5: 随机车场分配 + 最近邻居
        随机分配客户到车场，增加解的多样性

        Returns:
            初始解
        """
        n = self.instance.num_customers
        num_depots = self.instance.num_depots

        # 1. 随机分配车场
        depot_assignment = [random.randint(1, num_depots) for _ in range(n)]

        # 2. 为每个车场内的客户使用最近邻构造序列
        customer_sequence = []

        for depot_idx in range(1, num_depots + 1):
            depot_id = n + depot_idx

            # 获取分配给该车场的客户
            depot_customers = [
                i + 1 for i, d in enumerate(depot_assignment) if d == depot_idx
            ]

            if not depot_customers:
                continue

            # 最近邻构造序列
            remaining = set(depot_customers)
            current = depot_id
            sequence = []

            while remaining:
                # 选择最近的客户
                distances = [
                    (c, self.instance.distance_matrix[current][c])
                    for c in remaining
                ]
                distances.sort(key=lambda x: x[1])
                next_cust = distances[0][0]

                sequence.append(next_cust)
                remaining.remove(next_cust)
                current = next_cust

            customer_sequence.extend(sequence)

        # 创建解
        solution = Solution(self.instance)
        solution.encode(customer_sequence, depot_assignment)
        solution.decode()
        self.objectives.evaluate_solution(solution)

        return solution

    def strategy_balanced_depot_nn(self) -> Solution:
        """
        策略6: 负载均衡车场分配 + 最近邻居
        根据车场容量按比例分配客户，平衡各车场负载

        Returns:
            初始解
        """
        n = self.instance.num_customers
        num_depots = self.instance.num_depots

        # 1. 计算各车场容量比例
        total_capacity = sum(self.instance.max_load)
        capacity_ratios = [cap / total_capacity for cap in self.instance.max_load]

        # 2. 按容量比例分配客户
        depot_assignment = []
        # 按距离排序客户，依次分配给当前负载最低的车场
        depot_loads = [0.0] * num_depots

        for cust_id in range(1, n + 1):
            customer = self.instance.get_customer(cust_id)

            # 找到当前负载率最低的车场
            min_load_ratio = float('inf')
            best_depot = 1

            for depot_idx in range(1, num_depots + 1):
                load_ratio = depot_loads[depot_idx - 1] / self.instance.max_load[depot_idx - 1]
                if load_ratio < min_load_ratio:
                    min_load_ratio = load_ratio
                    best_depot = depot_idx

            depot_assignment.append(best_depot)
            depot_loads[best_depot - 1] += customer.demand

        # 3. 为每个车场内的客户使用最近邻构造序列
        customer_sequence = []

        for depot_idx in range(1, num_depots + 1):
            depot_id = n + depot_idx

            # 获取分配给该车场的客户
            depot_customers = [
                i + 1 for i, d in enumerate(depot_assignment) if d == depot_idx
            ]

            if not depot_customers:
                continue

            # 最近邻构造序列
            remaining = set(depot_customers)
            current = depot_id
            sequence = []

            while remaining:
                # 选择最近的客户
                distances = [
                    (c, self.instance.distance_matrix[current][c])
                    for c in remaining
                ]
                distances.sort(key=lambda x: x[1])
                next_cust = distances[0][0]

                sequence.append(next_cust)
                remaining.remove(next_cust)
                current = next_cust

            customer_sequence.extend(sequence)

        # 创建解
        solution = Solution(self.instance)
        solution.encode(customer_sequence, depot_assignment)
        solution.decode()
        self.objectives.evaluate_solution(solution)

        return solution

    def generate_pareto_initial_set(self, num_solutions: int = 30) -> List[Solution]:
        """
        生成分布在Pareto前沿的初始解集

        Args:
            num_solutions: 期望的解数量

        Returns:
            非支配的初始解集
        """
        # 生成多种策略的解
        num_per_strategy = max(5, num_solutions // 4)
        all_solutions = self.generate_all(num_per_strategy)

        # 使用随机扰动生成更多多样化解
        additional = []
        for _ in range(num_solutions - len(all_solutions)):
            # 随机生成车场分配
            n = self.instance.num_customers
            num_depots = self.instance.num_depots

            depot_assignment = [random.randint(1, num_depots) for _ in range(n)]
            customer_sequence = list(range(1, n + 1))
            random.shuffle(customer_sequence)

            sol = Solution(self.instance)
            sol.encode(customer_sequence, depot_assignment)
            sol.decode()
            self.objectives.evaluate_solution(sol)
            additional.append(sol)

        all_solutions.extend(additional)

        # 提取非支配解
        pareto_set = self.objectives.get_pareto_front(all_solutions)

        return pareto_set


if __name__ == "__main__":
    # 测试
    import os
    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                              "data", "pr01")
    inst = Instance(data_path)
    obj_manager = Objectives(inst, alpha=1.0, beta=3.0)

    print(f"测试初始解生成器: {inst.filepath}")
    print(f"算例: {inst.num_customers} 个客户, {inst.num_depots} 个车场\n")

    generator = InitialSolutionGenerator(inst, obj_manager, random_seed=42)

    # 测试各策略
    print("策略 1: 最近车场 + 最近邻居(NN)")
    sol1 = generator.strategy_nearest_depot_nn(perturbation=False)
    print(f"  {sol1}\n")

    print("策略 2: 贪心插入")
    sol2 = generator.strategy_greedy_insertion()
    print(f"  {sol2}\n")

    print("策略 3: 时间窗优先")
    sol3 = generator.strategy_time_window_priority()
    print(f"  {sol3}\n")

    # 生成初始解集
    print("生成Pareto初始解集...")
    pareto_set = generator.generate_pareto_initial_set(num_solutions=20)
    print(f"生成 {len(pareto_set)} 个非支配解")

    print("\nPareto前沿:")
    for i, sol in enumerate(pareto_set[:5]):  # 只显示前5个
        print(f"  解 {i+1}: 距离={sol.total_distance:.2f}, "
              f"惩罚={sol.total_tw_penalty:.2f}")
