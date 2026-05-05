# -*- coding: utf-8 -*-
"""
NSGA-II 求解器主类
整合所有组件，提供高层接口
"""
from typing import List
from model import Instance, Solution, Objectives
from utils import DeduplicationSet, remove_duplicates
from .nsga2_core import (
    fast_non_dominated_sort,
    calculate_crowding_distance,
    tournament_selection,
    environmental_selection
)
from .genetic_operators import create_offspring
from .local_search import LocalSearch
from .adaptive_params import AdaptiveParams


class NSGA2Solver:
    """NSGA-II求解器"""

    def __init__(self, instance: Instance, objectives: Objectives,
                 pop_size: int = 100,
                 max_generations: int = 200,
                 crossover_prob: float = 0.9,
                 mutation_prob: float = 0.1,
                 use_local_search: bool = True,
                 local_search_freq: int = 10,
                 local_search_ratio: float = 0.2,
                 use_adaptive_params: bool = True,
                 adaptive_strategy: str = 'cosine',
                 truncation_strategy: str = 'hybrid',
                 early_stop_generations: int = 0,
                 early_stop_tolerance: float = 1e-4):
        """
        初始化NSGA-II求解器

        Args:
            instance: 算例实例
            objectives: 目标函数管理器
            pop_size: 种群大小
            max_generations: 最大迭代代数
            crossover_prob: 交叉概率（初始值，自适应时会动态调整）
            mutation_prob: 变异概率（初始值，自适应时会动态调整）
            use_local_search: 是否启用局部搜索
            local_search_freq: 局部搜索频率（每N代执行一次）
            local_search_ratio: 局部搜索比例（对种群中多少比例的解进行改进）
            use_adaptive_params: 是否启用自适应参数
            adaptive_strategy: 自适应策略 ('linear', 'cosine', 'adaptive')
            truncation_strategy: 拥挤度裁剪策略 ('crowding', 'diversity', 'hybrid')
            early_stop_generations: 早停代数（0表示禁用）
            early_stop_tolerance: 早停容忍度
        """
        self.instance = instance
        self.objectives = objectives
        self.pop_size = pop_size
        self.max_gen = max_generations
        self.cx_prob = crossover_prob
        self.mut_prob = mutation_prob

        # 局部搜索配置
        self.use_local_search = use_local_search
        self.local_search_freq = local_search_freq
        self.local_search_ratio = local_search_ratio
        self.local_search = LocalSearch(instance, objectives) if use_local_search else None

        # 自适应参数配置
        self.use_adaptive_params = use_adaptive_params
        self.adaptive_params = AdaptiveParams(
            cx_prob_init=crossover_prob,
            cx_prob_final=max(0.5, crossover_prob - 0.3),
            mut_prob_init=mutation_prob,
            mut_prob_final=min(0.4, mutation_prob + 0.2),
            adaptation_strategy=adaptive_strategy
        ) if use_adaptive_params else None

        # 裁剪策略
        self.truncation_strategy = truncation_strategy

        # 早停配置
        self.early_stop_generations = early_stop_generations
        self.early_stop_tolerance = early_stop_tolerance

        self.history = []  # 每代的帕累托前沿记录

    def initialize(self, initial_solutions: List[Solution] = None) -> List[Solution]:
        """
        初始化种群

        Args:
            initial_solutions: 可选的初始解列表

        Returns:
            初始种群
        """
        if initial_solutions and len(initial_solutions) >= self.pop_size:
            return initial_solutions[:self.pop_size]

        # 否则使用初始解生成器
        from .initial_solution import InitialSolutionGenerator
        generator = InitialSolutionGenerator(self.instance, self.objectives)
        solutions = generator.generate_all(num_per_strategy=self.pop_size // 4 + 1)

        # 评估并去重
        for sol in solutions:
            if not sol.routes:  # 如果未解码
                sol.decode()
            self.objectives.evaluate_solution(sol)

        # 使用DeduplicationSet进行哈希表去重
        dedup_set = DeduplicationSet()
        dedup_set.add_many(solutions)
        print(f"  初始解: {len(solutions)}个，去重后: {len(dedup_set)}个")

        # 如果解数量不足，通过随机扰动补充
        import random
        max_attempts = self.pop_size * 10  # 最大尝试次数
        attempts = 0

        while len(dedup_set) < self.pop_size and attempts < max_attempts:
            # 随机复制一个现有解并进行变异
            base_sol = random.choice(dedup_set.get_solutions()).copy()

            # 随机变异
            from .genetic_operators import swap_mutation, depot_reassignment_mutation
            swap_mutation(base_sol, prob=0.3)
            depot_reassignment_mutation(base_sol, self.instance, prob=0.3)
            base_sol.decode()
            self.objectives.evaluate_solution(base_sol)

            # 使用DeduplicationSet的O(1)查找添加
            added = dedup_set.add(base_sol)
            attempts += 1

        if len(dedup_set) < self.pop_size:
            print(f"  警告: 无法在{max_attempts}次尝试内填充到{self.pop_size}个解，"
                  f"当前只有{len(dedup_set)}个")

        return dedup_set.get_solutions()[:self.pop_size]

    def evaluate_population(self, population: List[Solution]):
        """
        评估种群

        Args:
            population: 种群列表
        """
        for sol in population:
            self.objectives.evaluate_solution(sol)

    def evolve(self, initial_pop: List[Solution] = None) -> List[Solution]:
        """
        NSGA-II主循环

        Args:
            initial_pop: 可选的初始种群

        Returns:
            最终的帕累托前沿
        """
        # 初始化
        if initial_pop is None:
            Pt = self.initialize()
        else:
            # 确保传入的初始种群已解码和评估
            for sol in initial_pop:
                if not sol.routes:
                    sol.decode()
            self.evaluate_population(initial_pop)
            Pt = initial_pop
        self.evaluate_population(Pt)

        print(f"\nNSGA-II 开始优化")
        print(f"  种群大小: {self.pop_size}")
        print(f"  最大代数: {self.max_gen}")
        print(f"  初始种群: {len(Pt)} 个解")
        if self.use_adaptive_params:
            print(f"  自适应参数: {self.adaptive_params.strategy}")
        print(f"  裁剪策略: {self.truncation_strategy}")
        if self.early_stop_generations > 0:
            print(f"  早停代数: {self.early_stop_generations}")

        # 早停相关变量
        stagnation_counter = 0
        best_ever_distance = float('inf')
        best_ever_penalty = float('inf')

        for gen in range(self.max_gen):
            # 0. 获取当前代的参数（自适应或固定）
            if self.use_adaptive_params:
                best_dist = min((s.total_distance for s in Pt), default=0)
                best_penalty = min((s.total_tw_penalty for s in Pt), default=0)
                cx_prob, mut_prob = self.adaptive_params.get_params(
                    gen, self.max_gen, best_dist, best_penalty
                )
            else:
                cx_prob, mut_prob = self.cx_prob, self.mut_prob

            # 计算当前种群的目标范围（用于全局归一化）
            f1_values = [s.total_distance for s in Pt]
            f2_values = [s.total_tw_penalty for s in Pt]
            f1_range = (min(f1_values), max(f1_values))
            f2_range = (min(f2_values), max(f2_values))

            # 1. 非支配排序 + 拥挤度（使用全局归一化）
            fronts = fast_non_dominated_sort(Pt)
            for front in fronts:
                calculate_crowding_distance(front, f1_range, f2_range)

            # 2. 选择 + 交叉 + 变异 -> 子代Qt
            parents = tournament_selection(Pt)
            Qt = create_offspring(parents, self.instance, cx_prob, mut_prob)
            self.evaluate_population(Qt)

            # 3. 合并 Rt = Pt ∪ Qt，去重（使用统一的去重函数）
            Rt = remove_duplicates(Pt + Qt)

            # 4. 计算合并后种群的全局范围，用于拥挤度计算
            f1_values = [s.total_distance for s in Rt]
            f2_values = [s.total_tw_penalty for s in Rt]
            f1_range = (min(f1_values), max(f1_values))
            f2_range = (min(f2_values), max(f2_values))

            # 重新排序和计算拥挤度（使用全局归一化）
            fronts = fast_non_dominated_sort(Rt)
            for front in fronts:
                calculate_crowding_distance(front, f1_range, f2_range)

            # 5. 环境选择 -> 下一代（使用配置的裁剪策略）
            Pt = environmental_selection(fronts, self.pop_size,
                                         enable_truncation=True,
                                         pop_size=self.pop_size)

            # 6. 局部搜索改进（定期执行）
            if self.use_local_search and gen % self.local_search_freq == 0 and gen > 0:
                # 对 Pareto 前沿的解进行局部搜索
                first_front = fast_non_dominated_sort(Pt)[0] if Pt else []
                if first_front:
                    num_to_improve = max(1, int(len(first_front) * self.local_search_ratio))
                    solutions_to_improve = first_front[:num_to_improve]

                    for sol in solutions_to_improve:
                        improved = self.local_search.improve_solution(sol)
                        # 如果改进成功，替换原解
                        if improved.total_distance + improved.total_tw_penalty < \
                           sol.total_distance + sol.total_tw_penalty - 1e-6:
                            idx = Pt.index(sol)
                            Pt[idx] = improved

                    # 重新评估种群
                    self.evaluate_population(Pt)

            # 记录进度
            if gen % 10 == 0 or gen == self.max_gen - 1:
                # 为了显示截断后的实际Pareto大小，重新排序
                record_fronts = fast_non_dominated_sort(Pt)
                first_front = record_fronts[0] if record_fronts else []

                # 计算统计信息
                best_dist = min((s.total_distance for s in Pt), default=0)
                best_penalty = min((s.total_tw_penalty for s in Pt), default=0)

                self.history.append({
                    'generation': gen,
                    'pareto_size': len(first_front),
                    'best_distance': best_dist,
                    'best_penalty': best_penalty,
                    'cx_prob': cx_prob,
                    'mut_prob': mut_prob
                })

                # 构建日志信息
                log_msg = (f"  Gen {gen:3d}: Pareto={len(first_front):2d}, "
                          f"BestDist={best_dist:.2f}, BestPenalty={best_penalty:.2f}")
                if self.use_adaptive_params:
                    log_msg += f", Cx={cx_prob:.3f}, Mut={mut_prob:.3f}"
                print(log_msg)

                # 早停判断
                if self.early_stop_generations > 0:
                    improved = (best_dist < best_ever_distance - self.early_stop_tolerance or
                               best_penalty < best_ever_penalty - self.early_stop_tolerance)

                    if improved:
                        stagnation_counter = 0
                        best_ever_distance = min(best_ever_distance, best_dist)
                        best_ever_penalty = min(best_ever_penalty, best_penalty)
                    else:
                        stagnation_counter += 10  # 因为每10代检查一次

                    if stagnation_counter >= self.early_stop_generations:
                        print(f"\n  早停: 连续 {stagnation_counter} 代无改进")
                        break

        # 返回最终帕累托前沿
        final_fronts = fast_non_dominated_sort(Pt)
        pareto_front = final_fronts[0] if final_fronts else Pt

        # 按距离排序
        pareto_front.sort(key=lambda s: s.total_distance)

        print(f"\n优化完成！")
        print(f"  最终Pareto前沿大小: {len(pareto_front)}")

        return pareto_front

    def get_history(self) -> List[dict]:
        """获取优化历史"""
        return self.history
