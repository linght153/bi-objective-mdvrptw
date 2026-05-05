# -*- coding: utf-8 -*-
"""
自适应参数调整模块
根据种群进化状态动态调整交叉率和变异率
"""
from typing import Tuple
import math


class AdaptiveParams:
    """
    自适应参数管理器

    策略：
    - 早期：高交叉率、低变异率 → 强化探索
    - 中期：逐渐降低交叉率、提高变异率 → 平衡探索与开发
    - 后期：低交叉率、高变异率 → 强化开发，跳出局部最优
    """

    def __init__(self,
                 cx_prob_init: float = 0.95,
                 cx_prob_final: float = 0.6,
                 mut_prob_init: float = 0.05,
                 mut_prob_final: float = 0.3,
                 adaptation_strategy: str = 'cosine'):
        """
        初始化自适应参数管理器

        Args:
            cx_prob_init: 初始交叉率
            cx_prob_final: 最终交叉率
            mut_prob_init: 初始变异率
            mut_prob_final: 最终变异率
            adaptation_strategy: 适应策略 ('linear', 'cosine', 'adaptive')
        """
        self.cx_prob_init = cx_prob_init
        self.cx_prob_final = cx_prob_final
        self.mut_prob_init = mut_prob_init
        self.mut_prob_final = mut_prob_final
        self.strategy = adaptation_strategy

        # 自适应策略相关状态
        self.stagnation_counter = 0
        self.last_best_distance = float('inf')
        self.last_best_penalty = float('inf')

    def get_params(self, generation: int, max_generations: int,
                   best_distance: float = None,
                   best_penalty: float = None) -> Tuple[float, float]:
        """
        获取当前代数的参数值

        Args:
            generation: 当前代数
            max_generations: 最大代数
            best_distance: 当前最佳距离（用于自适应策略）
            best_penalty: 当前最佳惩罚（用于自适应策略）

        Returns:
            (交叉率, 变异率)
        """
        if self.strategy == 'linear':
            return self._linear_schedule(generation, max_generations)
        elif self.strategy == 'cosine':
            return self._cosine_schedule(generation, max_generations)
        elif self.strategy == 'adaptive':
            return self._adaptive_schedule(generation, max_generations,
                                          best_distance, best_penalty)
        else:
            return self._cosine_schedule(generation, max_generations)

    def _linear_schedule(self, gen: int, max_gen: int) -> Tuple[float, float]:
        """线性衰减/增长"""
        ratio = gen / max_gen if max_gen > 0 else 0

        cx_prob = self.cx_prob_init + (self.cx_prob_final - self.cx_prob_init) * ratio
        mut_prob = self.mut_prob_init + (self.mut_prob_final - self.mut_prob_init) * ratio

        return cx_prob, mut_prob

    def _cosine_schedule(self, gen: int, max_gen: int) -> Tuple[float, float]:
        """余弦退火调度（平滑过渡）"""
        ratio = gen / max_gen if max_gen > 0 else 0
        # 余弦退火：从1平滑降到0
        cosine_factor = 0.5 * (1 + math.cos(math.pi * ratio))

        cx_prob = self.cx_prob_final + (self.cx_prob_init - self.cx_prob_final) * cosine_factor
        mut_prob = self.mut_prob_init + (self.mut_prob_final - self.mut_prob_init) * (1 - cosine_factor)

        return cx_prob, mut_prob

    def _adaptive_schedule(self, gen: int, max_gen: int,
                          best_distance: float, best_penalty: float) -> Tuple[float, float]:
        """
        自适应调度：根据进化停滞情况动态调整

        当连续多代没有改进时，增加变异率以跳出局部最优
        """
        # 更新停滞计数器
        if best_distance is not None and best_penalty is not None:
            improved = (best_distance < self.last_best_distance - 0.01 or
                       best_penalty < self.last_best_penalty - 0.01)

            if improved:
                self.stagnation_counter = 0
                self.last_best_distance = best_distance
                self.last_best_penalty = best_penalty
            else:
                self.stagnation_counter += 1

        # 基础调度（余弦）
        cx_prob, mut_prob = self._cosine_schedule(gen, max_gen)

        # 根据停滞情况调整
        stagnation_threshold = 5
        if self.stagnation_counter >= stagnation_threshold:
            # 停滞过久，大幅增加变异率
            boost = min(0.2, self.stagnation_counter * 0.02)
            mut_prob = min(0.5, mut_prob + boost)
            cx_prob = max(0.5, cx_prob - boost * 0.5)

        return cx_prob, mut_prob

    def reset(self):
        """重置自适应状态"""
        self.stagnation_counter = 0
        self.last_best_distance = float('inf')
        self.last_best_penalty = float('inf')


class AdaptiveMutationStrength:
    """
    自适应变异强度管理器

    根据解的质量动态调整变异强度：
    - 对较差的解：强变异，快速探索新区域
    - 对较好的解：弱变异，精细搜索邻域
    """

    def __init__(self, strength_init: float = 1.0, strength_min: float = 0.1):
        """
        初始化

        Args:
            strength_init: 初始变异强度
            strength_min: 最小变异强度
        """
        self.strength_init = strength_init
        self.strength_min = strength_min

    def get_strength(self, solution_rank: int, population_size: int) -> float:
        """
        根据解的排名获取变异强度

        Args:
            solution_rank: 解的非支配排名（0为最优）
            population_size: 种群大小

        Returns:
            变异强度系数
        """
        # 归一化排名 [0, 1]
        normalized_rank = solution_rank / max(1, population_size)

        # 排名越差，变异强度越大
        strength = self.strength_init * (1 - normalized_rank * 0.8)

        return max(self.strength_min, strength)


if __name__ == "__main__":
    # 测试自适应参数
    print("测试自适应参数调度")
    print("=" * 60)

    params = AdaptiveParams(adaptation_strategy='cosine')
    print("\n余弦退火调度:")
    print(f"{'Gen':>4} | {'Cx Prob':>8} | {'Mut Prob':>8}")
    print("-" * 30)

    for gen in [0, 25, 50, 75, 100]:
        cx, mut = params.get_params(gen, 100)
        print(f"{gen:>4} | {cx:>8.4f} | {mut:>8.4f}")

    # 测试自适应策略
    print("\n\n自适应调度（模拟停滞）:")
    params_adaptive = AdaptiveParams(adaptation_strategy='adaptive')
    print(f"{'Gen':>4} | {'Cx Prob':>8} | {'Mut Prob':>8} | {'Stagnation':>10}")
    print("-" * 45)

    best_dist = 1000.0
    for gen in range(20):
        # 模拟第10代后停滞
        if gen < 10:
            best_dist -= 10
        cx, mut = params_adaptive.get_params(gen, 100, best_dist, 5000)
        print(f"{gen:>4} | {cx:>8.4f} | {mut:>8.4f} | {params_adaptive.stagnation_counter:>10}")
