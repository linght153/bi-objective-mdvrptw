# -*- coding: utf-8 -*-
"""
去重工具模块
提供基于哈希表的高效去重功能
支持批量去重和增量去重两种模式
"""
from typing import List, Set, Tuple, Optional, Callable


def get_solution_key(solution) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """
    获取解的唯一标识键

    Args:
        solution: Solution对象，需有customer_sequence和depot_assignment属性

    Returns:
        (customer_sequence元组, depot_assignment元组)
    """
    return (tuple(solution.customer_sequence), tuple(solution.depot_assignment))


class DeduplicationSet:
    """
    去重集合类
    使用哈希表实现O(1)的重复检测，支持增量添加
    """

    def __init__(self, key_func: Optional[Callable] = None):
        """
        初始化去重集合

        Args:
            key_func: 自定义键函数（默认使用get_solution_key）
        """
        self._keys: Set[Tuple] = set()
        self._solutions: List = []
        self._key_func = key_func or get_solution_key

    def add(self, solution) -> bool:
        """
        添加解到集合（如果重复则拒绝）

        Args:
            solution: 待添加的解

        Returns:
            True: 添加成功（不重复）
            False: 添加失败（重复）
        """
        key = self._key_func(solution)
        if key in self._keys:
            return False

        self._keys.add(key)
        self._solutions.append(solution)
        return True

    def add_many(self, solutions: List) -> int:
        """
        批量添加解，返回成功添加的数量

        Args:
            solutions: 解列表

        Returns:
            成功添加的解数量
        """
        count = 0
        for sol in solutions:
            if self.add(sol):
                count += 1
        return count

    def contains(self, solution) -> bool:
        """检查解是否已存在"""
        return self._key_func(solution) in self._keys

    def __len__(self) -> int:
        """返回集合中解的数量"""
        return len(self._solutions)

    def __iter__(self):
        """迭代集合中的解"""
        return iter(self._solutions)

    def get_solutions(self) -> List:
        """获取所有解的列表（副本）"""
        return self._solutions.copy()

    def clear(self):
        """清空集合"""
        self._keys.clear()
        self._solutions.clear()


def remove_duplicates(solutions: List, key_func: Optional[Callable] = None) -> List:
    """
    批量去重函数
    对输入列表进行去重，保留首次出现的解

    Args:
        solutions: 解列表
        key_func: 自定义键函数（默认使用get_solution_key）

    Returns:
        去重后的解列表
    """
    dedup_set = DeduplicationSet(key_func)
    dedup_set.add_many(solutions)
    return dedup_set.get_solutions()


def fill_population_with_unique(
    base_solutions: List,
    target_size: int,
    generator_func: Callable,
    max_attempts: int = 1000
) -> List:
    """
    使用生成器函数填充种群到目标大小，确保唯一性

    Args:
        base_solutions: 基础解列表
        target_size: 目标种群大小
        generator_func: 生成新解的函数（无参，返回新解）
        max_attempts: 最大尝试次数（防止无限循环）

    Returns:
        填充后的解列表

    Example:
        def make_new_solution():
            sol = base_sol.copy()
            mutate(sol)
            return sol

        filled = fill_population_with_unique(
            base_solutions=unique_sols,
            target_size=100,
            generator_func=make_new_solution
        )
    """
    dedup_set = DeduplicationSet()

    # 先添加基础解
    dedup_set.add_many(base_solutions)

    # 补充到目标大小
    attempts = 0
    while len(dedup_set) < target_size and attempts < max_attempts:
        new_sol = generator_func()
        dedup_set.add(new_sol)
        attempts += 1

    if len(dedup_set) < target_size:
        print(f"警告: 无法在{max_attempts}次尝试内填充到{target_size}个解，"
              f"当前只有{len(dedup_set)}个")

    return dedup_set.get_solutions()


def count_duplicates(solutions: List, key_func: Optional[Callable] = None) -> int:
    """
    统计重复解的数量

    Args:
        solutions: 解列表
        key_func: 自定义键函数

    Returns:
        重复解的数量
    """
    seen = set()
    duplicates = 0

    for sol in solutions:
        key = (key_func or get_solution_key)(sol)
        if key in seen:
            duplicates += 1
        else:
            seen.add(key)

    return duplicates


def get_duplicate_info(solutions: List, key_func: Optional[Callable] = None) -> dict:
    """
    获取重复信息详情

    Args:
        solutions: 解列表
        key_func: 自定义键函数

    Returns:
        包含重复统计信息的字典
    """
    key_counts = {}
    key_func = key_func or get_solution_key

    for sol in solutions:
        key = key_func(sol)
        key_counts[key] = key_counts.get(key, 0) + 1

    duplicates = {k: v for k, v in key_counts.items() if v > 1}

    return {
        'total': len(solutions),
        'unique': len(key_counts),
        'duplicates': sum(v - 1 for v in duplicates.values()),
        'duplicate_groups': len(duplicates),
        'max_duplicates': max(duplicates.values()) if duplicates else 1
    }


if __name__ == "__main__":
    # 测试去重功能
    class MockSolution:
        def __init__(self, seq, assign, name):
            self.customer_sequence = seq
            self.depot_assignment = assign
            self.name = name

        def __repr__(self):
            return f"{self.name}({self.customer_sequence})"

    print("=" * 50)
    print("去重模块测试")
    print("=" * 50)

    # 创建测试解
    sols = [
        MockSolution([1, 2, 3], [1, 1, 2], "A"),
        MockSolution([1, 2, 3], [1, 1, 2], "B"),  # 重复
        MockSolution([3, 2, 1], [2, 1, 1], "C"),
        MockSolution([1, 2, 3], [1, 1, 2], "D"),  # 重复
        MockSolution([1, 2, 4], [1, 1, 2], "E"),  # 不同
    ]

    print(f"\n原始解列表 ({len(sols)}个):")
    for s in sols:
        print(f"  {s}")

    # 测试批量去重
    unique = remove_duplicates(sols)
    print(f"\n去重后 ({len(unique)}个):")
    for s in unique:
        print(f"  {s}")

    # 测试重复统计
    info = get_duplicate_info(sols)
    print(f"\n重复统计:")
    print(f"  总数: {info['total']}")
    print(f"  唯一: {info['unique']}")
    print(f"  重复数: {info['duplicates']}")
    print(f"  重复组: {info['duplicate_groups']}")

    # 测试增量去重
    print(f"\n增量去重测试:")
    dedup_set = DeduplicationSet()
    for s in sols:
        added = dedup_set.add(s)
        print(f"  添加 {s.name}: {'成功' if added else '重复跳过'}")
    print(f"最终集合大小: {len(dedup_set)}")
