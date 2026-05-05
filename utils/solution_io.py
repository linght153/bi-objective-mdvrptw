# -*- coding: utf-8 -*-
"""
解序列化模块
支持 JSON 格式的 Pareto 解集导入/导出
"""
import os
import json
import time
from typing import List, Dict, Optional
from datetime import datetime

from model import Instance, Solution, Objectives


class SolutionEncoder:
    """解集编码器 - 将 Solution 对象转换为可序列化的字典"""

    @staticmethod
    def encode_solution(solution: Solution, index: int = 0) -> Dict:
        """
        将单个解编码为字典

        Args:
            solution: Solution 对象
            index: 解的索引

        Returns:
            字典表示
        """
        # 提取路径信息
        routes_info = []
        for route in solution.routes:
            route_dict = {
                'depot_id': route.depot_id,
                'customers': route.customers,
                'total_distance': round(route.total_distance, 4),
                'total_load': round(route.total_load, 2),
                'tw_penalty': round(route.tw_penalty, 4)
            }
            routes_info.append(route_dict)

        return {
            'index': index,
            'customer_sequence': solution.customer_sequence,
            'depot_assignment': solution.depot_assignment,
            'total_distance': round(solution.total_distance, 4),
            'total_tw_penalty': round(solution.total_tw_penalty, 4),
            'num_routes': len(solution.routes),
            'routes': routes_info
        }

    @staticmethod
    def encode_population(solutions: List[Solution],
                         metadata: Dict = None) -> Dict:
        """
        将解集编码为完整的 JSON 结构

        Args:
            solutions: 解列表
            metadata: 元数据（可选）

        Returns:
            完整的字典结构
        """
        # 基础元数据
        if metadata is None:
            metadata = {}

        instance = solutions[0].instance if solutions else None

        export_data = {
            'version': '1.0',
            'timestamp': datetime.now().isoformat(),
            'metadata': {
                'instance_name': os.path.basename(instance.filepath) if instance else 'unknown',
                'num_customers': instance.num_customers if instance else 0,
                'num_depots': instance.num_depots if instance else 0,
                'num_solutions': len(solutions),
                **metadata
            },
            'statistics': {},
            'solutions': []
        }

        # 统计信息
        if solutions:
            f1_values = [s.total_distance for s in solutions]
            f2_values = [s.total_tw_penalty for s in solutions]

            export_data['statistics'] = {
                'distance': {
                    'min': round(min(f1_values), 4),
                    'max': round(max(f1_values), 4),
                    'mean': round(sum(f1_values) / len(f1_values), 4)
                },
                'penalty': {
                    'min': round(min(f2_values), 4),
                    'max': round(max(f2_values), 4),
                    'mean': round(sum(f2_values) / len(f2_values), 4)
                }
            }

        # 编码每个解
        for i, sol in enumerate(solutions):
            export_data['solutions'].append(
                SolutionEncoder.encode_solution(sol, i)
            )

        return export_data


class SolutionDecoder:
    """解集解码器 - 将字典转换为 Solution 对象"""

    @staticmethod
    def decode_solution(data: Dict, instance: Instance) -> Solution:
        """
        从字典恢复 Solution 对象

        Args:
            data: 解的字典表示
            instance: 算例实例

        Returns:
            Solution 对象
        """
        sol = Solution(instance)
        sol.customer_sequence = data['customer_sequence']
        sol.depot_assignment = data['depot_assignment']
        sol.total_distance = data['total_distance']
        sol.total_tw_penalty = data['total_tw_penalty']

        # 解码生成路径
        if sol.customer_sequence and sol.depot_assignment:
            sol.decode()

        return sol

    @staticmethod
    def decode_population(data: Dict, instance: Instance) -> List[Solution]:
        """
        从完整 JSON 结构恢复解集

        Args:
            data: 完整的字典结构
            instance: 算例实例

        Returns:
            Solution 对象列表
        """
        solutions = []
        for sol_data in data.get('solutions', []):
            sol = SolutionDecoder.decode_solution(sol_data, instance)
            solutions.append(sol)
        return solutions


def save_solutions(solutions: List[Solution],
                   filepath: str,
                   metadata: Dict = None,
                   indent: int = 2) -> str:
    """
    保存解集到 JSON 文件

    Args:
        solutions: 解列表
        filepath: 保存路径
        metadata: 额外元数据
        indent: JSON 缩进

    Returns:
        实际保存的文件路径
    """
    # 创建目录
    os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)

    # 编码
    data = SolutionEncoder.encode_population(solutions, metadata)

    # 保存
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)

    print(f"解集已保存到: {filepath}")
    print(f"  解数量: {len(solutions)}")
    return filepath


def load_solutions(filepath: str, instance: Instance) -> List[Solution]:
    """
    从 JSON 文件加载解集

    Args:
        filepath: 文件路径
        instance: 算例实例

    Returns:
        Solution 对象列表
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"找不到文件: {filepath}")

    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    solutions = SolutionDecoder.decode_population(data, instance)

    print(f"从 {filepath} 加载了 {len(solutions)} 个解")
    return solutions


def load_solution_metadata(filepath: str) -> Dict:
    """
    仅加载解集的元数据（不恢复解对象）

    Args:
        filepath: 文件路径

    Returns:
        元数据字典
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"找不到文件: {filepath}")

    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    return {
        'version': data.get('version'),
        'timestamp': data.get('timestamp'),
        'metadata': data.get('metadata', {}),
        'statistics': data.get('statistics', {}),
        'num_solutions': len(data.get('solutions', []))
    }


def generate_solution_filename(instance_name: str,
                               output_dir: str = "results/solutions",
                               suffix: str = "") -> str:
    """
    生成解集文件名

    Args:
        instance_name: 算例名称
        output_dir: 输出目录
        suffix: 后缀（如 'pareto', 'final'）

    Returns:
        文件路径
    """
    os.makedirs(output_dir, exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    if suffix:
        filename = f"{instance_name}_{suffix}_{timestamp}.json"
    else:
        filename = f"{instance_name}_{timestamp}.json"

    return os.path.join(output_dir, filename)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from model import Instance, Objectives
    from algorithm import InitialSolutionGenerator

    # 测试
    print("测试解序列化模块")
    print("=" * 60)

    # 加载算例
    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "pr01")
    instance = Instance(data_path)
    objectives = Objectives(instance)

    # 生成测试解
    generator = InitialSolutionGenerator(instance, objectives, random_seed=42)
    solutions = generator.generate_all(num_per_strategy=3)

    print(f"\n生成了 {len(solutions)} 个解")

    # 测试保存
    test_file = "results/test_solutions.json"
    save_solutions(solutions, test_file, metadata={'test': True})

    # 测试加载
    loaded_solutions = load_solutions(test_file, instance)
    print(f"加载了 {len(loaded_solutions)} 个解")

    # 验证数据一致性
    for orig, loaded in zip(solutions, loaded_solutions):
        assert abs(orig.total_distance - loaded.total_distance) < 0.01
        assert abs(orig.total_tw_penalty - loaded.total_tw_penalty) < 0.01

    print("\n数据一致性验证通过!")

    # 测试元数据加载
    meta = load_solution_metadata(test_file)
    print(f"\n元数据:")
    print(f"  时间: {meta['timestamp']}")
    print(f"  解数量: {meta['num_solutions']}")
    print(f"  统计: {meta['statistics']}")
