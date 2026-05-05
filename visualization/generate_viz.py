# -*- coding: utf-8 -*-
"""
独立可视化生成脚本
用于单独生成可视化图表，不依赖主程序运行

使用方法:
    python -m visualization.generate_viz --help
    python -m visualization.generate_viz --instance pr01 --solutions-file results/solutions.json
"""
import os
import sys
import argparse
import json
from typing import List

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from model import Instance, Solution, Objectives
from visualization import plot_pareto_front, plot_solution_routes, plot_multiple_solutions
from utils import list_available_instances, select_instance_interactive, load_instance


def load_solution_from_dict(data: dict, instance: Instance) -> Solution:
    """从字典数据恢复Solution对象"""
    sol = Solution(instance)
    sol.customer_sequence = data.get('customer_sequence', [])
    sol.depot_assignment = data.get('depot_assignment', [])
    sol.total_distance = data.get('total_distance', 0.0)
    sol.total_tw_penalty = data.get('total_tw_penalty', 0.0)

    # 解码生成路径
    if sol.customer_sequence and sol.depot_assignment:
        sol.decode()

    return sol


def generate_all_figures(solutions: List[Solution],
                         instance_name: str,
                         output_dir: str = "results/figures",
                         title_prefix: str = ""):
    """
    生成所有可视化图表

    Args:
        solutions: 解列表
        instance_name: 算例名称
        output_dir: 输出目录
        title_prefix: 标题前缀
    """
    from main import get_unique_filename, analyze_solutions

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 分析解集获取帕累托前沿和极端解
    if not solutions:
        print("没有解可以可视化")
        return

    # 使用第一个解的instance
    instance = solutions[0].instance
    objectives = Objectives(instance)

    pareto_set = objectives.get_pareto_front(solutions)
    best_dist = min(solutions, key=lambda s: s.total_distance)
    best_tw = min(solutions, key=lambda s: s.total_tw_penalty)

    prefix = f"{title_prefix}_" if title_prefix else ""

    print("\n" + "="*60)
    print("生成可视化图表")
    print("="*60)

    # 1. Pareto前沿图
    print("\n1. 生成Pareto前沿图...")
    pareto_path = get_unique_filename(output_dir, f"{prefix}{instance_name}", "pareto_front.png")
    plot_pareto_front(solutions,
                      title=f"{title_prefix} Pareto Front ({instance_name})" if title_prefix else f"Pareto Front ({instance_name})",
                      save_path=pareto_path, show=False)
    print(f"   已保存: {pareto_path}")

    # 2. 最佳距离解路径图
    print("\n2. 生成最佳距离解路径图...")
    dist_path = get_unique_filename(output_dir, f"{prefix}{instance_name}", "best_distance_routes.png")
    plot_solution_routes(best_dist,
                         title=f"{title_prefix} - Best Distance\nDist={best_dist.total_distance:.2f}, Penalty={best_dist.total_tw_penalty:.2f}",
                         save_path=dist_path, show=False)
    print(f"   已保存: {dist_path}")

    # 3. 最佳时间窗解路径图
    print("\n3. 生成最佳时间窗解路径图...")
    tw_path = get_unique_filename(output_dir, f"{prefix}{instance_name}", "best_tw_routes.png")
    plot_solution_routes(best_tw,
                         title=f"{title_prefix} - Best TW Penalty\nDist={best_tw.total_distance:.2f}, Penalty={best_tw.total_tw_penalty:.2f}",
                         save_path=tw_path, show=False)
    print(f"   已保存: {tw_path}")

    # 4. 多解对比图
    print("\n4. 生成多解对比图...")

    # 选择要对比的解
    selected = []
    titles = []

    if len(pareto_set) >= 4:
        indices = [0, len(pareto_set) // 3, 2 * len(pareto_set) // 3, len(pareto_set) - 1]
        unique_indices = list(dict.fromkeys(indices))

        for i, idx in enumerate(unique_indices[:4]):
            selected.append(pareto_set[idx])
            if i == 0:
                titles.append("Min Distance")
            elif i == len(unique_indices) - 1 and len(unique_indices) > 1:
                titles.append("Min Penalty")
            else:
                titles.append(f"Balanced {i}")
    else:
        selected = list(pareto_set)
        remaining = [sol for sol in solutions if sol not in selected]
        remaining.sort(key=lambda s: s.total_distance)

        need_more = 4 - len(selected)
        for i in range(min(need_more, len(remaining))):
            step = max(1, len(remaining) // need_more) if need_more > 0 else 1
            idx = min(i * step, len(remaining) - 1)
            selected.append(remaining[idx])

        titles = [f"Solution {i+1}" for i in range(len(selected))]

    while len(selected) < 4:
        if selected:
            selected.append(selected[-1])
            titles.append(titles[-1] if titles else "Solution")
        else:
            break

    multi_path = get_unique_filename(output_dir, f"{prefix}{instance_name}", "pareto_routes_comparison.png")
    plot_multiple_solutions(selected[:4], titles=titles[:4],
                           save_path=multi_path, show=False)
    print(f"   已保存: {multi_path}")
    print(f"   对比解数: {len(selected[:4])} (含 {len(pareto_set)} 个Pareto解)")

    print(f"\n所有图表已保存到: {output_dir}")


def format_solution_routes(solution, solution_index: int = 0) -> str:
    """
    格式化单个解的路径信息为文本

    Args:
        solution: Solution对象
        solution_index: 解的编号

    Returns:
        格式化后的字符串
    """
    lines = []
    lines.append(f"{'='*60}")
    lines.append(f"解 {solution_index + 1}: 总距离={solution.total_distance:.4f}, 总惩罚={solution.total_tw_penalty:.4f}")
    lines.append(f"{'='*60}")
    lines.append("")

    # 统计信息
    num_routes = len(solution.routes)
    total_load = sum(r.total_load for r in solution.routes)
    lines.append(f"路径数: {num_routes}, 总载重: {total_load:.1f}")
    lines.append("")

    # 每条路径详情
    for i, route in enumerate(solution.routes, 1):
        depot_idx = route.depot_id - solution.instance.num_customers
        capacity = solution.instance.max_load[depot_idx - 1]

        lines.append(f"路径 {i} (车场 {depot_idx}): 载重={route.total_load:.0f}/{capacity:.0f}, 距离={route.total_distance:.4f}")

        # 客户序列
        route_str = " -> ".join(["0"] + [str(c) for c in route.customers] + ["0"])
        lines.append(f"  {route_str}")
        lines.append("")

    return "\n".join(lines)


def save_solutions_to_text(solutions: List[Solution],
                           instance_name: str,
                           output_dir: str = "results/solutions") -> str:
    """
    将Pareto解集的路径信息保存为文本文件

    Args:
        solutions: Pareto解列表
        instance_name: 算例名称
        output_dir: 输出目录

    Returns:
        保存的文件路径
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    # 生成文件名
    base_name = f"{instance_name}_pareto_solutions.txt"
    filepath = os.path.join(output_dir, base_name)

    # 计数器，避免覆盖
    counter = 1
    while os.path.exists(filepath):
        base_name = f"{instance_name}_{counter}_pareto_solutions.txt"
        filepath = os.path.join(output_dir, base_name)
        counter += 1

    # 写入文件
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(f"{'='*60}\n")
        f.write(f"算例: {instance_name}\n")
        f.write(f"Pareto解数量: {len(solutions)}\n")
        f.write(f"客户数: {solutions[0].instance.num_customers if solutions else 0}\n")
        f.write(f"车场数: {solutions[0].instance.num_depots if solutions else 0}\n")
        f.write(f"{'='*60}\n")
        f.write("\n\n")

        for idx, sol in enumerate(solutions):
            f.write(format_solution_routes(sol, idx))
            f.write("\n\n")

    print(f"解的路径信息已保存到: {filepath}")
    return filepath


def print_pareto_summary(solutions: List[Solution], max_display: int = 5):
    """
    在控制台打印Pareto解的摘要信息

    Args:
        solutions: Pareto解列表
        max_display: 最多显示的解数量
    """
    if not solutions:
        print("没有解可显示")
        return

    print(f"\n{'='*60}")
    print(f"Pareto 解集摘要 (共 {len(solutions)} 个解，显示前 {min(max_display, len(solutions))} 个)")
    print(f"{'='*60}")

    for i, sol in enumerate(solutions[:max_display]):
        print(f"\n解 {i+1}: 距离={sol.total_distance:.2f}, 惩罚={sol.total_tw_penalty:.2f}, 路径数={len(sol.routes)}")

        for j, route in enumerate(sol.routes[:3], 1):  # 只显示前3条路径
            depot_idx = route.depot_id - sol.instance.num_customers
            print(f"  路径{j}: 车场{depot_idx} -> {route.customers} -> 车场{depot_idx}")

        if len(sol.routes) > 3:
            print(f"  ... 还有 {len(sol.routes)-3} 条路径")

    if len(solutions) > max_display:
        print(f"\n... 还有 {len(solutions) - max_display} 个解")


def main():
    """命令行入口"""
    parser = argparse.ArgumentParser(description='独立可视化生成工具')
    parser.add_argument('--instance', type=str, default=None,
                       help='算例名称 (例如: pr01)，不指定则交互选择')
    parser.add_argument('--select', action='store_true',
                       help='交互式选择算例')
    parser.add_argument('--solutions-file', type=str, default=None,
                       help='解的JSON文件路径（可选）')
    parser.add_argument('--output-dir', type=str, default='results/figures',
                       help='图表输出目录')
    parser.add_argument('--title-prefix', type=str, default='',
                       help='图表标题前缀')

    args = parser.parse_args()

    # 选择算例
    if args.select or args.instance is None:
        instance_name = select_instance_interactive()
    else:
        instance_name = args.instance

    # 加载算例
    try:
        instance = load_instance(instance_name)
    except FileNotFoundError as e:
        print(f"错误: {e}")
        sys.exit(1)

    args.instance = instance_name  # 更新args中的instance名
    print(f"加载算例: {args.instance}")

    # 如果有解文件，从文件加载
    if args.solutions_file and os.path.exists(args.solutions_file):
        print(f"从文件加载解: {args.solutions_file}")
        with open(args.solutions_file, 'r') as f:
            data = json.load(f)

        solutions = [load_solution_from_dict(sol_data, instance) for sol_data in data]
    else:
        # 否则生成初始解
        print("未提供解文件，生成初始解...")
        from algorithm import InitialSolutionGenerator
        objectives = Objectives(instance)
        generator = InitialSolutionGenerator(instance, objectives)
        solutions = generator.generate_all(num_per_strategy=5)

    print(f"共 {len(solutions)} 个解")

    # 生成可视化
    generate_all_figures(solutions, args.instance, args.output_dir, args.title_prefix)

    print("\n完成!")


if __name__ == "__main__":
    main()
