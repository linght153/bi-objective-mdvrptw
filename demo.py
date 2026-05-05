# -*- coding: utf-8 -*-
"""
演示脚本 - 快速展示双目标MDVRP求解功能
适合中期检查演示使用
"""
import os

from model import Instance, Solution, Objectives
from algorithm import InitialSolutionGenerator
from visualization import plot_pareto_front, plot_solution_routes, plot_comparison


def get_unique_filename(output_dir: str, prefix: str, suffix: str) -> str:
    """生成唯一的文件名（不覆盖已有文件）"""
    base_path = os.path.join(output_dir, f"{prefix}_{suffix}")
    if not os.path.exists(base_path):
        return base_path

    # 如果文件已存在，添加序号
    counter = 1
    while True:
        new_path = os.path.join(output_dir, f"{prefix}_{counter}_{suffix}")
        if not os.path.exists(new_path):
            return new_path
        counter += 1


def demo():
    """演示函数"""
    print("="*70)
    print("  双目标MDVRP求解演示 - 大创中期检查")
    print("="*70)

    # 1. 加载算例
    print("\n【步骤1】加载算例数据")
    print("-" * 50)
    data_path = os.path.join(os.path.dirname(__file__), "data", "pr01")
    instance = Instance(data_path)
    print(f"算例文件: {instance.filepath}")
    print(f"问题类型: MDVRPTW (type={instance.problem_type})")
    print(f"客户数量: {instance.num_customers}")
    print(f"车场数量: {instance.num_depots}")
    print(f"车辆容量: {instance.max_load}")

    # 2. 初始化目标管理器
    print("\n【步骤2】初始化双目标函数")
    print("-" * 50)
    alpha = 1.0  # 早到惩罚系数
    beta = 3.0   # 晚到惩罚系数
    objectives = Objectives(instance, alpha=alpha, beta=beta)
    print(f"目标1: 最小化总行驶距离")
    print(f"目标2: 最小化时间窗惩罚 (α={alpha}, β={beta})")

    # 3. 生成初始解
    print("\n【步骤3】生成初始解集")
    print("-" * 50)
    generator = InitialSolutionGenerator(instance, objectives, random_seed=42)

    print("\n使用策略:")
    print("  1. 最近车场 + 最近邻居 (NN)")
    print("  2. 最近车场 + 带扰动的NN")
    print("  3. 贪心插入 (Greedy Insertion)")
    print("  4. 时间窗优先 (TW Priority)")

    num_per_strategy = 5
    solutions = generator.generate_all(num_per_strategy)
    print(f"\n共生成 {len(solutions)} 个初始解")

    # 4. 分析解集
    print("\n【步骤4】解集分析")
    print("-" * 50)

    f1_values = [sol.total_distance for sol in solutions]
    f2_values = [sol.total_tw_penalty for sol in solutions]

    print(f"目标值范围:")
    print(f"  距离:       [{min(f1_values):.2f}, {max(f1_values):.2f}]")
    print(f"  时间窗惩罚: [{min(f2_values):.2f}, {max(f2_values):.2f}]")

    # 提取Pareto前沿
    pareto_set = objectives.get_pareto_front(solutions)
    print(f"\nPareto前沿:")
    print(f"  非支配解数量: {len(pareto_set)}/{len(solutions)}")
    print(f"  占比: {len(pareto_set)/len(solutions)*100:.1f}%")

    # 显示Pareto解
    print(f"\nPareto解列表 (按距离排序):")
    sorted_pareto = sorted(pareto_set, key=lambda s: s.total_distance)
    for i, sol in enumerate(sorted_pareto):
        marker = ""
        if sol.total_distance == min(f1_values):
            marker = " ← 最小距离"
        elif sol.total_tw_penalty == min(f2_values):
            marker = " ← 最小惩罚"
        print(f"  {i+1:2d}. f1={sol.total_distance:8.2f}, "
              f"f2={sol.total_tw_penalty:8.2f}{marker}")

    # 5. 可视化
    print("\n【步骤5】生成可视化")
    print("-" * 50)

    output_dir = "results/demo"
    os.makedirs(output_dir, exist_ok=True)
    print(f"输出目录: {output_dir}")

    # 算例前缀
    instance_prefix = "pr01"

    # 5.1 Pareto前沿图
    print("\n  生成Pareto前沿图...")
    pareto_path = get_unique_filename(output_dir, instance_prefix, "pareto_front.png")
    plot_pareto_front(solutions,
                      title="Initial Solution Pareto Front",
                      save_path=pareto_path, show=False)
    print(f"  保存: {pareto_path}")

    # 5.2 最佳距离解
    best_dist = min(solutions, key=lambda s: s.total_distance)
    print(f"\n  最佳距离解: f1={best_dist.total_distance:.2f}, "
          f"f2={best_dist.total_tw_penalty:.2f}")
    route_path = get_unique_filename(output_dir, instance_prefix, "best_distance_routes.png")
    plot_solution_routes(best_dist,
                         title=f"Best Distance Solution",
                         save_path=route_path, show=False)
    print(f"  保存: {route_path}")

    # 5.3 最佳时间窗解
    best_tw = min(solutions, key=lambda s: s.total_tw_penalty)
    print(f"\n  最佳时间窗解: f1={best_tw.total_distance:.2f}, "
          f"f2={best_tw.total_tw_penalty:.2f}")
    route_path = get_unique_filename(output_dir, instance_prefix, "best_tw_routes.png")
    plot_solution_routes(best_tw,
                         title=f"Best TW Penalty Solution",
                         save_path=route_path, show=False)
    print(f"  保存: {route_path}")

    # 5.4 平衡解（中间点）
    if len(pareto_set) >= 3:
        balanced = pareto_set[len(pareto_set)//2]
        print(f"\n  平衡解: f1={balanced.total_distance:.2f}, "
              f"f2={balanced.total_tw_penalty:.2f}")
        route_path = get_unique_filename(output_dir, instance_prefix, "balanced_routes.png")
        plot_solution_routes(balanced,
                            title=f"Balanced Solution",
                            save_path=route_path, show=False)
        print(f"  保存: {route_path}")

    # 6. 总结
    print("\n" + "="*70)
    print("【演示完成】")
    print("="*70)
    print(f"\n生成文件:")
    print(f"  - Pareto前沿图")
    print(f"  - 最佳距离解路径图")
    print(f"  - 最佳时间窗解路径图")
    print(f"  - 平衡解路径图（如有）")
    print(f"\n所有文件保存在: {output_dir}/")
    print("\n提示: 使用 matplotlib 生成的图片可用图片查看器打开")
    print("="*70)


if __name__ == "__main__":
    demo()
