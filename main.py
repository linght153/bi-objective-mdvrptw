# -*- coding: utf-8 -*-
"""
双目标MDVRP求解 - 主程序入口
支持生成初始解集和可视化展示
"""
import os
import sys
import argparse
from typing import List

from model import Instance, Solution, Objectives
from algorithm import InitialSolutionGenerator, NSGA2Solver
from visualization import (plot_solution_routes, plot_pareto_front, plot_multiple_solutions,
                          plot_convergence_from_history, plot_dual_axis_convergence,
                          save_solutions_to_text, print_pareto_summary)
from utils import list_available_instances, select_instance_interactive, load_instance


def select_instance():
    """交互式选择算例（兼容旧代码，调用统一接口）"""
    return select_instance_interactive()


def generate_initial_solutions(instance: Instance,
                              num_per_strategy: int = 5,
                              random_seed: int = None) -> List[Solution]:
    """生成初始解集"""
    import time
    print(f"\n正在生成初始解...")
    print(f"  算例: {instance.filepath}")
    print(f"  客户数: {instance.num_customers}, 车场数: {instance.num_depots}")

    # 如果未指定种子，使用当前时间
    if random_seed is None:
        random_seed = int(time.time())
        print(f"  随机种子: {random_seed}（基于当前时间）")
    else:
        print(f"  随机种子: {random_seed}（固定）")

    objectives = Objectives(instance, alpha=1.0, beta=3.0)
    generator = InitialSolutionGenerator(instance, objectives, random_seed)

    solutions = generator.generate_all(num_per_strategy)

    print(f"  已生成 {len(solutions)} 个解")

    return solutions, objectives


def analyze_solutions(solutions: List[Solution], objectives: Objectives):
    """分析解集"""
    print("\n" + "="*60)
    print("解集分析")
    print("="*60)

    # 目标值统计
    f1_values = [sol.total_distance for sol in solutions]
    f2_values = [sol.total_tw_penalty for sol in solutions]

    print(f"\n目标值统计:")
    print(f"  距离:       最小={min(f1_values):.2f}, 最大={max(f1_values):.2f}, "
          f"平均={sum(f1_values)/len(f1_values):.2f}")
    print(f"  时间窗惩罚: 最小={min(f2_values):.2f}, 最大={max(f2_values):.2f}, "
          f"平均={sum(f2_values)/len(f2_values):.2f}")

    # Pareto前沿
    pareto_set = objectives.get_pareto_front(solutions)
    print(f"\nPareto前沿分析:")
    print(f"  解总数:       {len(solutions)}")
    print(f"  Pareto解数量: {len(pareto_set)}")
    print(f"  Pareto占比:   {len(pareto_set)/len(solutions)*100:.1f}%")

    # 极端解
    best_dist = min(solutions, key=lambda s: s.total_distance)
    best_tw = min(solutions, key=lambda s: s.total_tw_penalty)

    print(f"\n极端解:")
    print(f"  最佳距离解:      f1={best_dist.total_distance:.2f}, "
          f"f2={best_dist.total_tw_penalty:.2f}")
    print(f"  最佳时间窗解:    f1={best_tw.total_distance:.2f}, "
          f"f2={best_tw.total_tw_penalty:.2f}")

    # 显示Pareto前沿解
    print(f"\nPareto前沿解列表 (按距离排序):")
    sorted_pareto = sorted(pareto_set, key=lambda s: s.total_distance)
    for i, sol in enumerate(sorted_pareto[:10]):  # 显示前10个
        marker = ""
        if sol.total_distance == min(f1_values):
            marker = " ← 最小距离"
        elif sol.total_tw_penalty == min(f2_values):
            marker = " ← 最小惩罚"
        print(f"  {i+1:2d}. 距离={sol.total_distance:8.2f}, "
              f"惩罚={sol.total_tw_penalty:8.2f}{marker}")

    return pareto_set, best_dist, best_tw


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


def visualize_results(solutions: List[Solution],
                     pareto_set: List[Solution],
                     best_dist: Solution,
                     best_tw: Solution,
                     instance_name: str,
                     output_dir: str = "results/figures"):
    """可视化结果"""
    print("\n" + "="*60)
    print("可视化")
    print("="*60)

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 1. Pareto前沿图
    print("\n1. 正在生成Pareto前沿图...")
    pareto_path = get_unique_filename(output_dir, instance_name, "pareto_front.png")
    plot_pareto_front(solutions, title="Initial Solution Pareto Front",
                      save_path=pareto_path, show=False)
    print(f"   已保存到: {pareto_path}")

    # 2. 最佳距离解的路径图
    print("\n2. 正在生成最佳距离解路径图...")
    route_path = get_unique_filename(output_dir, instance_name, "best_distance_routes.png")
    plot_solution_routes(best_dist,
                         title=f"Best Distance Solution\n"
                               f"(Distance={best_dist.total_distance:.2f}, "
                               f"Penalty={best_dist.total_tw_penalty:.2f})",
                         save_path=route_path, show=False)
    print(f"   已保存到: {route_path}")

    # 3. 最佳时间窗解的路径图
    print("\n3. 正在生成最佳时间窗解路径图...")
    route_path = get_unique_filename(output_dir, instance_name, "best_tw_routes.png")
    plot_solution_routes(best_tw,
                         title=f"Best TW Penalty Solution\n"
                               f"(Distance={best_tw.total_distance:.2f}, "
                               f"Penalty={best_tw.total_tw_penalty:.2f})",
                         save_path=route_path, show=False)
    print(f"   已保存到: {route_path}")

    # 4. 多个Pareto解的路径对比
    print("\n4. 正在生成多路径对比图...")

    # 确保选择不同的解（避免重复）
    selected = []
    titles = []

    if len(pareto_set) >= 4:
        # Pareto解足够，选择分布均匀的4个
        indices = [0,
                   len(pareto_set) // 3,
                   2 * len(pareto_set) // 3,
                   len(pareto_set) - 1]
        # 去重（防止小列表时索引重复）
        unique_indices = []
        for idx in indices:
            if idx not in unique_indices:
                unique_indices.append(idx)

        for i, idx in enumerate(unique_indices[:4]):  # 最多4个
            selected.append(pareto_set[idx])
            if i == 0:
                titles.append("Min Distance")
            elif i == len(unique_indices) - 1 and len(unique_indices) > 1:
                titles.append("Min Penalty")
            else:
                titles.append(f"Balanced {i}")
    else:
        # Pareto解不足，从所有解中补充一些有代表性的
        selected = list(pareto_set)  # 先取所有Pareto解

        # 补充一些非Pareto解（按距离排序选择）
        remaining = [sol for sol in solutions if sol not in selected]
        remaining.sort(key=lambda s: s.total_distance)

        # 补充到4个
        need_more = 4 - len(selected)
        step = max(1, len(remaining) // need_more) if need_more > 0 and remaining else 1

        for i in range(need_more):
            idx = min(i * step, len(remaining) - 1)
            if remaining:
                selected.append(remaining[idx])

        titles = [f"Solution {i+1}" for i in range(len(selected))]

    # 如果还是不够4个，重复最后一个（plot_multiple_solutions要求4个）
    while len(selected) < 4:
        if selected:
            selected.append(selected[-1])
            titles.append(titles[-1] if titles else "Solution")
        else:
            break

    multi_path = get_unique_filename(output_dir, instance_name, "pareto_routes_comparison.png")
    plot_multiple_solutions(selected[:4], titles=titles[:4],  # 确保最多4个
                           save_path=multi_path, show=False)
    print(f"   已保存到: {multi_path}")
    print(f"   对比解数: {len(selected[:4])} (含 {len(pareto_set)} 个Pareto解)")

    print(f"\n所有图表已保存到: {output_dir}")


def main():
    """主函数"""
    # 命令行参数解析
    parser = argparse.ArgumentParser(
        description='双目标MDVRP初始解生成器'
    )
    parser.add_argument('--instance', type=str, default=None,
                       help='算例名称 (例如: pr01, pr02)，不指定则交互选择')
    parser.add_argument('--select', action='store_true',
                       help='交互式选择算例')
    parser.add_argument('--num-per-strategy', type=int, default=5,
                       help='每种策略生成的解数量')
    parser.add_argument('--seed', type=int, default=None,
                       help='随机种子（默认None表示使用当前时间）')
    parser.add_argument('--output-dir', type=str, default='results/figures',
                       help='图表输出目录')
    parser.add_argument('--viz', action='store_true',
                       help='生成可视化图表（默认不生成）')

    # NSGA-II 参数
    parser.add_argument('--no-nsga2', action='store_true',
                       help='跳过NSGA-II优化（仅生成初始解）')
    parser.add_argument('--pop-size', type=int, default=100,
                       help='NSGA-II种群大小 (默认: 100)')
    parser.add_argument('--max-gen', type=int, default=100,
                       help='NSGA-II最大代数 (默认: 100)')
    parser.add_argument('--cx-prob', type=float, default=0.9,
                       help='交叉概率 (默认: 0.9)')
    parser.add_argument('--mut-prob', type=float, default=0.1,
                       help='变异概率 (默认: 0.1)')

    # 局部搜索参数
    parser.add_argument('--no-local-search', action='store_true',
                       help='禁用局部搜索')
    parser.add_argument('--ls-freq', type=int, default=10,
                       help='局部搜索频率（每N代执行一次，默认: 10）')
    parser.add_argument('--ls-ratio', type=float, default=0.2,
                       help='局部搜索比例（对多少比例的Pareto解进行改进，默认: 0.2）')

    # 自适应参数
    parser.add_argument('--no-adaptive', action='store_true',
                       help='禁用自适应参数（使用固定交叉/变异率）')
    parser.add_argument('--adaptive-strategy', type=str, default='cosine',
                       choices=['linear', 'cosine', 'adaptive'],
                       help='自适应策略 (默认: cosine)')

    # 拥挤度裁剪策略
    parser.add_argument('--truncation', type=str, default='hybrid',
                       choices=['crowding', 'diversity', 'hybrid'],
                       help='Pareto前沿裁剪策略 (默认: hybrid)')

    # 早停参数
    parser.add_argument('--early-stop', type=int, default=0,
                       help='早停代数（连续N代无改进则停止，0表示禁用，默认: 0）')
    parser.add_argument('--early-stop-tol', type=float, default=1e-4,
                       help='早停容忍度 (默认: 1e-4)')

    args = parser.parse_args()

    print("="*60)
    print("双目标MDVRP - 初始解生成器")
    print("="*60)

    # 选择算例
    if args.select or args.instance is None:
        if args.instance is not None:
            # 如果指定了算例但使用了--select，仍交互选择
            pass
        instance_name = select_instance()
    else:
        instance_name = args.instance

    try:
        # 1. 加载算例
        print(f"\n正在加载算例: {instance_name}")
        instance = load_instance(instance_name)

        # 2. 生成初始解
        solutions, objectives = generate_initial_solutions(
            instance, args.num_per_strategy, args.seed
        )

        # 3. 分析解集
        pareto_set, best_dist, best_tw = analyze_solutions(solutions, objectives)

        # 4. 运行NSGA-II优化（默认运行，除非指定--no-nsga2）
        final_pareto = None
        if not args.no_nsga2:
            print("\n" + "="*60)
            print("运行NSGA-II优化")
            print("="*60)

            solver = NSGA2Solver(
                instance, objectives,
                pop_size=args.pop_size,
                max_generations=args.max_gen,
                crossover_prob=args.cx_prob,
                mutation_prob=args.mut_prob,
                use_local_search=not args.no_local_search,
                local_search_freq=args.ls_freq,
                local_search_ratio=args.ls_ratio,
                use_adaptive_params=not args.no_adaptive,
                adaptive_strategy=args.adaptive_strategy,
                truncation_strategy=args.truncation,
                early_stop_generations=args.early_stop,
                early_stop_tolerance=args.early_stop_tol
            )

            # 使用初始解作为种子种群
            final_pareto = solver.evolve(solutions)

            # 更新分析结果
            print("\n" + "="*60)
            print("优化后解集分析")
            print("="*60)
            pareto_set, best_dist, best_tw = analyze_solutions(final_pareto, objectives)

        # 5. 可视化（仅在指定--viz时生成）
        if args.viz:
            solutions_to_viz = final_pareto if (final_pareto and not args.no_nsga2) else solutions
            visualize_results(solutions_to_viz, pareto_set, best_dist, best_tw,
                            instance_name, args.output_dir)

            # 如果运行了NSGA-II，额外生成收敛曲线
            if not args.no_nsga2 and final_pareto:
                history = solver.get_history()
                if history:
                    print("\n5. 正在生成收敛曲线图...")

                    # 多子图收敛曲线
                    conv_path = get_unique_filename(args.output_dir, instance_name, "convergence.png")
                    plot_convergence_from_history(
                        history,
                        metrics=['best_distance', 'best_penalty', 'pareto_size'],
                        title=f"NSGA-II Convergence ({instance_name})",
                        save_path=conv_path,
                        show=False
                    )
                    print(f"   已保存到: {conv_path}")

                    # 双轴收敛曲线
                    dual_path = get_unique_filename(args.output_dir, instance_name, "dual_axis.png")
                    plot_dual_axis_convergence(
                        history,
                        title=f"Best Distance & Penalty ({instance_name})",
                        save_path=dual_path,
                        show=False
                    )
                    print(f"   已保存到: {dual_path}")

            # 6. 保存Pareto解的路径信息（文本格式）
            if final_pareto:
                print("\n6. 正在保存Pareto解的路径信息...")

                # 在控制台打印摘要
                print_pareto_summary(final_pareto, max_display=3)

                # 保存完整信息到文本文件
                text_path = save_solutions_to_text(
                    final_pareto,
                    instance_name,
                    output_dir="results/solutions"
                )
                print(f"   完整路径信息已保存到: {text_path}")

        print("\n" + "="*60)
        print("成功完成")
        print("="*60)

    except FileNotFoundError as e:
        print(f"\n错误: {e}")
        print(f"\n可用算例:")
        instances = list_available_instances()
        for inst in instances:
            print(f"  - {inst}")
        sys.exit(1)

    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    # 如果没有命令行参数，默认进入交互选择模式
    if len(sys.argv) == 1:
        sys.argv.append('--select')

    main()
