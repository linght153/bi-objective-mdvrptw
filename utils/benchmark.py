# -*- coding: utf-8 -*-
"""
算法性能评估工具
支持多次运行NSGA-II并计算统计指标
"""
import os
import sys
import time
from typing import List, Dict, Tuple
from dataclasses import dataclass

# 确保可以导入项目根目录的模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import Instance, Objectives


@dataclass
class RunResult:
    """单次运行结果"""
    run_id: int
    seed: int
    final_distance: float
    final_penalty: float
    pareto_size: int
    runtime: float
    history: List[dict]


@dataclass
class BenchmarkStats:
    """多次运行的统计结果"""
    instance_name: str
    num_runs: int
    
    # 距离统计
    dist_mean: float
    dist_std: float
    dist_min: float
    dist_max: float
    
    # 惩罚统计
    penalty_mean: float
    penalty_std: float
    penalty_min: float
    penalty_max: float
    
    # Pareto大小统计
    pareto_mean: float
    pareto_std: float
    
    # 运行时间统计
    runtime_mean: float
    runtime_std: float
    
    # 所有单次结果
    all_results: List[RunResult]


def run_nsga2_multiple_times(
    instance: Instance,
    objectives: Objectives,
    num_runs: int = 5,
    pop_size: int = 100,
    max_generations: int = 100,
    seeds: List[int] = None
) -> List[RunResult]:
    """
    多次运行NSGA-II，收集结果
    
    Args:
        instance: 算例实例
        objectives: 目标函数管理器
        num_runs: 运行次数（默认5次）
        pop_size: 种群大小
        max_generations: 最大代数
        seeds: 自定义种子列表（None则自动生成）
    
    Returns:
        每次运行的结果列表
    """
    if seeds is None:
        # 自动生成不同的种子
        seeds = [42, 123, 456, 789, 999, 2024, 777, 888, 555, 333][:num_runs]
    
    results = []
    
    # 延迟导入避免循环依赖
    from algorithm import NSGA2Solver, InitialSolutionGenerator
    
    print(f"\n{'='*60}")
    print(f"开始多次运行评估 ({num_runs}次)")
    print(f"{'='*60}")
    print(f"算例: {instance.filepath}")
    print(f"种群: {pop_size}, 代数: {max_generations}")
    print(f"{'='*60}\n")
    
    for i, seed in enumerate(seeds[:num_runs], 1):
        print(f"\n第 {i}/{num_runs} 次运行 (种子={seed})...")
        
        start_time = time.time()
        
        # 创建求解器并运行
        solver = NSGA2Solver(
            instance, objectives,
            pop_size=pop_size,
            max_generations=max_generations
        )
        
        # 生成初始解（使用指定种子）
        generator = InitialSolutionGenerator(instance, objectives, random_seed=seed)
        initial_solutions = generator.generate_all(num_per_strategy=5)
        
        # 进化
        final_pareto = solver.evolve(initial_solutions)
        
        runtime = time.time() - start_time
        
        # 计算最终指标
        best_dist = min(s.total_distance for s in final_pareto)
        best_penalty = min(s.total_tw_penalty for s in final_pareto)
        
        result = RunResult(
            run_id=i,
            seed=seed,
            final_distance=best_dist,
            final_penalty=best_penalty,
            pareto_size=len(final_pareto),
            runtime=runtime,
            history=solver.get_history()
        )
        results.append(result)
        
        print(f"  完成: 距离={best_dist:.2f}, 惩罚={best_penalty:.2f}, "
              f"Pareto={len(final_pareto)}, 时间={runtime:.2f}s")
    
    return results


def calculate_statistics(results: List[RunResult], instance_name: str) -> BenchmarkStats:
    """
    计算多次运行的统计指标
    
    Args:
        results: 单次结果列表
        instance_name: 算例名称
    
    Returns:
        统计结果
    """
    import statistics
    
    distances = [r.final_distance for r in results]
    penalties = [r.final_penalty for r in results]
    pareto_sizes = [r.pareto_size for r in results]
    runtimes = [r.runtime for r in results]
    
    def calc_stats(values):
        """计算均值、标准差、最小、最大"""
        return (
            statistics.mean(values),
            statistics.stdev(values) if len(values) > 1 else 0.0,
            min(values),
            max(values)
        )
    
    dist_mean, dist_std, dist_min, dist_max = calc_stats(distances)
    penalty_mean, penalty_std, penalty_min, penalty_max = calc_stats(penalties)
    pareto_mean, pareto_std, _, _ = calc_stats(pareto_sizes)
    runtime_mean, runtime_std, _, _ = calc_stats(runtimes)
    
    return BenchmarkStats(
        instance_name=instance_name,
        num_runs=len(results),
        dist_mean=dist_mean,
        dist_std=dist_std,
        dist_min=dist_min,
        dist_max=dist_max,
        penalty_mean=penalty_mean,
        penalty_std=penalty_std,
        penalty_min=penalty_min,
        penalty_max=penalty_max,
        pareto_mean=pareto_mean,
        pareto_std=pareto_std,
        runtime_mean=runtime_mean,
        runtime_std=runtime_std,
        all_results=results
    )


def print_benchmark_report(stats: BenchmarkStats):
    """
    打印基准测试报告
    
    Args:
        stats: 统计结果
    """
    print(f"\n{'='*60}")
    print(f"基准测试报告 - {stats.instance_name}")
    print(f"{'='*60}")
    print(f"运行次数: {stats.num_runs}")
    print(f"{'='*60}\n")
    
    print("【总行驶距离】")
    print(f"  平均值: {stats.dist_mean:.2f}")
    print(f"  标准差: {stats.dist_std:.2f}")
    print(f"  范围: [{stats.dist_min:.2f}, {stats.dist_max:.2f}]")
    print(f"  变异系数: {(stats.dist_std/stats.dist_mean*100):.2f}%")
    print()
    
    print("【时间窗惩罚】")
    print(f"  平均值: {stats.penalty_mean:.2f}")
    print(f"  标准差: {stats.penalty_std:.2f}")
    print(f"  范围: [{stats.penalty_min:.2f}, {stats.penalty_max:.2f}]")
    print(f"  变异系数: {(stats.penalty_std/stats.penalty_mean*100):.2f}%")
    print()
    
    print("【Pareto解数量】")
    print(f"  平均值: {stats.pareto_mean:.1f}")
    print(f"  标准差: {stats.pareto_std:.2f}")
    print()
    
    print("【运行时间】")
    print(f"  平均值: {stats.runtime_mean:.2f}s")
    print(f"  标准差: {stats.runtime_std:.2f}s")
    print()
    
    print("【各次运行详情】")
    print(f"{'Run':>4} | {'Seed':>6} | {'Distance':>10} | {'Penalty':>10} | {'Pareto':>6} | {'Time(s)':>8}")
    print("-" * 70)
    for r in stats.all_results:
        print(f"{r.run_id:>4} | {r.seed:>6} | {r.final_distance:>10.2f} | "
              f"{r.final_penalty:>10.2f} | {r.pareto_size:>6} | {r.runtime:>8.2f}")
    
    print(f"{'='*60}\n")


def save_benchmark_report(stats: BenchmarkStats, output_path: str):
    """
    保存基准测试报告到文本文件
    
    Args:
        stats: 统计结果
        output_path: 输出文件路径
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(f"基准测试报告 - {stats.instance_name}\n")
        f.write(f"{'='*60}\n\n")
        f.write(f"运行次数: {stats.num_runs}\n\n")
        
        f.write("【总行驶距离】\n")
        f.write(f"  平均值: {stats.dist_mean:.2f}\n")
        f.write(f"  标准差: {stats.dist_std:.2f}\n")
        f.write(f"  范围: [{stats.dist_min:.2f}, {stats.dist_max:.2f}]\n")
        f.write(f"  变异系数: {(stats.dist_std/stats.dist_mean*100):.2f}%\n\n")
        
        f.write("【时间窗惩罚】\n")
        f.write(f"  平均值: {stats.penalty_mean:.2f}\n")
        f.write(f"  标准差: {stats.penalty_std:.2f}\n")
        f.write(f"  范围: [{stats.penalty_min:.2f}, {stats.penalty_max:.2f}]\n")
        f.write(f"  变异系数: {(stats.penalty_std/stats.penalty_mean*100):.2f}%\n\n")
        
        f.write("【各次运行详情】\n")
        f.write(f"{'Run':>4} | {'Seed':>6} | {'Distance':>10} | {'Penalty':>10} | {'Pareto':>6} | {'Time(s)':>8}\n")
        f.write("-" * 70 + "\n")
        for r in stats.all_results:
            f.write(f"{r.run_id:>4} | {r.seed:>6} | {r.final_distance:>10.2f} | "
                   f"{r.final_penalty:>10.2f} | {r.pareto_size:>6} | {r.runtime:>8.2f}\n")
    
    print(f"报告已保存到: {output_path}")


def benchmark_instance(
    instance_name: str,
    num_runs: int = 5,
    pop_size: int = 100,
    max_generations: int = 100,
    save_report: bool = True,
    output_dir: str = "results/benchmark"
) -> BenchmarkStats:
    """
    对指定算例进行基准测试（完整流程）
    
    Args:
        instance_name: 算例名称（如 'pr01'）
        num_runs: 运行次数
        pop_size: 种群大小
        max_generations: 最大代数
        save_report: 是否保存报告
        output_dir: 报告输出目录
    
    Returns:
        统计结果
    """
    import os
    from .instances import load_instance
    
    # 加载算例
    instance = load_instance(instance_name)
    objectives = Objectives(instance)
    
    # 多次运行
    results = run_nsga2_multiple_times(
        instance, objectives,
        num_runs=num_runs,
        pop_size=pop_size,
        max_generations=max_generations
    )
    
    # 计算统计
    stats = calculate_statistics(results, instance_name)
    
    # 打印报告
    print_benchmark_report(stats)
    
    # 保存报告
    if save_report:
        os.makedirs(output_dir, exist_ok=True)
        report_path = os.path.join(output_dir, f"{instance_name}_benchmark_{num_runs}runs.txt")
        save_benchmark_report(stats, report_path)
    
    return stats


def interactive_benchmark():
    """
    交互式基准测试
    引导用户选择算例、运行次数和迭代次数
    """
    import argparse
    import sys
    import os
    
    # 确保可以导入其他模块
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    from utils.instances import list_available_instances, select_instance_interactive
    
    # 解析命令行参数
    parser = argparse.ArgumentParser(
        description='NSGA-II 基准评估工具 - 多次运行求平均值',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  python -m utils.benchmark                    # 交互模式
  python -m utils.benchmark --instance pr01    # 指定算例
  python -m utils.benchmark --runs 10 --gens 100 # 10次运行，100代
        """
    )
    
    parser.add_argument('--instance', type=str, default=None,
                       help='算例名称 (例如: pr01)，不指定则交互选择')
    parser.add_argument('--select', action='store_true',
                       help='强制交互选择算例')
    parser.add_argument('--runs', type=int, default=None,
                       help='运行次数 (默认: 交互输入)')
    parser.add_argument('--gens', type=int, default=None,
                       help='每代迭代次数 (默认: 交互输入)')
    parser.add_argument('--pop-size', type=int, default=100,
                       help='种群大小 (默认: 100)')
    parser.add_argument('--output-dir', type=str, default='results/benchmark',
                       help='报告输出目录 (默认: results/benchmark)')
    parser.add_argument('--quick', action='store_true',
                       help='快速模式：3次运行，50代')
    
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("NSGA-II 基准评估工具")
    print("="*60)
    print("多次运行求平均值，评估算法稳定性")
    print("="*60 + "\n")
    
    # 快速模式
    if args.quick:
        args.runs = 3
        args.gens = 50
        print("[快速模式] 运行次数: 3, 迭代次数: 50\n")
    
    # 选择算例
    if args.select or args.instance is None:
        instance_name = select_instance_interactive()
    else:
        instance_name = args.instance
        # 验证算例存在
        available = list_available_instances()
        if instance_name not in available:
            print(f"错误: 找不到算例 '{instance_name}'")
            print(f"可用算例: {', '.join(available)}")
            sys.exit(1)
    
    print(f"\n选定算例: {instance_name}\n")
    
    # 输入运行次数
    if args.runs is not None:
        num_runs = args.runs
        print(f"运行次数: {num_runs} (命令行指定)")
    else:
        while True:
            try:
                user_input = input("请输入运行次数 (默认5): ").strip()
                if user_input == "":
                    num_runs = 5
                    break
                num_runs = int(user_input)
                if num_runs >= 1:
                    break
                else:
                    print("请输入正整数")
            except ValueError:
                print("请输入有效的数字")
        print(f"运行次数: {num_runs}\n")
    
    # 输入迭代次数
    if args.gens is not None:
        max_gens = args.gens
        print(f"迭代次数: {max_gens} (命令行指定)")
    else:
        while True:
            try:
                user_input = input("请输入迭代次数 (默认100): ").strip()
                if user_input == "":
                    max_gens = 100
                    break
                max_gens = int(user_input)
                if max_gens >= 10:
                    break
                else:
                    print("请输入至少10代")
            except ValueError:
                print("请输入有效的数字")
        print(f"迭代次数: {max_gens}\n")
    
    # 显示配置摘要
    print("="*60)
    print("评估配置")
    print("="*60)
    print(f"算例: {instance_name}")
    print(f"运行次数: {num_runs}")
    print(f"种群大小: {args.pop_size}")
    print(f"迭代次数: {max_gens}")
    print(f"输出目录: {args.output_dir}")
    print("="*60)
    
    # 确认运行
    confirm = input("\n确认开始运行? (Y/n): ").strip().lower()
    if confirm not in ['', 'y', 'yes']:
        print("已取消")
        sys.exit(0)
    
    print("\n")
    
    # 开始基准测试
    from utils import benchmark_instance
    
    stats = benchmark_instance(
        instance_name=instance_name,
        num_runs=num_runs,
        pop_size=args.pop_size,
        max_generations=max_gens,
        save_report=True,
        output_dir=args.output_dir
    )
    
    print("\n" + "="*60)
    print("基准测试完成！")
    print(f"报告保存位置: {args.output_dir}/{instance_name}_benchmark_{num_runs}runs.txt")
    print("="*60 + "\n")
    
    return stats


if __name__ == "__main__":
    interactive_benchmark()
