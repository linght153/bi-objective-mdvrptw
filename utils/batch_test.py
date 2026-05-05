# -*- coding: utf-8 -*-
"""
批量测试框架
支持多算例自动运行、结果汇总、对比分析
"""
import os
import sys
import time
import json
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime

# 确保可以导入项目根目录的模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import Instance, Objectives


@dataclass
class InstanceResult:
    """单个算例的测试结果"""
    instance_name: str
    num_customers: int
    num_depots: int

    # 最佳目标值
    best_distance: float
    best_penalty: float

    # Pareto 前沿信息
    pareto_size: int
    pareto_distance_range: tuple  # (min, max)
    pareto_penalty_range: tuple   # (min, max)

    # 运行信息
    runtime: float
    generations: int
    final_pop_size: int

    # 解集文件路径
    solutions_file: str


@dataclass
class BatchConfig:
    """批量测试配置"""
    instances: List[str] = None          # 算例列表，None 表示全部
    pop_size: int = 100                  # 种群大小
    max_generations: int = 100           # 最大代数
    num_runs: int = 1                    # 每个算例运行次数
    seeds: List[int] = None              # 随机种子列表

    # 算法配置
    use_local_search: bool = True
    use_adaptive_params: bool = True
    adaptive_strategy: str = 'cosine'
    truncation_strategy: str = 'hybrid'

    # 输出配置
    output_dir: str = "results/batch"
    save_solutions: bool = True
    verbose: bool = True


class BatchTester:
    """批量测试器"""

    def __init__(self, config: BatchConfig):
        """
        初始化批量测试器

        Args:
            config: 批量测试配置
        """
        self.config = config
        self.results: List[InstanceResult] = []

        # 创建输出目录
        os.makedirs(config.output_dir, exist_ok=True)

    def run(self) -> List[InstanceResult]:
        """
        运行批量测试

        Returns:
            测试结果列表
        """
        from utils.instances import list_available_instances

        # 获取算例列表
        if self.config.instances:
            instances = self.config.instances
        else:
            instances = list_available_instances()

        if not instances:
            print("错误: 找不到任何算例")
            return []

        print("\n" + "=" * 70)
        print("批量测试框架")
        print("=" * 70)
        print(f"算例数量: {len(instances)}")
        print(f"种群大小: {self.config.pop_size}")
        print(f"最大代数: {self.config.max_generations}")
        print(f"运行次数: {self.config.num_runs}")
        print(f"自适应参数: {self.config.adaptive_strategy if self.config.use_adaptive_params else '固定'}")
        print(f"裁剪策略: {self.config.truncation_strategy}")
        print("=" * 70)

        self.results = []

        for i, instance_name in enumerate(instances, 1):
            print(f"\n[{i}/{len(instances)}] 测试算例: {instance_name}")
            print("-" * 50)

            try:
                result = self._test_instance(instance_name)
                self.results.append(result)
            except Exception as e:
                print(f"错误: {instance_name} 测试失败 - {e}")
                import traceback
                traceback.print_exc()

        # 生成汇总报告
        self._generate_report()

        return self.results

    def _test_instance(self, instance_name: str) -> InstanceResult:
        """
        测试单个算例

        Args:
            instance_name: 算例名称

        Returns:
            测试结果
        """
        # 延迟导入避免循环依赖
        from algorithm import NSGA2Solver, InitialSolutionGenerator
        from utils.instances import load_instance
        from utils.solution_io import save_solutions, generate_solution_filename

        # 加载算例
        instance = load_instance(instance_name)
        objectives = Objectives(instance)

        # 确定种子
        seeds = self.config.seeds or [42]
        if len(seeds) < self.config.num_runs:
            seeds = seeds * (self.config.num_runs // len(seeds) + 1)

        # 运行求解
        all_pareto_solutions = []
        total_runtime = 0

        for run_idx in range(self.config.num_runs):
            seed = seeds[run_idx]

            if self.config.num_runs > 1:
                print(f"\n  运行 {run_idx + 1}/{self.config.num_runs} (种子={seed})")

            # 创建求解器
            solver = NSGA2Solver(
                instance, objectives,
                pop_size=self.config.pop_size,
                max_generations=self.config.max_generations,
                use_local_search=self.config.use_local_search,
                use_adaptive_params=self.config.use_adaptive_params,
                adaptive_strategy=self.config.adaptive_strategy,
                truncation_strategy=self.config.truncation_strategy
            )

            # 生成初始解
            generator = InitialSolutionGenerator(instance, objectives, random_seed=seed)
            initial_solutions = generator.generate_all(num_per_strategy=5)

            # 运行优化
            start_time = time.time()
            pareto_front = solver.evolve(initial_solutions)
            runtime = time.time() - start_time

            total_runtime += runtime
            all_pareto_solutions.extend(pareto_front)

            if self.config.verbose:
                print(f"    Pareto解: {len(pareto_front)}, 时间: {runtime:.2f}s")

        # 合并所有运行的 Pareto 解
        from utils import remove_duplicates
        all_pareto_solutions = remove_duplicates(all_pareto_solutions)

        # 重新计算 Pareto 前沿
        objectives = Objectives(instance)
        pareto_set = objectives.get_pareto_front(all_pareto_solutions)

        # 计算统计信息
        f1_values = [s.total_distance for s in pareto_set]
        f2_values = [s.total_tw_penalty for s in pareto_set]

        # 保存解集
        solutions_file = ""
        if self.config.save_solutions and pareto_set:
            solutions_file = generate_solution_filename(
                instance_name, self.config.output_dir, "pareto"
            )
            save_solutions(pareto_set, solutions_file, metadata={
                'num_runs': self.config.num_runs,
                'total_runtime': total_runtime
            })

        # 构建结果
        result = InstanceResult(
            instance_name=instance_name,
            num_customers=instance.num_customers,
            num_depots=instance.num_depots,
            best_distance=min(f1_values),
            best_penalty=min(f2_values),
            pareto_size=len(pareto_set),
            pareto_distance_range=(min(f1_values), max(f1_values)),
            pareto_penalty_range=(min(f2_values), max(f2_values)),
            runtime=total_runtime,
            generations=self.config.max_generations,
            final_pop_size=len(all_pareto_solutions),
            solutions_file=solutions_file
        )

        print(f"\n  结果汇总:")
        print(f"    最佳距离: {result.best_distance:.2f}")
        print(f"    最佳惩罚: {result.best_penalty:.2f}")
        print(f"    Pareto解数: {result.pareto_size}")
        print(f"    总运行时间: {result.runtime:.2f}s")

        return result

    def _generate_report(self):
        """生成汇总报告"""
        if not self.results:
            return

        # 文本报告
        report_path = os.path.join(self.config.output_dir, "batch_report.txt")
        self._save_text_report(report_path)

        # JSON 报告
        json_path = os.path.join(self.config.output_dir, "batch_report.json")
        self._save_json_report(json_path)

        # 打印汇总
        self._print_summary()

    def _save_text_report(self, filepath: str):
        """保存文本格式报告"""
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("批量测试报告\n")
            f.write("=" * 80 + "\n\n")

            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"算例数量: {len(self.results)}\n")
            f.write(f"种群大小: {self.config.pop_size}\n")
            f.write(f"最大代数: {self.config.max_generations}\n\n")

            # 汇总表格
            f.write("-" * 80 + "\n")
            f.write(f"{'算例':<12} {'客户':>6} {'车场':>6} {'最佳距离':>12} {'最佳惩罚':>12} "
                    f"{'Pareto':>8} {'时间(s)':>10}\n")
            f.write("-" * 80 + "\n")

            for r in self.results:
                f.write(f"{r.instance_name:<12} {r.num_customers:>6} {r.num_depots:>6} "
                        f"{r.best_distance:>12.2f} {r.best_penalty:>12.2f} "
                        f"{r.pareto_size:>8} {r.runtime:>10.2f}\n")

            f.write("-" * 80 + "\n\n")

            # 详细信息
            f.write("详细信息\n")
            f.write("=" * 80 + "\n\n")

            for r in self.results:
                f.write(f"算例: {r.instance_name}\n")
                f.write(f"  客户数: {r.num_customers}, 车场数: {r.num_depots}\n")
                f.write(f"  最佳距离: {r.best_distance:.2f}\n")
                f.write(f"  最佳惩罚: {r.best_penalty:.2f}\n")
                f.write(f"  Pareto前沿大小: {r.pareto_size}\n")
                f.write(f"  距离范围: [{r.pareto_distance_range[0]:.2f}, {r.pareto_distance_range[1]:.2f}]\n")
                f.write(f"  惩罚范围: [{r.pareto_penalty_range[0]:.2f}, {r.pareto_penalty_range[1]:.2f}]\n")
                f.write(f"  运行时间: {r.runtime:.2f}s\n")
                if r.solutions_file:
                    f.write(f"  解集文件: {r.solutions_file}\n")
                f.write("\n")

        print(f"\n文本报告已保存: {filepath}")

    def _save_json_report(self, filepath: str):
        """保存 JSON 格式报告"""
        report = {
            'timestamp': datetime.now().isoformat(),
            'config': {
                'pop_size': self.config.pop_size,
                'max_generations': self.config.max_generations,
                'num_runs': self.config.num_runs,
                'use_local_search': self.config.use_local_search,
                'use_adaptive_params': self.config.use_adaptive_params,
                'adaptive_strategy': self.config.adaptive_strategy,
                'truncation_strategy': self.config.truncation_strategy
            },
            'results': []
        }

        for r in self.results:
            report['results'].append({
                'instance_name': r.instance_name,
                'num_customers': r.num_customers,
                'num_depots': r.num_depots,
                'best_distance': r.best_distance,
                'best_penalty': r.best_penalty,
                'pareto_size': r.pareto_size,
                'pareto_distance_range': list(r.pareto_distance_range),
                'pareto_penalty_range': list(r.pareto_penalty_range),
                'runtime': r.runtime,
                'solutions_file': r.solutions_file
            })

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        print(f"JSON报告已保存: {filepath}")

    def _print_summary(self):
        """打印汇总信息"""
        print("\n" + "=" * 70)
        print("批量测试汇总")
        print("=" * 70)

        print(f"\n{'算例':<12} {'客户':>6} {'最佳距离':>12} {'最佳惩罚':>12} {'Pareto':>8}")
        print("-" * 55)

        for r in self.results:
            print(f"{r.instance_name:<12} {r.num_customers:>6} "
                  f"{r.best_distance:>12.2f} {r.best_penalty:>12.2f} {r.pareto_size:>8}")

        print("-" * 55)

        # 汇总统计
        total_time = sum(r.runtime for r in self.results)
        avg_distance = sum(r.best_distance for r in self.results) / len(self.results)
        avg_penalty = sum(r.best_penalty for r in self.results) / len(self.results)

        print(f"\n总运行时间: {total_time:.2f}s")
        print(f"平均最佳距离: {avg_distance:.2f}")
        print(f"平均最佳惩罚: {avg_penalty:.2f}")
        print(f"\n结果已保存到: {self.config.output_dir}")


def run_batch_test(instances: List[str] = None,
                   pop_size: int = 100,
                   max_generations: int = 100,
                   output_dir: str = "results/batch",
                   **kwargs) -> List[InstanceResult]:
    """
    便捷函数：运行批量测试

    Args:
        instances: 算例列表，None 表示全部
        pop_size: 种群大小
        max_generations: 最大代数
        output_dir: 输出目录
        **kwargs: 其他配置参数

    Returns:
        测试结果列表
    """
    config = BatchConfig(
        instances=instances,
        pop_size=pop_size,
        max_generations=max_generations,
        output_dir=output_dir,
        **kwargs
    )

    tester = BatchTester(config)
    return tester.run()


# ============================================================
# 多配置对比实验
# ============================================================

@dataclass
class ExperimentConfig:
    """单个实验配置"""
    name: str                           # 配置名称（如 "baseline", "no_local_search"）
    pop_size: int = 100
    max_generations: int = 100
    num_runs: int = 3                   # 多次运行求平均
    seeds: List[int] = None

    use_local_search: bool = True
    use_adaptive_params: bool = True
    adaptive_strategy: str = 'cosine'
    truncation_strategy: str = 'hybrid'

    def to_batch_config(self, instances: List[str] = None,
                        output_dir: str = "results/experiment") -> BatchConfig:
        return BatchConfig(
            instances=instances,
            pop_size=self.pop_size,
            max_generations=self.max_generations,
            num_runs=self.num_runs,
            seeds=self.seeds,
            use_local_search=self.use_local_search,
            use_adaptive_params=self.use_adaptive_params,
            adaptive_strategy=self.adaptive_strategy,
            truncation_strategy=self.truncation_strategy,
            output_dir=os.path.join(output_dir, self.name),
            verbose=False
        )


@dataclass
class ExperimentResult:
    """单个实验配置在单个算例上的结果"""
    config_name: str
    instance_name: str

    # 多次运行的统计
    mean_distance: float
    std_distance: float
    mean_penalty: float
    std_penalty: float
    mean_pareto_size: float
    mean_runtime: float

    # 评估指标
    igd: float = float('inf')
    igd_plus: float = float('inf')
    spacing: float = 0.0
    spread: float = 0.0
    hypervolume: float = 0.0

    # Pareto前沿点（用于后续分析）
    pareto_points: List[Tuple[float, float]] = None


class ExperimentRunner:
    """
    多配置对比实验运行器

    对同一组算例，运行多个算法配置，计算标准评估指标，生成对比报告。
    """

    def __init__(self, configs: List[ExperimentConfig],
                 instances: List[str] = None,
                 output_dir: str = "results/experiment"):
        self.configs = configs
        self.instances = instances
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # results[config_name][instance_name] -> ExperimentResult
        self.results: Dict[str, Dict[str, ExperimentResult]] = {}
        # 参考前沿：多次运行合并后构造
        self._reference_fronts: Dict[str, List[Tuple[float, float]]] = {}

    def run(self):
        """运行全部对比实验"""
        from utils.instances import list_available_instances

        if self.instances is None:
            self.instances = list_available_instances()

        print("\n" + "=" * 70)
        print("多配置对比实验")
        print("=" * 70)
        print(f"配置数量: {len(self.configs)}")
        print(f"算例数量: {len(self.instances)}")
        print(f"输出目录: {self.output_dir}")
        print("=" * 70)

        for config in self.configs:
            print(f"\n{'─' * 50}")
            print(f"配置: {config.name}")
            print(f"  种群={config.pop_size}, 代数={config.max_generations}, "
                  f"运行={config.num_runs}次")
            print(f"  局部搜索={config.use_local_search}, "
                  f"自适应={config.adaptive_strategy if config.use_adaptive_params else 'off'}")
            print(f"  裁剪={config.truncation_strategy}")
            print(f"{'─' * 50}")

            self.results[config.name] = {}

            for inst_name in self.instances:
                result = self._run_single(config, inst_name)
                if result:
                    self.results[config.name][inst_name] = result

        # 构造参考前沿
        self._build_reference_fronts()

        # 计算 IGD 等指标
        self._compute_metrics()

        # 生成报告
        self._generate_reports()

    def _run_single(self, config: ExperimentConfig,
                    instance_name: str) -> Optional[ExperimentResult]:
        """运行单个配置在单个算例上的实验"""
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

        from algorithm import NSGA2Solver, InitialSolutionGenerator
        from utils.instances import load_instance
        from utils import remove_duplicates

        try:
            instance = load_instance(instance_name)
            objectives = Objectives(instance)
        except Exception as e:
            print(f"  [{instance_name}] 加载失败: {e}")
            return None

        seeds = config.seeds or [42, 123, 456, 789, 999][:config.num_runs]
        if len(seeds) < config.num_runs:
            seeds = seeds * (config.num_runs // len(seeds) + 1)

        all_pareto_solutions = []
        distances = []
        penalties = []
        runtimes = []
        pareto_sizes = []

        for run_idx in range(config.num_runs):
            seed = seeds[run_idx]

            solver = NSGA2Solver(
                instance, objectives,
                pop_size=config.pop_size,
                max_generations=config.max_generations,
                use_local_search=config.use_local_search,
                use_adaptive_params=config.use_adaptive_params,
                adaptive_strategy=config.adaptive_strategy,
                truncation_strategy=config.truncation_strategy
            )

            generator = InitialSolutionGenerator(instance, objectives, random_seed=seed)
            initial_solutions = generator.generate_all(num_per_strategy=5)

            import time
            start = time.time()
            pareto_front = solver.evolve(initial_solutions)
            runtime = time.time() - start

            distances.append(min(s.total_distance for s in pareto_front))
            penalties.append(min(s.total_tw_penalty for s in pareto_front))
            pareto_sizes.append(len(pareto_front))
            runtimes.append(runtime)

            all_pareto_solutions.extend(pareto_front)

        # 合并去重，提取Pareto前沿
        all_pareto_solutions = remove_duplicates(all_pareto_solutions)
        objectives_fresh = Objectives(instance)
        pareto_set = objectives_fresh.get_pareto_front(all_pareto_solutions)
        pareto_points = [(s.total_distance, s.total_tw_penalty) for s in pareto_set]

        import statistics
        result = ExperimentResult(
            config_name=config.name,
            instance_name=instance_name,
            mean_distance=statistics.mean(distances),
            std_distance=statistics.stdev(distances) if len(distances) > 1 else 0,
            mean_penalty=statistics.mean(penalties),
            std_penalty=statistics.stdev(penalties) if len(penalties) > 1 else 0,
            mean_pareto_size=statistics.mean(pareto_sizes),
            mean_runtime=statistics.mean(runtimes),
            pareto_points=pareto_points
        )

        print(f"  [{instance_name}] dist={result.mean_distance:.1f}±{result.std_distance:.1f}, "
              f"pen={result.mean_penalty:.1f}±{result.std_penalty:.1f}, "
              f"pareto={result.mean_pareto_size:.0f}, {result.mean_runtime:.1f}s")

        return result

    def _build_reference_fronts(self):
        """为每个算例构造参考前沿（合并所有配置的Pareto前沿）"""
        from .metrics import compute_reference_front

        for inst_name in self.instances:
            all_points = []
            for config_name in self.results:
                r = self.results[config_name].get(inst_name)
                if r and r.pareto_points:
                    all_points.append(r.pareto_points)
            if all_points:
                self._reference_fronts[inst_name] = compute_reference_front(all_points)

    def _compute_metrics(self):
        """为每个结果计算评估指标"""
        from .metrics import evaluate_pareto

        for config_name in self.results:
            for inst_name, result in self.results[config_name].items():
                ref = self._reference_fronts.get(inst_name)
                if result.pareto_points:
                    m = evaluate_pareto(result.pareto_points, ref)
                    result.igd = m.get('igd', float('inf'))
                    result.igd_plus = m.get('igd_plus', float('inf'))
                    result.spacing = m.get('spacing', 0)
                    result.spread = m.get('spread', 0)
                    result.hypervolume = m.get('hypervolume', 0)

    def _generate_reports(self):
        """生成对比报告"""
        self._save_text_report()
        self._save_csv_report()
        self._print_summary()

    def _save_text_report(self):
        """保存文本格式对比报告"""
        filepath = os.path.join(self.output_dir, "experiment_report.txt")
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("=" * 90 + "\n")
            f.write("多配置对比实验报告\n")
            f.write("=" * 90 + "\n\n")

            # 配置信息
            f.write("实验配置:\n")
            for c in self.configs:
                f.write(f"  [{c.name}] pop={c.pop_size}, gen={c.max_generations}, "
                        f"runs={c.num_runs}, ls={c.use_local_search}, "
                        f"adaptive={c.adaptive_strategy if c.use_adaptive_params else 'off'}, "
                        f"trunc={c.truncation_strategy}\n")
            f.write("\n")

            # 按算例输出对比表
            for inst_name in self.instances:
                f.write(f"{'─' * 90}\n")
                f.write(f"算例: {inst_name}\n")
                f.write(f"{'─' * 90}\n")

                # 表头
                header = (f"{'Config':<20} {'Dist':>10} {'Penalty':>10} "
                          f"{'Pareto':>7} {'IGD':>10} {'Spacing':>9} "
                          f"{'Spread':>9} {'HV':>12} {'Time':>8}")
                f.write(header + "\n")
                f.write("-" * 90 + "\n")

                for config_name in self.results:
                    r = self.results[config_name].get(inst_name)
                    if r:
                        f.write(f"{config_name:<20} "
                                f"{r.mean_distance:>10.2f} "
                                f"{r.mean_penalty:>10.2f} "
                                f"{r.mean_pareto_size:>7.1f} "
                                f"{r.igd:>10.4f} "
                                f"{r.spacing:>9.2f} "
                                f"{r.spread:>9.4f} "
                                f"{r.hypervolume:>12.0f} "
                                f"{r.mean_runtime:>8.1f}\n")
                f.write("\n")

            # 汇总：各配置在所有算例上的平均指标
            f.write(f"{'=' * 90}\n")
            f.write("汇总（各配置在所有算例上的平均）\n")
            f.write(f"{'=' * 90}\n")

            header = (f"{'Config':<20} {'Avg IGD':>10} {'Avg Spacing':>12} "
                      f"{'Avg Spread':>11} {'Avg HV':>12} {'Avg Pareto':>11}")
            f.write(header + "\n")
            f.write("-" * 90 + "\n")

            for config_name in self.results:
                results = [r for r in self.results[config_name].values() if r]
                if results:
                    avg_igd = sum(r.igd for r in results) / len(results)
                    avg_spacing = sum(r.spacing for r in results) / len(results)
                    avg_spread = sum(r.spread for r in results) / len(results)
                    avg_hv = sum(r.hypervolume for r in results) / len(results)
                    avg_pareto = sum(r.mean_pareto_size for r in results) / len(results)

                    f.write(f"{config_name:<20} "
                            f"{avg_igd:>10.4f} "
                            f"{avg_spacing:>12.2f} "
                            f"{avg_spread:>11.4f} "
                            f"{avg_hv:>12.0f} "
                            f"{avg_pareto:>11.1f}\n")

        print(f"\n文本报告已保存: {filepath}")

    def _save_csv_report(self):
        """保存 CSV 格式（方便后续画图）"""
        filepath = os.path.join(self.output_dir, "experiment_results.csv")
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("config,instance,mean_distance,std_distance,"
                    "mean_penalty,std_penalty,mean_pareto_size,"
                    "igd,igd_plus,spacing,spread,hypervolume,runtime\n")
            for config_name in self.results:
                for inst_name, r in self.results[config_name].items():
                    f.write(f"{config_name},{inst_name},"
                            f"{r.mean_distance:.2f},{r.std_distance:.2f},"
                            f"{r.mean_penalty:.2f},{r.std_penalty:.2f},"
                            f"{r.mean_pareto_size:.1f},"
                            f"{r.igd:.6f},{r.igd_plus:.6f},"
                            f"{r.spacing:.4f},{r.spread:.6f},"
                            f"{r.hypervolume:.0f},{r.mean_runtime:.2f}\n")
        print(f"CSV报告已保存: {filepath}")

    def _print_summary(self):
        """打印汇总信息"""
        print("\n" + "=" * 70)
        print("实验汇总")
        print("=" * 70)

        # 表头
        print(f"\n{'Config':<20} {'Avg IGD':>10} {'Avg Spacing':>12} "
              f"{'Avg Spread':>11} {'Avg HV':>12}")
        print("-" * 70)

        for config_name in self.results:
            results = [r for r in self.results[config_name].values() if r]
            if results:
                avg_igd = sum(r.igd for r in results) / len(results)
                avg_spacing = sum(r.spacing for r in results) / len(results)
                avg_spread = sum(r.spread for r in results) / len(results)
                avg_hv = sum(r.hypervolume for r in results) / len(results)

                print(f"{config_name:<20} "
                      f"{avg_igd:>10.4f} "
                      f"{avg_spacing:>12.2f} "
                      f"{avg_spread:>11.4f} "
                      f"{avg_hv:>12.0f}")

        print("-" * 70)
        print(f"\n结果已保存到: {self.output_dir}")


def run_experiment(configs: List[ExperimentConfig],
                   instances: List[str] = None,
                   output_dir: str = "results/experiment"):
    """
    便捷函数：运行多配置对比实验
    """
    runner = ExperimentRunner(configs, instances, output_dir)
    runner.run()
    return runner


def generate_default_experiments() -> List[ExperimentConfig]:
    """
    生成默认的对比实验配置集

    包含 5 个配置，用于系统评估各组件贡献：
    1. 完整算法（baseline）
    2. 禁用局部搜索
    3. 禁用自适应参数
    4. 固定参数 + 无局部搜索（最简配置）
    5. 不同裁剪策略
    """
    return [
        ExperimentConfig(
            name="full_algorithm",
            pop_size=80, max_generations=50, num_runs=3,
            use_local_search=True, use_adaptive_params=True,
            adaptive_strategy='cosine', truncation_strategy='hybrid'
        ),
        ExperimentConfig(
            name="no_local_search",
            pop_size=80, max_generations=50, num_runs=3,
            use_local_search=False, use_adaptive_params=True,
            adaptive_strategy='cosine', truncation_strategy='hybrid'
        ),
        ExperimentConfig(
            name="no_adaptive",
            pop_size=80, max_generations=50, num_runs=3,
            use_local_search=True, use_adaptive_params=False,
            truncation_strategy='hybrid'
        ),
        ExperimentConfig(
            name="baseline_minimal",
            pop_size=80, max_generations=50, num_runs=3,
            use_local_search=False, use_adaptive_params=False,
            truncation_strategy='crowding'
        ),
        ExperimentConfig(
            name="diversity_truncation",
            pop_size=80, max_generations=50, num_runs=3,
            use_local_search=True, use_adaptive_params=True,
            adaptive_strategy='cosine', truncation_strategy='diversity'
        ),
    ]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description='批量测试框架 - 多算例自动运行',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  python -m utils.batch_test                           # 测试所有算例
  python -m utils.batch_test --instances pr01 pr02     # 测试指定算例
  python -m utils.batch_test --quick                   # 快速模式
  python -m utils.batch_test --pop-size 200 --gens 200 # 自定义参数
        """
    )

    parser.add_argument('--instances', nargs='+', default=None,
                       help='算例列表（默认全部）')
    parser.add_argument('--pop-size', type=int, default=100,
                       help='种群大小 (默认: 100)')
    parser.add_argument('--gens', type=int, default=100,
                       help='最大代数 (默认: 100)')
    parser.add_argument('--output-dir', type=str, default='results/batch',
                       help='输出目录')
    parser.add_argument('--quick', action='store_true',
                       help='快速模式: 3个算例, 50代')
    parser.add_argument('--no-local-search', action='store_true',
                       help='禁用局部搜索')
    parser.add_argument('--no-adaptive', action='store_true',
                       help='禁用自适应参数')
    parser.add_argument('--experiment', action='store_true',
                       help='运行多配置对比实验')
    parser.add_argument('--plot-csv', type=str, default=None,
                       help='从CSV文件生成实验对比图表')

    args = parser.parse_args()

    # 从CSV生成图表
    if args.plot_csv:
        from visualization.plot_experiment import plot_experiment_comparison
        plot_experiment_comparison(args.plot_csv, show=False)
        sys.exit(0)

    # 多配置对比实验
    if args.experiment:
        configs = generate_default_experiments()
        instances = args.instances or list_available_instances()[:3]
        run_experiment(configs, instances, args.output_dir)
        sys.exit(0)

    # 快速模式
    if args.quick:
        instances = list_available_instances()[:3]
        max_gen = 50
    else:
        instances = args.instances
        max_gen = args.gens

    # 运行批量测试
    results = run_batch_test(
        instances=instances,
        pop_size=args.pop_size,
        max_generations=max_gen,
        output_dir=args.output_dir,
        use_local_search=not args.no_local_search,
        use_adaptive_params=not args.no_adaptive
    )
