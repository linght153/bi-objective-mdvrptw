# -*- coding: utf-8 -*-
"""
Pareto前沿可视化
绘制双目标优化的Pareto前沿
"""
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Tuple

from model import Solution, Objectives


def plot_pareto_front(solutions: List[Solution],
                      title: str = "Pareto Front",
                      xlabel: str = "Total Distance",
                      ylabel: str = "Time Window Penalty",
                      figsize: tuple = (10, 8),
                      highlight_best: bool = True,
                      show_ideal: bool = True,
                      save_path: str = None,
                      show: bool = True):
    """
    绘制Pareto前沿散点图

    Args:
        solutions: 解对象列表
        title: 图表标题
        xlabel: X轴标签（通常是目标1：距离）
        ylabel: Y轴标签（通常是目标2：时间窗惩罚）
        figsize: 图表尺寸
        highlight_best: 是否高亮显示极端解
        show_ideal: 是否显示理想点
        save_path: 保存路径（可选）
        show: 是否显示图表
    """
    if not solutions:
        print("No solutions to plot!")
        return

    # 提取目标值
    f1_values = [sol.total_distance for sol in solutions]
    f2_values = [sol.total_tw_penalty for sol in solutions]

    fig, ax = plt.subplots(figsize=figsize)

    # 绘制所有解
    ax.scatter(f1_values, f2_values, s=80, c='#3498db',
               alpha=0.6, edgecolors='black', linewidths=1,
               label='Solutions', zorder=3)

    # 高亮显示Pareto前沿（非支配解）
    obj_manager = Objectives(solutions[0].instance)
    pareto_solutions = obj_manager.get_pareto_front(solutions)

    if pareto_solutions:
        pareto_f1 = [sol.total_distance for sol in pareto_solutions]
        pareto_f2 = [sol.total_tw_penalty for sol in pareto_solutions]

        # 按f1排序，绘制连线
        sorted_points = sorted(zip(pareto_f1, pareto_f2), key=lambda x: x[0])
        sorted_f1, sorted_f2 = zip(*sorted_points) if sorted_points else ([], [])

        ax.scatter(pareto_f1, pareto_f2, s=150, c='#e74c3c',
                   marker='D', edgecolors='black', linewidths=1.5,
                   alpha=0.7,  # 降低透明度，让底层蓝色点可见
                   label='Pareto Front', zorder=4)

        if len(sorted_f1) > 1:
            ax.plot(sorted_f1, sorted_f2, 'r--', alpha=0.5, linewidth=1.5,
                    label='Pareto Curve', zorder=2)

    # 高亮最佳解
    if highlight_best and solutions:
        # 最小距离解
        best_dist_sol = min(solutions, key=lambda s: s.total_distance)
        ax.scatter(best_dist_sol.total_distance, best_dist_sol.total_tw_penalty,
                   s=200, c='#2ecc71', marker='*', edgecolors='black',
                   linewidths=2, label='Min Distance', zorder=5)

        # 最小惩罚解
        best_tw_sol = min(solutions, key=lambda s: s.total_tw_penalty)
        ax.scatter(best_tw_sol.total_distance, best_tw_sol.total_tw_penalty,
                   s=200, c='#f39c12', marker='*', edgecolors='black',
                   linewidths=2, label='Min TW Penalty', zorder=5)

    # 显示理想点
    if show_ideal and solutions:
        ideal_f1 = min(f1_values)
        ideal_f2 = min(f2_values)
        ax.scatter(ideal_f1, ideal_f2, s=300, c='none',
                   marker='o', edgecolors='purple', linewidths=3,
                   label='Ideal Point', zorder=1)

        # 添加理想点标注
        ax.annotate('Ideal Point', (ideal_f1, ideal_f2),
                    xytext=(10, 10), textcoords='offset points',
                    fontsize=10, color='purple',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                              edgecolor='purple', alpha=0.7))

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Pareto front plot saved to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_convergence(solutions_history: List[List[Solution]],
                     metric: str = 'hypervolume',
                     reference_point: Tuple[float, float] = None,
                     title: str = "Convergence Curve",
                     figsize: tuple = (10, 6),
                     save_path: str = None,
                     show: bool = True):
    """
    绘制收敛曲线

    Args:
        solutions_history: 每代的解集列表
        metric: 评估指标 ('hypervolume', 'num_pareto', 'best_distance', 'best_penalty')
        reference_point: Hypervolume计算的参考点
        title: 图表标题
        figsize: 图表尺寸
        save_path: 保存路径（可选）
        show: 是否显示图表
    """
    generations = list(range(len(solutions_history)))
    values = []

    for gen_solutions in solutions_history:
        if not gen_solutions:
            values.append(0)
            continue

        if metric == 'hypervolume':
            # 简化的Hypervolume计算（矩形面积和）
            if reference_point is None:
                ref_f1 = max(s.total_distance for s in gen_solutions) * 1.1
                ref_f2 = max(s.total_tw_penalty for s in gen_solutions) * 1.1
            else:
                ref_f1, ref_f2 = reference_point

            obj_manager = Objectives(gen_solutions[0].instance)
            pareto = obj_manager.get_pareto_front(gen_solutions)

            if pareto:
                # 计算支配区域的面积（近似HV）
                hv = 0.0
                sorted_pareto = sorted(pareto, key=lambda s: s.total_distance)
                for i, sol in enumerate(sorted_pareto):
                    width = ref_f1 - sol.total_distance
                    height = ref_f2 - sol.total_tw_penalty
                    hv += width * height / len(sorted_pareto)
                values.append(hv)
            else:
                values.append(0)

        elif metric == 'num_pareto':
            obj_manager = Objectives(gen_solutions[0].instance)
            pareto = obj_manager.get_pareto_front(gen_solutions)
            values.append(len(pareto))

        elif metric == 'best_distance':
            values.append(min(s.total_distance for s in gen_solutions))

        elif metric == 'best_penalty':
            values.append(min(s.total_tw_penalty for s in gen_solutions))

        else:
            values.append(0)

    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(generations, values, 'b-', linewidth=2, marker='o', markersize=6)
    ax.fill_between(generations, values, alpha=0.3)

    ax.set_xlabel('Generation', fontsize=12)
    ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Convergence plot saved to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_comparison(initial_solutions: List[Solution],
                    final_solutions: List[Solution],
                    title: str = "Initial vs Final Pareto Front",
                    figsize: tuple = (12, 8),
                    save_path: str = None,
                    show: bool = True):
    """
    对比初始解集和最终解集的Pareto前沿

    Args:
        initial_solutions: 初始解集
        final_solutions: 最终解集
        title: 图表标题
        figsize: 图表尺寸
        save_path: 保存路径（可选）
        show: 是否显示图表
    """
    fig, ax = plt.subplots(figsize=figsize)

    # 初始解集
    init_f1 = [sol.total_distance for sol in initial_solutions]
    init_f2 = [sol.total_tw_penalty for sol in initial_solutions]
    ax.scatter(init_f1, init_f2, s=80, c='#3498db',
             alpha=0.5, edgecolors='black', linewidths=1,
             label='Initial Solutions', zorder=3)

    # 初始Pareto前沿
    if initial_solutions:
        obj_manager = Objectives(initial_solutions[0].instance)
        init_pareto = obj_manager.get_pareto_front(initial_solutions)
        if init_pareto:
            pareto_f1 = [sol.total_distance for sol in init_pareto]
            pareto_f2 = [sol.total_tw_penalty for sol in init_pareto]
            ax.scatter(pareto_f1, pareto_f2, s=150, c='blue',
                      marker='D', edgecolors='black', linewidths=1.5,
                      label='Initial Pareto', zorder=4)

    # 最终解集
    final_f1 = [sol.total_distance for sol in final_solutions]
    final_f2 = [sol.total_tw_penalty for sol in final_solutions]
    ax.scatter(final_f1, final_f2, s=80, c='#e74c3c',
             alpha=0.5, edgecolors='black', linewidths=1,
             label='Final Solutions', zorder=3)

    # 最终Pareto前沿
    if final_solutions:
        obj_manager = Objectives(final_solutions[0].instance)
        final_pareto = obj_manager.get_pareto_front(final_solutions)
        if final_pareto:
            pareto_f1 = [sol.total_distance for sol in final_pareto]
            pareto_f2 = [sol.total_tw_penalty for sol in final_pareto]
            ax.scatter(pareto_f1, pareto_f2, s=150, c='red',
                      marker='D', edgecolors='black', linewidths=1.5,
                      label='Final Pareto', zorder=4)

            # 连线
            sorted_points = sorted(zip(pareto_f1, pareto_f2), key=lambda x: x[0])
            if len(sorted_points) > 1:
                sorted_f1, sorted_f2 = zip(*sorted_points)
                ax.plot(sorted_f1, sorted_f2, 'r-', linewidth=2,
                        label='Final Pareto Curve', zorder=2)

    ax.set_xlabel('Total Distance', fontsize=12)
    ax.set_ylabel('Time Window Penalty', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comparison plot saved to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


if __name__ == "__main__":
    # 测试
    import os
    from model import Instance, Objectives
    from algorithm import InitialSolutionGenerator

    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                              "data", "pr01")
    inst = Instance(data_path)
    obj_manager = Objectives(inst, alpha=1.0, beta=3.0)

    generator = InitialSolutionGenerator(inst, obj_manager, random_seed=42)
    solutions = generator.generate_all(num_per_strategy=5)

    print(f"Generated {len(solutions)} solutions")
    print("Plotting Pareto front...")

    plot_pareto_front(solutions, title="Initial Solution Pareto Front")


def _smooth(values: List[float], window: int = 5) -> List[float]:
    """移动平均平滑，保持首尾对齐"""
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    smoothed = np.convolve(values, kernel, mode='valid')
    # 前端用原始值填充
    pad = [values[i] for i in range(window - 1)]
    return pad + smoothed.tolist()


def _calc_improvement(values: List[float], metric: str) -> Tuple[float, str, str]:
    """
    计算改进率和方向符号

    对波动型指标（pareto_size），用极值比较；
    对单调型指标（距离、惩罚），用首尾比较。

    Returns:
        (improvement_pct, arrow_symbol, color_hint)
    """
    if not values or values[0] == 0:
        return 0.0, '', 'gray'
    if metric == 'pareto_size':
        # 正向指标：用峰值 vs 起始值
        peak = max(values)
        base = max(values[0], 1)
        pct = (peak - base) / base * 100
        arrow = '+' if pct >= 0 else ''
        color = 'green' if pct >= 0 else 'red'
    else:
        # 负向指标：越小越好
        pct = (values[0] - values[-1]) / abs(values[0]) * 100
        arrow = '' if pct >= 0 else '+'
        color = 'green' if pct >= 0 else 'red'
    return pct, arrow, color


def _find_steepest_move(generations: List[int],
                        values: List[float],
                        window: int = 3,
                        positive_is_good: bool = False) -> Tuple[int, float, str]:
    """
    找到滑动窗口内变化最显著的位置

    Args:
        positive_is_good: True 表示指标越大越好（如pareto_size），
                          找最大增长；False 表示越小越好，找最大下降。

    Returns:
        (代号, 该代值, 标签文字)
    """
    if len(values) < window + 1:
        mid = len(values) // 2
        return generations[mid], values[mid], 'Key point'
    best_delta = 0
    best_idx = 0
    for i in range(window, len(values)):
        if positive_is_good:
            delta = values[i] - values[i - window]
        else:
            delta = values[i - window] - values[i]
        if delta > best_delta:
            best_delta = delta
            best_idx = i
    if positive_is_good:
        return generations[best_idx], values[best_idx], 'Max growth'
    else:
        return generations[best_idx], values[best_idx], 'Steepest drop'


def plot_convergence_from_history(history: List[dict],
                                    metrics: List[str] = None,
                                    title: str = "NSGA-II Convergence",
                                    figsize: tuple = (14, 10),
                                    save_path: str = None,
                                    show: bool = True):
    """
    从NSGA-II的history数据绘制收敛曲线（增强版）

    增强内容:
      - 移动平均平滑线
      - 各指标改进率百分比标注
      - 最陡下降点标注
      - 收敛区域（末尾20%代的波动带）
      - 底部新增归一化综合改进曲线

    Args:
        history: solver.get_history()返回的字典列表
        metrics: 要绘制的指标列表 ['best_distance', 'best_penalty', 'pareto_size']
        title: 图表标题
        figsize: 图表尺寸
        save_path: 保存路径
        show: 是否显示
    """
    if not history:
        print("No history data to plot!")
        return

    if metrics is None:
        metrics = ['best_distance', 'best_penalty', 'pareto_size']

    generations = [h['generation'] for h in history]
    n = len(generations)

    # 颜色和标签配置
    COLORS = {
        'best_distance': ('#2980b9', '#3498db'),
        'best_penalty':  ('#c0392b', '#e74c3c'),
        'pareto_size':   ('#27ae60', '#2ecc71'),
    }
    LABELS = {
        'best_distance': 'Best Distance',
        'best_penalty':  'Best TW Penalty',
        'pareto_size':   'Pareto Size',
    }

    num_metrics = len(metrics)
    # 最后一行留给综合归一化曲线
    fig, axes = plt.subplots(num_metrics + 1, 1, figsize=figsize, sharex=True)

    for i, metric in enumerate(metrics):
        ax = axes[i]
        values = [h[metric] for h in history]
        dark, light = COLORS.get(metric, ('#2c3e50', '#3498db'))
        label = LABELS.get(metric, metric.replace('_', ' ').title())

        # --- 原始曲线（细线，低透明度） ---
        ax.plot(generations, values, color=light, linewidth=1.5,
                marker='o', markersize=4, alpha=0.5, zorder=2)

        # --- 平滑曲线（粗线） ---
        smooth_win = max(3, n // 10)
        smoothed = _smooth(values, smooth_win)
        ax.plot(generations, smoothed, color=dark, linewidth=2.5,
                label=label, zorder=3)

        # --- 填充区域 ---
        ax.fill_between(generations, values, smoothed, alpha=0.12, color=light, zorder=1)

        # --- 收敛区域（末尾20%代） ---
        tail_start = max(0, int(n * 0.8))
        if n > 5:
            tail_vals = values[tail_start:]
            tail_lo, tail_hi = min(tail_vals), max(tail_vals)
            span = tail_hi - tail_lo if tail_hi != tail_lo else abs(tail_hi) * 0.01
            ax.axhspan(tail_lo - span * 0.1, tail_hi + span * 0.1,
                       alpha=0.06, color='green', zorder=0)
            ax.annotate('Converged', (generations[tail_start], tail_hi),
                        textcoords='offset points', xytext=(5, 8),
                        fontsize=7, color='green', alpha=0.7)

        # --- 最陡变化点标注 ---
        if n > 4:
            pos_good = (metric == 'pareto_size')
            mv_gen, mv_val, mv_label = _find_steepest_move(
                generations, values, window=3, positive_is_good=pos_good)
            ax.annotate(f'{mv_label}\ngen {mv_gen}',
                        (mv_gen, mv_val),
                        textcoords='offset points', xytext=(25, 15),
                        fontsize=7, color=dark,
                        arrowprops=dict(arrowstyle='->', color=dark, lw=1),
                        bbox=dict(boxstyle='round,pad=0.2',
                                  facecolor='white', edgecolor=dark, alpha=0.8))

        # --- 起始 / 结束值标注 ---
        if values:
            ax.annotate(f'Start: {values[0]:.1f}',
                        (generations[0], values[0]),
                        textcoords='offset points', xytext=(30, -15),
                        fontsize=8, ha='center', color=dark,
                        arrowprops=dict(arrowstyle='->', color=dark, lw=0.8))
            ax.annotate(f'End: {values[-1]:.1f}',
                        (generations[-1], values[-1]),
                        textcoords='offset points', xytext=(-30, 12),
                        fontsize=8, ha='center', color=dark,
                        arrowprops=dict(arrowstyle='->', color=dark, lw=0.8))

        # --- 改进率标签 ---
        pct, arrow, clr = _calc_improvement(values, metric)
        ax.text(0.98, 0.08,
                f'{arrow}{abs(pct):.1f}%',
                transform=ax.transAxes, fontsize=10, fontweight='bold',
                ha='right', color=clr,
                bbox=dict(boxstyle='round,pad=0.3',
                          facecolor='white', edgecolor=clr, alpha=0.85))

        ax.set_ylabel(label, fontsize=11)
        ax.legend(loc='upper left', fontsize=9, framealpha=0.9)
        ax.grid(True, alpha=0.25, linestyle='--')

    # ========== 最后一行：归一化综合改进曲线 ==========
    ax_c = axes[num_metrics]
    dist_vals   = [h['best_distance'] for h in history]
    pen_vals    = [h['best_penalty']  for h in history]
    pareto_vals = [h['pareto_size']   for h in history]

    def _norm(vals, invert=False):
        lo, hi = min(vals), max(vals)
        if hi == lo:
            return [0.5] * len(vals)
        r = [(v - lo) / (hi - lo) for v in vals]
        return [1 - v for v in r] if invert else r

    norm_dist   = _norm(dist_vals,   invert=True)   # 越小越好
    norm_pen    = _norm(pen_vals,    invert=True)
    norm_pareto = _norm(pareto_vals)                 # 越大越好

    ax_c.plot(generations, norm_dist,   color='#3498db', lw=1.5, alpha=0.7, label='Dist')
    ax_c.plot(generations, norm_pen,    color='#e74c3c', lw=1.5, alpha=0.7, label='Penalty')
    ax_c.plot(generations, norm_pareto, color='#2ecc71', lw=1.5, alpha=0.7, label='Pareto')

    # 等权综合
    combined = [(d + p + q) / 3 for d, p, q in zip(norm_dist, norm_pen, norm_pareto)]
    ax_c.plot(generations, combined, color='#8e44ad', lw=2.5, ls='--', label='Combined (1:1:1)')
    ax_c.fill_between(generations, combined, alpha=0.12, color='#8e44ad')

    # 加权综合（降低惩罚权重，避免主导）
    # 权重: 距离0.4, 惩罚0.2, pareto0.4
    combined_w = [0.4*d + 0.2*p + 0.4*q for d, p, q in zip(norm_dist, norm_pen, norm_pareto)]
    ax_c.plot(generations, combined_w, color='#f39c12', lw=2.5, ls='-.',
              label='Weighted (0.4:0.2:0.4)')

    # 各指标终值贡献（信息框）
    d_end = norm_dist[-1]
    p_end = norm_pen[-1]
    q_end = norm_pareto[-1]
    total = d_end + p_end + q_end
    if total > 0:
        contrib_text = (
            f"End contributions (equal):\n"
            f"  Dist:    {d_end/total*100:4.1f}%\n"
            f"  Penalty: {p_end/total*100:4.1f}%\n"
            f"  Pareto:  {q_end/total*100:4.1f}%"
        )
        ax_c.text(0.02, 0.95, contrib_text,
                  transform=ax_c.transAxes, fontsize=7, va='top',
                  family='monospace',
                  bbox=dict(boxstyle='round,pad=0.3',
                            facecolor='lightyellow', edgecolor='gray', alpha=0.9))

    # 综合得分改进率
    if combined[0] != 0:
        c_pct = (combined[-1] - combined[0]) / abs(combined[0]) * 100
        c_clr = 'green' if c_pct >= 0 else 'red'
        ax_c.text(0.98, 0.08, f'1:1:1 {c_pct:+.1f}%',
                  transform=ax_c.transAxes, fontsize=9, fontweight='bold',
                  ha='right', color=c_clr,
                  bbox=dict(boxstyle='round,pad=0.2',
                            facecolor='white', edgecolor=c_clr, alpha=0.85))

    ax_c.set_ylabel('Normalized Score', fontsize=11)
    ax_c.set_xlabel('Generation', fontsize=12)
    ax_c.set_ylim(-0.05, 1.05)
    ax_c.legend(loc='lower right', fontsize=7, ncol=3, framealpha=0.9)
    ax_c.grid(True, alpha=0.25, linestyle='--')

    fig.suptitle(title, fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Convergence plot saved to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_dual_axis_convergence(history: List[dict],
                                title: str = "Best Distance & Penalty Convergence",
                                figsize: tuple = (13, 7),
                                save_path: str = None,
                                show: bool = True):
    """
    双轴收敛曲线（增强版）

    增强内容:
      - 距离和惩罚分别用左右Y轴
      - 平滑曲线 + 原始曲线叠加
      - 最陡下降点标注（距离 / 惩罚各一个）
      - 改进率汇总信息框
      - 收敛区域阴影

    Args:
        history: solver.get_history()返回的字典列表
        title: 图表标题
        figsize: 图表尺寸
        save_path: 保存路径
        show: 是否显示
    """
    if not history:
        print("No history data to plot!")
        return

    generations = [h['generation'] for h in history]
    dist_values    = [h['best_distance'] for h in history]
    penalty_values = [h['best_penalty']  for h in history]
    n = len(generations)

    fig, ax1 = plt.subplots(figsize=figsize)

    # ========== 距离 - 左轴 ==========
    color1_dark  = '#1a5276'
    color1_light = '#3498db'
    ax1.set_xlabel('Generation', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Best Distance', color=color1_dark, fontsize=12, fontweight='bold')

    # 原始
    ax1.plot(generations, dist_values, color=color1_light, lw=1.2,
             marker='o', ms=3, alpha=0.4, zorder=2)
    # 平滑
    smooth_win = max(3, n // 10)
    dist_smooth = _smooth(dist_values, smooth_win)
    ax1.plot(generations, dist_smooth, color=color1_dark, lw=2.5,
             label='Best Distance', zorder=3)
    ax1.fill_between(generations, dist_values, dist_smooth,
                     alpha=0.1, color=color1_light, zorder=1)
    ax1.tick_params(axis='y', labelcolor=color1_dark)
    ax1.grid(True, alpha=0.2, linestyle='--')

    # ========== 惩罚 - 右轴 ==========
    ax2 = ax1.twinx()
    color2_dark  = '#922b21'
    color2_light = '#e74c3c'
    ax2.set_ylabel('Best TW Penalty', color=color2_dark, fontsize=12, fontweight='bold')

    ax2.plot(generations, penalty_values, color=color2_light, lw=1.2,
             marker='s', ms=3, alpha=0.4, zorder=2)
    pen_smooth = _smooth(penalty_values, smooth_win)
    ax2.plot(generations, pen_smooth, color=color2_dark, lw=2.5,
             label='Best Penalty', zorder=3)
    ax2.fill_between(generations, penalty_values, pen_smooth,
                     alpha=0.1, color=color2_light, zorder=1)
    ax2.tick_params(axis='y', labelcolor=color2_dark)

    # ========== 最陡下降点标注 ==========
    if n > 4:
        # 距离
        dd_gen, dd_val, dd_lbl = _find_steepest_move(
            generations, dist_values, 3, positive_is_good=False)
        ax1.annotate(f'{dd_lbl}\ngen {dd_gen}',
                     (dd_gen, dd_val),
                     textcoords='offset points', xytext=(30, 20),
                     fontsize=8, color=color1_dark,
                     arrowprops=dict(arrowstyle='->', color=color1_dark, lw=1.2),
                     bbox=dict(boxstyle='round,pad=0.2',
                               facecolor='white', edgecolor=color1_dark, alpha=0.8))
        # 惩罚
        dp_gen, dp_val, dp_lbl = _find_steepest_move(
            generations, penalty_values, 3, positive_is_good=False)
        ax2.annotate(f'{dp_lbl}\ngen {dp_gen}',
                     (dp_gen, dp_val),
                     textcoords='offset points', xytext=(-60, -25),
                     fontsize=8, color=color2_dark,
                     arrowprops=dict(arrowstyle='->', color=color2_dark, lw=1.2),
                     bbox=dict(boxstyle='round,pad=0.2',
                               facecolor='white', edgecolor=color2_dark, alpha=0.8))

    # ========== 起始 / 结束标注 ==========
    ax1.annotate(f'{dist_values[0]:.0f}', (generations[0], dist_values[0]),
                 textcoords='offset points', xytext=(0, 10), ha='center',
                 fontsize=8, color=color1_dark)
    ax1.annotate(f'{dist_values[-1]:.0f}', (generations[-1], dist_values[-1]),
                 textcoords='offset points', xytext=(0, -14), ha='center',
                 fontsize=8, color=color1_dark)
    ax2.annotate(f'{penalty_values[0]:.0f}', (generations[0], penalty_values[0]),
                 textcoords='offset points', xytext=(0, -14), ha='center',
                 fontsize=8, color=color2_dark)
    ax2.annotate(f'{penalty_values[-1]:.0f}', (generations[-1], penalty_values[-1]),
                 textcoords='offset points', xytext=(0, 10), ha='center',
                 fontsize=8, color=color2_dark)

    # ========== 合并图例 ==========
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right',
               fontsize=10, framealpha=0.9)

    # ========== 改进率信息框 ==========
    d_pct, _, d_clr = _calc_improvement(dist_values, 'best_distance')
    p_pct, _, p_clr = _calc_improvement(penalty_values, 'best_penalty')
    info = (f"Distance : {d_pct:+.1f}%\n"
            f"Penalty  : {p_pct:+.1f}%")
    ax1.text(0.02, 0.05, info,
             transform=ax1.transAxes, fontsize=9,
             va='bottom', family='monospace',
             bbox=dict(boxstyle='round,pad=0.4',
                       facecolor='lightyellow', edgecolor='gray', alpha=0.9),
             zorder=10)

    plt.title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Dual-axis convergence plot saved to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def calculate_hypervolume(solutions: List[Solution],
                          reference_point: Tuple[float, float] = None) -> float:
    """
    计算 Pareto 前沿的超体积（Hypervolume）

    Args:
        solutions: 解列表
        reference_point: 参考点 (f1, f2)，默认使用最差值的1.1倍

    Returns:
        超体积值
    """
    if not solutions:
        return 0.0

    # 提取目标值
    points = [(s.total_distance, s.total_tw_penalty) for s in solutions]

    # 获取 Pareto 前沿
    obj_manager = Objectives(solutions[0].instance)
    pareto_sols = obj_manager.get_pareto_front(solutions)
    pareto_points = [(s.total_distance, s.total_tw_penalty) for s in pareto_sols]

    if not pareto_points:
        return 0.0

    # 设置参考点
    if reference_point is None:
        max_f1 = max(p[0] for p in pareto_points) * 1.1
        max_f2 = max(p[1] for p in pareto_points) * 1.1
        reference_point = (max_f1, max_f2)

    # 按 f1 排序
    pareto_points.sort(key=lambda p: p[0])

    # 计算超体积（简化版本：累加矩形面积）
    hv = 0.0
    prev_f2 = reference_point[1]

    for f1, f2 in pareto_points:
        width = reference_point[0] - f1
        height = prev_f2 - f2
        if width > 0 and height > 0:
            hv += width * height
        prev_f2 = min(prev_f2, f2)

    return hv


def plot_hypervolume_convergence(history: List[dict],
                                 solutions_history: List[List[Solution]] = None,
                                 title: str = "Hypervolume Convergence",
                                 figsize: tuple = (12, 7),
                                 save_path: str = None,
                                 show: bool = True):
    """
    绘制超体积收敛曲线（增强版）

    增强内容:
      - Pareto大小 + 精确HV双曲线
      - 平滑线 + 原始线叠加
      - 改进率标注
      - 最大增长点标注

    Args:
        history: solver.get_history()返回的字典列表
        solutions_history: 每代的解集列表（如果提供，会计算精确的超体积）
        title: 图表标题
        figsize: 图表尺寸
        save_path: 保存路径
        show: 是否显示
    """
    if not history:
        print("No history data to plot!")
        return

    generations = [h['generation'] for h in history]
    pareto_sizes = [h['pareto_size'] for h in history]
    n = len(generations)

    fig, ax1 = plt.subplots(figsize=figsize)

    # ========== 左轴：Pareto大小 ==========
    color_size = '#8e44ad'
    ax1.set_xlabel('Generation', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Pareto Front Size', color=color_size, fontsize=12, fontweight='bold')

    # 原始
    ax1.plot(generations, pareto_sizes, color=color_size, lw=1.2,
             marker='o', ms=4, alpha=0.4, zorder=2)
    # 平滑
    smooth_win = max(3, n // 10)
    ps_smooth = _smooth(pareto_sizes, smooth_win)
    ax1.plot(generations, ps_smooth, color=color_size, lw=2.5,
             label='Pareto Size', zorder=3)
    ax1.fill_between(generations, pareto_sizes, ps_smooth,
                     alpha=0.12, color=color_size, zorder=1)
    ax1.tick_params(axis='y', labelcolor=color_size)
    ax1.grid(True, alpha=0.25, linestyle='--')

    # ========== 右轴：精确HV（如果提供solutions_history） ==========
    if solutions_history and len(solutions_history) == n:
        hv_values = [calculate_hypervolume(sols) for sols in solutions_history]
        color_hv = '#e67e22'
        ax2 = ax1.twinx()
        ax2.set_ylabel('Hypervolume', color=color_hv, fontsize=12, fontweight='bold')

        ax2.plot(generations, hv_values, color=color_hv, lw=1.2,
                 marker='s', ms=3, alpha=0.4, zorder=2)
        hv_smooth = _smooth(hv_values, smooth_win)
        ax2.plot(generations, hv_smooth, color=color_hv, lw=2.5,
                 label='Hypervolume', zorder=3)
        ax2.fill_between(generations, hv_values, hv_smooth,
                         alpha=0.1, color=color_hv, zorder=1)
        ax2.tick_params(axis='y', labelcolor=color_hv)

        # HV改进率
        pct, _, clr = _calc_improvement(hv_values, 'pareto_size')
        ax2.text(0.98, 0.92, f'HV: {pct:+.1f}%',
                 transform=ax2.transAxes, fontsize=9, ha='right', color=clr,
                 bbox=dict(boxstyle='round,pad=0.2',
                           facecolor='white', edgecolor=clr, alpha=0.8))

    # ========== 起始 / 结束标注 ==========
    ax1.annotate(f'{pareto_sizes[0]}', (generations[0], pareto_sizes[0]),
                 textcoords='offset points', xytext=(25, 10),
                 fontsize=9, color=color_size,
                 arrowprops=dict(arrowstyle='->', color=color_size, lw=0.8))
    ax1.annotate(f'{pareto_sizes[-1]}', (generations[-1], pareto_sizes[-1]),
                 textcoords='offset points', xytext=(-25, -15),
                 fontsize=9, color=color_size,
                 arrowprops=dict(arrowstyle='->', color=color_size, lw=0.8))

    # ========== 最大增长点 ==========
    if n > 4:
        mv_gen, mv_val, mv_label = _find_steepest_move(
            generations, pareto_sizes, window=3, positive_is_good=True)
        ax1.annotate(f'{mv_label}\ngen {mv_gen}',
                     (mv_gen, mv_val),
                     textcoords='offset points', xytext=(25, -20),
                     fontsize=8, color=color_size,
                     arrowprops=dict(arrowstyle='->', color=color_size, lw=1),
                     bbox=dict(boxstyle='round,pad=0.2',
                               facecolor='white', edgecolor=color_size, alpha=0.8))

    # ========== Pareto大小改进率 ==========
    pct, _, clr = _calc_improvement(pareto_sizes, 'pareto_size')
    ax1.text(0.02, 0.08, f'Size: {pct:+.1f}%',
             transform=ax1.transAxes, fontsize=10, fontweight='bold',
             color=clr,
             bbox=dict(boxstyle='round,pad=0.3',
                       facecolor='white', edgecolor=clr, alpha=0.85))

    # ========== 合并图例 ==========
    if solutions_history and len(solutions_history) == n:
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left',
                   fontsize=9, framealpha=0.9)
    else:
        ax1.legend(loc='upper left', fontsize=9, framealpha=0.9)

    ax1.set_title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Hypervolume plot saved to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_adaptive_params(history: List[dict],
                         title: str = "Adaptive Parameters",
                         figsize: tuple = (12, 5),
                         save_path: str = None,
                         show: bool = True):
    """
    绘制自适应参数变化曲线

    Args:
        history: solver.get_history()返回的字典列表（需包含 cx_prob, mut_prob）
        title: 图表标题
        figsize: 图表尺寸
        save_path: 保存路径
        show: 是否显示
    """
    if not history:
        print("No history data to plot!")
        return

    # 检查是否有参数数据
    if 'cx_prob' not in history[0]:
        print("No parameter data in history!")
        return

    generations = [h['generation'] for h in history]
    cx_probs = [h['cx_prob'] for h in history]
    mut_probs = [h['mut_prob'] for h in history]

    fig, ax = plt.subplots(figsize=figsize)

    # 交叉率
    ax.plot(generations, cx_probs, color='#3498db', linewidth=2,
            marker='o', markersize=5, label='Crossover Rate')
    ax.fill_between(generations, cx_probs, alpha=0.2, color='#3498db')

    # 变异率
    ax.plot(generations, mut_probs, color='#e74c3c', linewidth=2,
            marker='s', markersize=5, label='Mutation Rate')
    ax.fill_between(generations, mut_probs, alpha=0.2, color='#e74c3c')

    ax.set_xlabel('Generation', fontsize=12)
    ax.set_ylabel('Probability', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Adaptive params plot saved to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_full_analysis(history: List[dict],
                       solutions: List[Solution] = None,
                       instance_name: str = "",
                       output_dir: str = "results/figures",
                       show: bool = False):
    """
    生成完整的分析图表集

    Args:
        history: solver.get_history()返回的字典列表
        solutions: 最终解集
        instance_name: 算例名称
        output_dir: 输出目录
        show: 是否显示图表
    """
    os.makedirs(output_dir, exist_ok=True)

    if history:
        # 1. 多指标收敛曲线
        plot_convergence_from_history(
            history,
            metrics=['best_distance', 'best_penalty', 'pareto_size'],
            title=f"NSGA-II Convergence ({instance_name})",
            save_path=os.path.join(output_dir, f"{instance_name}_convergence.png"),
            show=show
        )

        # 2. 双轴收敛曲线
        plot_dual_axis_convergence(
            history,
            title=f"Best Distance & Penalty ({instance_name})",
            save_path=os.path.join(output_dir, f"{instance_name}_dual_axis.png"),
            show=show
        )

        # 3. 超体积曲线
        plot_hypervolume_convergence(
            history,
            title=f"Hypervolume ({instance_name})",
            save_path=os.path.join(output_dir, f"{instance_name}_hypervolume.png"),
            show=show
        )

        # 4. 自适应参数曲线
        if 'cx_prob' in history[0]:
            plot_adaptive_params(
                history,
                title=f"Adaptive Parameters ({instance_name})",
                save_path=os.path.join(output_dir, f"{instance_name}_adaptive_params.png"),
                show=show
            )

    # 5. Pareto 前沿图
    if solutions:
        plot_pareto_front(
            solutions,
            title=f"Pareto Front ({instance_name})",
            save_path=os.path.join(output_dir, f"{instance_name}_pareto_front.png"),
            show=show
        )

    print(f"\n所有图表已保存到: {output_dir}")
