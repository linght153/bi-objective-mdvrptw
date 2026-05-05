# -*- coding: utf-8 -*-
"""
实验对比可视化
从 CSV 结果生成多配置对比图表
"""
import os
import csv
from typing import List, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np


def load_experiment_csv(csv_path: str) -> Dict[str, Dict[str, dict]]:
    """
    加载实验结果 CSV

    Returns:
        {config_name: {instance_name: {metric: value, ...}, ...}, ...}
    """
    data = {}
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            cfg = row['config']
            inst = row['instance']
            if cfg not in data:
                data[cfg] = {}
            data[cfg][inst] = {
                'mean_distance': float(row['mean_distance']),
                'std_distance': float(row['std_distance']),
                'mean_penalty': float(row['mean_penalty']),
                'std_penalty': float(row['std_penalty']),
                'mean_pareto_size': float(row['mean_pareto_size']),
                'igd': float(row['igd']),
                'spacing': float(row['spacing']),
                'spread': float(row['spread']),
                'hypervolume': float(row['hypervolume']),
                'runtime': float(row['runtime']),
            }
    return data


def plot_experiment_comparison(csv_path: str,
                                output_dir: str = None,
                                show: bool = False):
    """
    从 CSV 文件生成完整的实验对比图表集

    生成:
      1. 各算例上各配置的 IGD 对比柱状图
      2. 各算例上各配置的 Spacing 对比柱状图
      3. 各算例上各配置的 Hypervolume 对比柱状图
      4. 各配置的综合雷达图
      5. 距离-惩罚 Pareto 对比散点图

    Args:
        csv_path: CSV 文件路径
        output_dir: 输出目录（默认与 CSV 同目录）
        show: 是否显示图表
    """
    if output_dir is None:
        output_dir = os.path.dirname(csv_path)

    data = load_experiment_csv(csv_path)
    if not data:
        print("No data loaded!")
        return

    configs = list(data.keys())
    instances = sorted(set(inst for cfg_data in data.values() for inst in cfg_data))

    # 颜色方案
    COLORS = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6',
              '#1abc9c', '#e67e22', '#34495e']

    # ========== 1. IGD 对比柱状图 ==========
    _plot_grouped_bar(data, configs, instances, 'igd',
                      'IGD (lower is better)', 'IGD',
                      output_dir, 'igd_comparison.png', COLORS, show, lower_better=True)

    # ========== 2. Spacing 对比柱状图 ==========
    _plot_grouped_bar(data, configs, instances, 'spacing',
                      'Spacing (lower is better)', 'Spacing',
                      output_dir, 'spacing_comparison.png', COLORS, show, lower_better=True)

    # ========== 3. Hypervolume 对比柱状图 ==========
    _plot_grouped_bar(data, configs, instances, 'hypervolume',
                      'Hypervolume (higher is better)', 'Hypervolume',
                      output_dir, 'hv_comparison.png', COLORS, show, lower_better=False)

    # ========== 4. 综合雷达图 ==========
    _plot_radar(data, configs, instances, output_dir, 'radar_comparison.png', COLORS, show)

    # ========== 5. 距离-惩罚 Pareto 对比散点图 ==========
    _plot_pareto_comparison(data, configs, instances,
                            output_dir, 'pareto_comparison.png', COLORS, show)

    print(f"\n实验对比图表已保存到: {output_dir}")


def _plot_grouped_bar(data, configs, instances, metric,
                      title, ylabel, output_dir, filename,
                      COLORS, show, lower_better=True):
    """分组柱状图"""
    n_configs = len(configs)
    n_instances = len(instances)

    fig, ax = plt.subplots(figsize=(max(10, n_instances * 2), 6))

    x = np.arange(n_instances)
    width = 0.8 / n_configs

    for i, cfg in enumerate(configs):
        values = []
        for inst in instances:
            v = data[cfg].get(inst, {}).get(metric, 0)
            values.append(v)
        offset = (i - n_configs / 2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=cfg,
                      color=COLORS[i % len(COLORS)], alpha=0.85,
                      edgecolor='black', linewidth=0.5)

        # 标注数值
        for bar, v in zip(bars, values):
            if metric == 'hypervolume':
                label = f'{v:.0f}'
            else:
                label = f'{v:.3f}'
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    label, ha='center', va='bottom', fontsize=6, rotation=45)

    ax.set_xlabel('Instance', fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(instances, fontsize=9)
    ax.legend(fontsize=8, loc='best')
    ax.grid(True, alpha=0.2, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
    if show:
        plt.show()
    else:
        plt.close()


def _normalize_for_radar(data, configs, instances, metrics):
    """为雷达图归一化指标到 [0, 1]"""
    # 收集每个指标的范围
    ranges = {}
    for m in metrics:
        vals = []
        for cfg in configs:
            for inst in instances:
                v = data[cfg].get(inst, {}).get(m, 0)
                vals.append(v)
        ranges[m] = (min(vals), max(vals))

    # 归一化
    normalized = {}
    for cfg in configs:
        normalized[cfg] = {}
        for m in metrics:
            vals = []
            for inst in instances:
                v = data[cfg].get(inst, {}).get(m, 0)
                vals.append(v)
            avg_v = sum(vals) / len(vals) if vals else 0
            lo, hi = ranges[m]
            if hi == lo:
                normalized[cfg][m] = 0.5
            else:
                normalized[cfg][m] = (avg_v - lo) / (hi - lo)

    return normalized


def _plot_radar(data, configs, instances, output_dir, filename, COLORS, show):
    """综合对比图（归一化柱状图，所有指标越高越好）"""
    metrics = ['igd', 'spacing', 'spread', 'hypervolume', 'mean_pareto_size']
    metric_labels = ['IGD\n(better)', 'Spacing\n(better)', 'Spread\n(better)',
                     'Hypervolume\n(better)', 'Pareto Size\n(better)']
    invert_metrics = {'igd', 'spacing', 'spread'}

    # 计算每个指标的范围
    ranges = {}
    for m in metrics:
        vals = [data[c].get(i, {}).get(m, 0) for c in configs for i in instances]
        ranges[m] = (min(vals), max(vals))

    n_metrics = len(metrics)
    n_configs = len(configs)

    fig, ax = plt.subplots(figsize=(max(10, n_metrics * 2), 6))
    x = np.arange(n_metrics)
    width = 0.8 / n_configs

    for i, cfg in enumerate(configs):
        vals = []
        for m in metrics:
            v = data[cfg].get(instances[0], {}).get(m, 0)
            lo, hi = ranges[m]
            v = 0.5 if hi == lo else (v - lo) / (hi - lo)
            if m in invert_metrics:
                v = 1 - v
            vals.append(v)

        offset = (i - n_configs / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width, label=cfg,
                      color=COLORS[i % len(COLORS)], alpha=0.85,
                      edgecolor='black', linewidth=0.5)

        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f'{v:.2f}', ha='center', va='bottom', fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=9)
    ax.set_ylabel('Normalized Score (higher = better)', fontsize=11)
    ax.set_title('Algorithm Comparison (normalized metrics)', fontsize=13, fontweight='bold')
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=9, loc='best')
    ax.grid(True, alpha=0.2, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
    if show:
        plt.show()
    else:
        plt.close()


def _plot_pareto_comparison(data, configs, instances,
                            output_dir, filename, COLORS, show):
    """距离-惩罚散点对比图（各配置的平均性能）"""
    fig, axes = plt.subplots(1, len(instances),
                             figsize=(max(5, len(instances) * 5), 5))
    if len(instances) == 1:
        axes = [axes]

    for ax_idx, inst in enumerate(instances):
        ax = axes[ax_idx]
        for i, cfg in enumerate(configs):
            d = data[cfg].get(inst)
            if d:
                ax.scatter(d['mean_distance'], d['mean_penalty'],
                           s=120, color=COLORS[i % len(COLORS)],
                           marker='D', edgecolors='black', linewidths=1,
                           label=cfg, zorder=3)
                # 误差棒
                ax.errorbar(d['mean_distance'], d['mean_penalty'],
                            xerr=d['std_distance'], yerr=d['std_penalty'],
                            fmt='none', color=COLORS[i % len(COLORS)],
                            alpha=0.5, capsize=3, zorder=2)

        ax.set_xlabel('Distance', fontsize=10)
        ax.set_ylabel('Penalty', fontsize=10)
        ax.set_title(f'{inst}', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.25, linestyle='--')
        if ax_idx == 0:
            ax.legend(fontsize=7, loc='best')

    fig.suptitle('Config Comparison: Distance vs Penalty', fontsize=13,
                 fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
    if show:
        plt.show()
    else:
        plt.close()


if __name__ == "__main__":
    import sys
    csv_file = sys.argv[1] if len(sys.argv) > 1 else "results/experiment/experiment_results.csv"
    plot_experiment_comparison(csv_file, show=False)
