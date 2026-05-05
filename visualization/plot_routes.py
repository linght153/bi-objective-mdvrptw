# -*- coding: utf-8 -*-
"""
路径可视化模块
绘制车辆路径的2D地图 - 参考OR-Tools风格
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import List
import numpy as np

from model import Instance, Solution


def plot_solution_routes(solution: Solution,
                         title: str = "Vehicle Routes",
                         figsize: tuple = (12, 10),
                         save_path: str = None,
                         show: bool = True):
    """
    绘制单个解的路径图 - 参考图片风格
    车场用不同标记，客户点统一灰色，路径用不同颜色

    Args:
        solution: 解对象
        title: 图表标题
        figsize: 图表尺寸
        save_path: 保存路径（可选）
        show: 是否显示图表
    """
    instance = solution.instance

    fig, ax = plt.subplots(figsize=figsize)

    # 路径颜色方案 - 使用柔和的配色
    route_colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7',
                   '#DDA0DD', '#98D8C8', '#F7DC6F', '#BB8FCE', '#85C1E9']

    # 车场标记样式 - 参考图片：方块、十字、三角形、倒三角形
    depot_markers = ['s', 'P', '^', 'v']  # 方形、十字、上三角、下三角
    depot_colors = ['black', 'black', 'black', 'black']  # 车场统一黑色
    depot_labels = ['Depot 0', 'Depot 1', 'Depot 2', 'Depot 3']

    # 按车场分组路径
    depot_routes = {i: [] for i in range(1, instance.num_depots + 1)}
    for route in solution.routes:
        depot_idx = route.depot_id - instance.num_customers
        depot_routes[depot_idx].append(route)

    # 绘制所有路径线（先画线，后画点）
    color_idx = 0
    for depot_idx in range(1, instance.num_depots + 1):
        depot = instance.get_depot(instance.num_customers + depot_idx)
        routes = depot_routes[depot_idx]

        for route in routes:
            color = route_colors[color_idx % len(route_colors)]

            # 绘制路径线
            xs = [depot.x]
            ys = [depot.y]

            for cust_id in route.customers:
                customer = instance.get_customer(cust_id)
                xs.append(customer.x)
                ys.append(customer.y)

            # 返回车场
            xs.append(depot.x)
            ys.append(depot.y)

            # 绘制路径线（使用路径颜色）
            ax.plot(xs, ys, c=color, linewidth=2, alpha=0.8, zorder=1)
            color_idx += 1

    # 绘制所有客户点（统一灰色，小圆点）
    all_customers_x = []
    all_customers_y = []
    for route in solution.routes:
        for cust_id in route.customers:
            customer = instance.get_customer(cust_id)
            all_customers_x.append(customer.x)
            all_customers_y.append(customer.y)

    ax.scatter(all_customers_x, all_customers_y, s=40, c='gray',
               marker='o', edgecolors='black', linewidths=0.5,
               alpha=0.7, zorder=2, label='Customers')

    # 绘制车场（不同标记）
    for i, depot in enumerate(instance.depots):
        marker = depot_markers[i % len(depot_markers)]
        ax.scatter(depot.x, depot.y, s=200, c='black', marker=marker,
                   edgecolors='black', linewidths=1.5,
                   label=depot_labels[i % len(depot_labels)], zorder=5)

    # 添加距离信息（左下角，参考图片风格）
    info_text = f"Total Distance: {solution.total_distance:.4f}"
    ax.text(0.02, 0.02, info_text, transform=ax.transAxes,
            fontsize=11, verticalalignment='bottom',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                     edgecolor='gray', alpha=0.9))

    ax.set_xlabel('x', fontsize=12)
    ax.set_ylabel('y', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=9, framealpha=0.9)

    # 显示网格（更明显）
    ax.grid(True, linestyle='-', alpha=0.4, color='gray')

    # 设置坐标轴范围（留边距）
    all_x = all_customers_x + [d.x for d in instance.depots]
    all_y = all_customers_y + [d.y for d in instance.depots]
    margin = 5
    ax.set_xlim(min(all_x) - margin, max(all_x) + margin)
    ax.set_ylim(min(all_y) - margin, max(all_y) + margin)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Route plot saved to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_multiple_solutions(solutions: List[Solution],
                            titles: List[str] = None,
                            figsize: tuple = (16, 12),
                            save_path: str = None,
                            show: bool = True):
    """
    并排显示多个解的路径图

    Args:
        solutions: 解对象列表
        titles: 各子图标题（可选）
        figsize: 图表尺寸
        save_path: 保存路径（可选）
        show: 是否显示图表
    """
    n = len(solutions)
    if n == 0:
        return

    # 计算子图布局
    if n <= 2:
        rows, cols = 1, n
    elif n <= 4:
        rows, cols = 2, 2
    elif n <= 6:
        rows, cols = 2, 3
    else:
        rows, cols = 3, 3

    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    if n == 1:
        axes = [axes]
    else:
        axes = axes.flatten() if n > 1 else [axes]

    # 路径颜色
    route_colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7',
                   '#DDA0DD', '#98D8C8', '#F7DC6F', '#BB8FCE', '#85C1E9']

    # 车场标记
    depot_markers = ['s', 'P', '^', 'v']
    depot_labels = ['Depot 0', 'Depot 1', 'Depot 2', 'Depot 3']

    for idx, (solution, ax) in enumerate(zip(solutions, axes)):
        instance = solution.instance

        # 按车场分组路径
        depot_routes = {i: [] for i in range(1, instance.num_depots + 1)}
        for route in solution.routes:
            depot_idx = route.depot_id - instance.num_customers
            depot_routes[depot_idx].append(route)

        # 绘制所有路径线
        color_idx = 0
        all_customers_x = []
        all_customers_y = []

        for depot_idx in range(1, instance.num_depots + 1):
            depot = instance.get_depot(instance.num_customers + depot_idx)
            routes = depot_routes[depot_idx]

            for route in routes:
                color = route_colors[color_idx % len(route_colors)]

                xs = [depot.x]
                ys = [depot.y]

                for cust_id in route.customers:
                    customer = instance.get_customer(cust_id)
                    xs.append(customer.x)
                    ys.append(customer.y)
                    all_customers_x.append(customer.x)
                    all_customers_y.append(customer.y)

                xs.append(depot.x)
                ys.append(depot.y)

                ax.plot(xs, ys, c=color, linewidth=1.5, alpha=0.8, zorder=1)
                color_idx += 1

        # 绘制客户点
        if all_customers_x:
            ax.scatter(all_customers_x, all_customers_y, s=30, c='gray',
                      marker='o', edgecolors='black', linewidths=0.5,
                      alpha=0.7, zorder=2)

        # 绘制车场
        for i, depot in enumerate(instance.depots):
            marker = depot_markers[i % len(depot_markers)]
            ax.scatter(depot.x, depot.y, s=150, c='black', marker=marker,
                      edgecolors='black', linewidths=1.5, zorder=5)

        # 标题和信息
        title = titles[idx] if titles and idx < len(titles) else f"Solution {idx+1}"
        info = (f"Dist: {solution.total_distance:.1f}, "
                f"Penalty: {solution.total_tw_penalty:.1f}")
        ax.set_title(f"{title}\n{info}", fontsize=10)
        ax.grid(True, linestyle='-', alpha=0.3, color='gray')

        # 设置坐标轴范围
        if all_customers_x:
            all_x = all_customers_x + [d.x for d in instance.depots]
            all_y = all_customers_y + [d.y for d in instance.depots]
            margin = 3
            ax.set_xlim(min(all_x) - margin, max(all_x) + margin)
            ax.set_ylim(min(all_y) - margin, max(all_y) + margin)

    # 隐藏多余的子图
    for idx in range(n, len(axes)):
        axes[idx].axis('off')

    # 添加总图例
    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='gray',
                    markersize=8, label='Customers'),
        plt.Line2D([0], [0], marker='s', color='w', markerfacecolor='black',
                    markersize=10, label='Depot 0'),
        plt.Line2D([0], [0], marker='P', color='w', markerfacecolor='black',
                    markersize=10, label='Depot 1'),
        plt.Line2D([0], [0], marker='^', color='w', markerfacecolor='black',
                    markersize=10, label='Depot 2'),
        plt.Line2D([0], [0], marker='v', color='w', markerfacecolor='black',
                    markersize=10, label='Depot 3'),
    ]
    fig.legend(handles=legend_elements, loc='upper right',
             bbox_to_anchor=(0.98, 0.98), fontsize=9)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Multiple routes plot saved to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


if __name__ == "__main__":
    # 测试
    import os
    from model import Instance, Solution, Objectives
    from algorithm import InitialSolutionGenerator

    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                              "data", "pr01")
    inst = Instance(data_path)
    obj_manager = Objectives(inst, alpha=1.0, beta=3.0)

    generator = InitialSolutionGenerator(inst, obj_manager, random_seed=42)
    sol = generator.strategy_nearest_depot_nn()

    print("Plotting single solution...")
    plot_solution_routes(sol, title="Nearest Depot + NN Strategy")
