# -*- coding: utf-8 -*-
"""
距离计算工具
"""
import numpy as np
from typing import List, Tuple, Dict


def euclidean_distance(x1: float, y1: float, x2: float, y2: float) -> float:
    """
    计算两点间的欧氏距离

    Args:
        x1, y1: 点1坐标
        x2, y2: 点2坐标

    Returns:
        欧氏距离
    """
    return np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


def compute_distance_matrix(coords: Dict[int, Tuple[float, float]]) -> np.ndarray:
    """
    计算所有节点间的距离矩阵

    Args:
        coords: 节点坐标字典 {id: (x, y)}

    Returns:
        距离矩阵
    """
    n = max(coords.keys())
    dist_matrix = np.zeros((n + 1, n + 1))

    for i in coords:
        for j in coords:
            if i != j:
                dist_matrix[i][j] = euclidean_distance(
                    coords[i][0], coords[i][1],
                    coords[j][0], coords[j][1]
                )

    return dist_matrix


def route_distance(route: List[int], depot_id: int,
                   dist_matrix: np.ndarray) -> float:
    """
    计算单条路径的总距离

    Args:
        route: 客户序列
        depot_id: 车场id
        dist_matrix: 距离矩阵

    Returns:
        总距离
    """
    if not route:
        return 0.0

    distance = 0.0
    prev = depot_id

    for cust in route:
        distance += dist_matrix[prev][cust]
        prev = cust

    distance += dist_matrix[prev][depot_id]
    return distance


def total_distance(routes: List[List[int]], depot_ids: List[int],
                  dist_matrix: np.ndarray) -> float:
    """
    计算所有路径的总距离

    Args:
        routes: 路径列表（每条路径是客户序列）
        depot_ids: 各路径对应的车场id
        dist_matrix: 距离矩阵

    Returns:
        总距离
    """
    total = 0.0
    for route, depot_id in zip(routes, depot_ids):
        total += route_distance(route, depot_id, dist_matrix)
    return total


def nearest_neighbor(current: int, candidates: List[int],
                     dist_matrix: np.ndarray) -> int:
    """
    找到距离当前节点最近的候选节点

    Args:
        current: 当前节点
        candidates: 候选节点列表
        dist_matrix: 距离矩阵

    Returns:
        最近的节点id
    """
    if not candidates:
        return None

    return min(candidates, key=lambda x: dist_matrix[current][x])


def nearest_depot(customer_id: int, num_customers: int,
                  num_depots: int, dist_matrix: np.ndarray) -> int:
    """
    找到距离客户最近的车场序号（1到num_depots）

    Args:
        customer_id: 客户id
        num_customers: 客户总数
        num_depots: 车场数量
        dist_matrix: 距离矩阵

    Returns:
        最近车场的序号（1开始）
    """
    depot_distances = []

    for i in range(1, num_depots + 1):
        depot_id = num_customers + i
        depot_distances.append((i, dist_matrix[customer_id][depot_id]))

    return min(depot_distances, key=lambda x: x[1])[0]


if __name__ == "__main__":
    # 测试
    coords = {
        1: (0, 0),
        2: (3, 4),
        3: (6, 8),
    }

    dist = euclidean_distance(0, 0, 3, 4)
    print(f"距离 (0,0) 到 (3,4): {dist}")  # 应为5.0

    matrix = compute_distance_matrix(coords)
    print(f"\n距离矩阵:\n{matrix}")
