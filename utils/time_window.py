# -*- coding: utf-8 -*-
"""
时间窗处理工具
"""
from typing import Tuple, Dict, List
from enum import Enum


class TWStatus(Enum):
    """时间窗状态"""
    EARLY = 0   # 早到，在时间窗开始前到达
    ON_TIME = 1 # 准时，在时间窗内到达
    LATE = 2    # 晚到，在时间窗结束后到达


def check_time_window(arrival_time: float,
                      tw_start: float,
                      tw_end: float) -> Tuple[TWStatus, float]:
    """
    检查到达时间相对于时间窗的状态

    Args:
        arrival_time: 到达时间
        tw_start: 时间窗开始
        tw_end: 时间窗结束

    Returns:
        (状态, 偏差值)
        状态: EARLY/ON_TIME/LATE
        偏差值: EARLY时为等待时间，LATE时为延迟时间，ON_TIME时为0
    """
    if arrival_time < tw_start:
        return TWStatus.EARLY, tw_start - arrival_time
    elif arrival_time > tw_end:
        return TWStatus.LATE, arrival_time - tw_end
    else:
        return TWStatus.ON_TIME, 0.0


def calculate_penalty(arrival_time: float,
                      tw_start: float,
                      tw_end: float,
                      alpha: float = 1.0,
                      beta: float = 3.0) -> Tuple[float, float, float]:
    """
    计算时间窗惩罚

    Args:
        arrival_time: 到达时间
        tw_start: 时间窗开始
        tw_end: 时间窗结束
        alpha: 早到惩罚系数
        beta: 晚到惩罚系数

    Returns:
        (总惩罚, 早到惩罚, 晚到惩罚)
    """
    status, deviation = check_time_window(arrival_time, tw_start, tw_end)

    if status == TWStatus.EARLY:
        early_penalty = deviation * alpha
        return early_penalty, early_penalty, 0.0
    elif status == TWStatus.LATE:
        late_penalty = deviation * beta
        return late_penalty, 0.0, late_penalty
    else:
        return 0.0, 0.0, 0.0


def calculate_route_tw_penalty(arrival_times: List[float],
                               time_windows: List[Tuple[float, float]],
                               alpha: float = 1.0,
                               beta: float = 3.0) -> Dict:
    """
    计算整条路径的时间窗惩罚

    Args:
        arrival_times: 各客户的到达时间列表
        time_windows: 各客户的时间窗列表 [(e1,l1), (e2,l2), ...]
        alpha: 早到惩罚系数
        beta: 晚到惩罚系数

    Returns:
        惩罚统计字典
    """
    total_penalty = 0.0
    early_penalty = 0.0
    late_penalty = 0.0
    violations = 0

    for arr, (tw_start, tw_end) in zip(arrival_times, time_windows):
        total, early, late = calculate_penalty(arr, tw_start, tw_end, alpha, beta)
        total_penalty += total
        early_penalty += early
        late_penalty += late
        if total > 0:
            violations += 1

    return {
        'total_penalty': total_penalty,
        'early_penalty': early_penalty,
        'late_penalty': late_penalty,
        'violations': violations,
        'total_customers': len(arrival_times)
    }


def compute_arrival_times(route: List[int],
                           depot_id: int,
                           dist_matrix,
                           service_times: Dict[int, float],
                           start_time: float = 0.0) -> List[float]:
    """
    计算路径上各客户的到达时间

    Args:
        route: 客户序列
        depot_id: 车场id
        dist_matrix: 距离矩阵（函数或矩阵）
        service_times: 各客户的服务时间字典
        start_time: 开始时间（从车场出发时间）

    Returns:
        各客户的到达时间列表
    """
    arrival_times = []
    current_time = start_time
    prev_node = depot_id

    for cust_id in route:
        # 行驶时间
        if callable(dist_matrix):
            travel_time = dist_matrix(prev_node, cust_id)
        else:
            travel_time = dist_matrix[prev_node][cust_id]

        current_time += travel_time
        arrival_times.append(current_time)

        # 服务时间
        current_time += service_times.get(cust_id, 0)
        prev_node = cust_id

    return arrival_times


if __name__ == "__main__":
    # 测试
    print("测试 1: 早到")
    status, dev = check_time_window(10, 20, 40)
    print(f"  到达=10, 时间窗=[20,40] -> 状态={status.name}, 偏差={dev}")

    print("\n测试 2: 准时")
    status, dev = check_time_window(30, 20, 40)
    print(f"  到达=30, 时间窗=[20,40] -> 状态={status.name}, 偏差={dev}")

    print("\n测试 3: 晚到")
    status, dev = check_time_window(50, 20, 40)
    print(f"  到达=50, 时间窗=[20,40] -> 状态={status.name}, 偏差={dev}")

    print("\n测试 4: 惩罚计算")
    total, early, late = calculate_penalty(10, 20, 40, alpha=1.0, beta=3.0)
    print(f"  到达=10, 时间窗=[20,40] -> 总惩罚={total}, 早到={early}, 晚到={late}")

    total, early, late = calculate_penalty(50, 20, 40, alpha=1.0, beta=3.0)
    print(f"  到达=50, 时间窗=[20,40] -> 总惩罚={total}, 早到={early}, 晚到={late}")
