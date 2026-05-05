# -*- coding: utf-8 -*-
"""
算例数据读取类
支持 Cordeau 标准 MDVRP 格式
"""
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class Customer:
    """客户类"""
    id: int                # 客户编号
    x: float               # X坐标
    y: float               # Y坐标
    service_time: float    # 服务持续时间
    demand: float          # 需求量
    freq: int              # 访问频率
    num_combinations: int  # 访问组合数量
    combinations: List[int]  # 访问组合列表
    tw_start: float        # 时间窗开始
    tw_end: float          # 时间窗结束


@dataclass
class Depot:
    """车场类"""
    id: int          # 车场编号
    x: float         # X坐标
    y: float         # Y坐标
    tw_start: float  # 时间窗开始（通常宽松）
    tw_end: float    # 时间窗结束（通常宽松）


class Instance:
    """算例类 - 读取和存储MDVRP数据"""

    def __init__(self, filepath: str):
        """
        从文件读取算例

        Args:
            filepath: 算例文件路径
        """
        self.filepath = filepath
        self.problem_type: int = 0    # 问题类型
        self.num_vehicles: int = 0    # 车辆数
        self.num_customers: int = 0   # 客户数
        self.num_depots: int = 0       # 车场数

        self.max_duration: List[float] = []  # 各车场最大行驶距离
        self.max_load: List[float] = []      # 各车场车辆容量

        self.customers: List[Customer] = []   # 客户列表
        self.depots: List[Depot] = []         # 车场列表

        self.distance_matrix: Optional[np.ndarray] = None  # 距离矩阵

        self._load_data()
        self._compute_distance_matrix()

    def _load_data(self):
        """从文件加载数据"""
        with open(self.filepath, 'r') as f:
            lines = f.readlines()

        # 解析第一行: type m n t
        first_line = lines[0].strip().split()
        self.problem_type = int(first_line[0])
        self.num_vehicles = int(first_line[1])
        self.num_customers = int(first_line[2])
        self.num_depots = int(first_line[3])

        # 解析接下来 t 行: D Q (各车场约束)
        line_idx = 1
        for i in range(self.num_depots):
            parts = lines[line_idx].strip().split()
            self.max_duration.append(float(parts[0]))
            self.max_load.append(float(parts[1]))
            line_idx += 1

        # 解析客户和车场信息
        # MDVRP: 1到n是客户，n+1到n+t是车场
        for i in range(self.num_customers + self.num_depots):
            parts = lines[line_idx].strip().split()

            node_id = int(parts[0])
            x = float(parts[1])
            y = float(parts[2])
            service_time = float(parts[3])
            demand = float(parts[4])
            freq = int(parts[5])
            num_comb = int(parts[6])

            # 如果有访问组合，读取它们
            combinations = []
            tw_start, tw_end = 0.0, 1000.0  # 默认值

            if num_comb > 0:
                for j in range(num_comb):
                    combinations.append(int(parts[7 + j]))

                # 时间窗在组合后面
                tw_idx = 7 + num_comb
                if len(parts) > tw_idx:
                    tw_start = float(parts[tw_idx])
                    tw_end = float(parts[tw_idx + 1])
            else:
                # 车场可能没有组合，但有时间和窗
                if len(parts) > 7:
                    tw_start = float(parts[7])
                    tw_end = float(parts[8])

            if node_id <= self.num_customers:
                # 客户
                self.customers.append(Customer(
                    id=node_id,
                    x=x,
                    y=y,
                    service_time=service_time,
                    demand=demand,
                    freq=freq,
                    num_combinations=num_comb,
                    combinations=combinations,
                    tw_start=tw_start,
                    tw_end=tw_end
                ))
            else:
                # 车场
                self.depots.append(Depot(
                    id=node_id,
                    x=x,
                    y=y,
                    tw_start=tw_start,
                    tw_end=tw_end
                ))

            line_idx += 1

    def _compute_distance_matrix(self):
        """计算所有节点间的欧氏距离矩阵"""
        total_nodes = self.num_customers + self.num_depots
        self.distance_matrix = np.zeros((total_nodes + 1, total_nodes + 1))

        # 创建节点坐标列表（按id索引，id从1开始）
        coords = {}
        for c in self.customers:
            coords[c.id] = (c.x, c.y)
        for d in self.depots:
            coords[d.id] = (d.x, d.y)

        # 计算欧氏距离
        for i in range(1, total_nodes + 1):
            for j in range(1, total_nodes + 1):
                if i != j:
                    dx = coords[i][0] - coords[j][0]
                    dy = coords[i][1] - coords[j][1]
                    self.distance_matrix[i][j] = np.sqrt(dx * dx + dy * dy)

    def get_distance(self, i: int, j: int) -> float:
        """获取节点i到j的距离"""
        return self.distance_matrix[i][j]

    def get_customer(self, cid: int) -> Customer:
        """根据id获取客户"""
        return self.customers[cid - 1]

    def get_depot(self, did: int) -> Depot:
        """根据id获取车场（did为客户数+车场序号）"""
        return self.depots[did - self.num_customers - 1]

    def get_depot_for_customer(self, customer_id: int, depot_assignment: int) -> Depot:
        """
        获取客户分配的车场

        Args:
            customer_id: 客户id
            depot_assignment: 分配的车场序号（1到num_depots）
        """
        depot_id = self.num_customers + depot_assignment
        return self.get_depot(depot_id)

    def __str__(self):
        return (f"Instance: {self.filepath}\n"
                f"  Type: {self.problem_type}, Vehicles: {self.num_vehicles}, "
                f"Customers: {self.num_customers}, Depots: {self.num_depots}\n"
                f"  Max Load: {self.max_load}\n"
                f"  Customers: {len(self.customers)}, Depots: {len(self.depots)}")


if __name__ == "__main__":
    # 测试
    import os
    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "pr01")
    inst = Instance(data_path)
    print(inst)
    print(f"\n第一个客户: {inst.customers[0]}")
    print(f"第一个车场: {inst.depots[0]}")
    print(f"\n车场1到客户1的距离: {inst.get_distance(49, 1):.2f}")
