# -*- coding: utf-8 -*-
"""
算例管理工具模块
提供算例列表、选择、加载等通用功能
"""
import os
from typing import List, Optional
from model import Instance


def get_data_directory() -> str:
    """获取数据目录路径"""
    return os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def list_available_instances(data_dir: Optional[str] = None) -> List[str]:
    """
    列出所有可用算例

    Args:
        data_dir: 数据目录路径（默认使用标准路径）

    Returns:
        排序后的算例名称列表
    """
    if data_dir is None:
        data_dir = get_data_directory()

    if not os.path.exists(data_dir):
        return []

    instances = [f for f in os.listdir(data_dir)
                 if f.startswith('pr') and not f.endswith('.md')]
    return sorted(instances)


def select_instance_interactive(instances: Optional[List[str]] = None,
                                 prompt: str = "请选择算例") -> str:
    """
    交互式选择算例

    Args:
        instances: 算例列表（默认自动获取）
        prompt: 提示文字

    Returns:
        选中的算例名称
    """
    if instances is None:
        instances = list_available_instances()

    if not instances:
        raise FileNotFoundError("找不到任何算例文件")

    print("\n可用算例列表:")
    for i, inst in enumerate(instances, 1):
        print(f"  {i:2d}. {inst}")

    while True:
        try:
            choice = input(f"\n{prompt} (1-{len(instances)}, 默认1): ").strip()
            if choice == "":
                return instances[0]  # 默认选择第一个
            idx = int(choice) - 1
            if 0 <= idx < len(instances):
                return instances[idx]
            else:
                print(f"请输入 1 到 {len(instances)} 之间的数字")
        except ValueError:
            print("请输入有效的数字")


def load_instance(instance_name: str, data_dir: Optional[str] = None) -> Instance:
    """
    加载指定算例

    Args:
        instance_name: 算例名称（如 'pr01'）
        data_dir: 数据目录路径（默认使用标准路径）

    Returns:
        算例实例对象

    Raises:
        FileNotFoundError: 算例文件不存在
    """
    if data_dir is None:
        data_dir = get_data_directory()

    filepath = os.path.join(data_dir, instance_name)

    if not os.path.exists(filepath):
        available = list_available_instances(data_dir)
        raise FileNotFoundError(
            f"找不到算例文件: {filepath}\n"
            f"可用算例: {', '.join(available) if available else '无'}"
        )

    return Instance(filepath)


def get_instance_path(instance_name: str, data_dir: Optional[str] = None) -> str:
    """
    获取算例文件的完整路径

    Args:
        instance_name: 算例名称
        data_dir: 数据目录路径

    Returns:
        算例文件的完整路径
    """
    if data_dir is None:
        data_dir = get_data_directory()
    return os.path.join(data_dir, instance_name)


def resolve_instance(instance: Optional[str] = None,
                     interactive: bool = True) -> str:
    """
    解析算例名称（支持直接指定或交互选择）

    Args:
        instance: 算例名称（None则根据interactive决定是否交互选择）
        interactive: 是否允许交互选择

    Returns:
        确定的算例名称
    """
    if instance is not None:
        return instance

    if interactive:
        return select_instance_interactive()

    # 非交互且未指定，使用默认第一个
    instances = list_available_instances()
    if instances:
        return instances[0]
    raise FileNotFoundError("未指定算例且找不到默认算例")


if __name__ == "__main__":
    # 测试
    print("测试算例管理模块")
    print("=" * 40)

    # 列出算例
    instances = list_available_instances()
    print(f"\n找到 {len(instances)} 个算例:")
    for inst in instances[:5]:  # 显示前5个
        print(f"  - {inst}")
    if len(instances) > 5:
        print(f"  ... 还有 {len(instances)-5} 个")

    # 交互选择测试（取消注释可测试）
    # selected = select_instance_interactive()
    # print(f"\n选中: {selected}")

    # 加载测试
    if instances:
        test_instance = instances[0]
        print(f"\n尝试加载 {test_instance}...")
        try:
            inst = load_instance(test_instance)
            print(f"成功加载: {inst.num_customers} 客户, {inst.num_depots} 车场")
        except Exception as e:
            print(f"加载失败: {e}")
