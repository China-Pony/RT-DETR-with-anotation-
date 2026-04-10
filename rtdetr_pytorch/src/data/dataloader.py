"""
数据加载器模块

封装PyTorch的DataLoader，支持从配置创建和自定义批处理函数。

核心功能：
    1. DataLoader封装：继承PyTorch DataLoader，支持依赖注入
    2. 默认批处理函数：将单个样本组合成batch

使用示例（在YAML中配置）：
    train_dataloader:
        type: DataLoader
        dataset:
            type: CocoDetection
            img_folder: train2017
            ann_file: annotations/instances_train2017.json
        batch_size: 8
        num_workers: 4
        collate_fn:
            type: default_collate_fn

作者: lyuwenyu
"""

import torch
import torch.utils.data as data

from src.core import register


__all__ = ['DataLoader']


@register
class DataLoader(data.DataLoader):
    """
    数据加载器封装

    继承自PyTorch的DataLoader，添加了：
    1. 依赖注入支持：通过配置创建
    2. 友好的打印格式

    Attributes:
        dataset: 数据集实例
        batch_size: 批次大小
        num_workers: 工作进程数
        drop_last: 是否丢弃最后不完整的批次
        collate_fn: 批处理函数

    注意：
        __inject__ 指定了dataset和collate_fn通过依赖注入获取
    """

    __inject__ = ['dataset', 'collate_fn']

    def __repr__(self) -> str:
        """
        返回友好的字符串表示

        用于print(DataLoader)时显示关键参数
        """
        format_string = self.__class__.__name__ + "("
        for n in ['dataset', 'batch_size', 'num_workers', 'drop_last', 'collate_fn']:
            format_string += "\n"
            format_string += "    {0}: {1}".format(n, getattr(self, n))
        format_string += "\n)"
        return format_string


@register
def default_collate_fn(items):
    """
    默认批处理函数

    将单个样本组合成batch：
    - 图像张量：在batch维度拼接
    - 目标字典：保留为列表格式

    Args:
        items: 样本列表，每个元素为 (image_tensor, target_dict) 元组

    Returns:
        images: 拼接后的图像张量 [batch_size, C, H, W]
        targets: 目标字典列表，长度为batch_size
    """
    return torch.cat([x[0][None] for x in items], dim=0), [x[1] for x in items]
