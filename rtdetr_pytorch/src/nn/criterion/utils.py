"""
损失函数工具模块

提供损失函数相关的辅助函数。

主要功能：
    - format_target: 格式化目标标签用于损失计算

作者: lyuwenyu
"""

import torch
import torchvision



def format_target(targets):
    """
    格式化目标标签

    将目标字典列表转换为统一的tensor格式，便于后续损失计算。
    执行以下转换：
    1. 边界框格式转换：XYXY -> CXCYWH
    2. 添加图像ID：标识每个目标属于哪张图像
    3. 拼接所有目标

    Args:
        targets: 目标字典列表，每个元素包含：
            - boxes: 边界框 [N, 4]，XYXY格式
            - labels: 类别标签 [N]

    Returns:
        tensor: 格式化后的目标张量 [total_targets, 6]
            每行格式：[image_id, label, cx, cy, w, h]
            - image_id: 图像编号
            - label: 类别标签
            - cx, cy, w, h: 边界框（中心+宽高，归一化）

    示例：
        targets = [
            {'boxes': tensor([[10, 20, 50, 60]]), 'labels': tensor([1])},
            {'boxes': tensor([[100, 200, 150, 300]]), 'labels': tensor([5])}
        ]
        result = format_target(targets)
        # result: tensor([
        #     [0, 1, 0.15, 0.2, 0.1, 0.1],   # 来自第一张图
        #     [1, 5, 0.625, 0.5, 0.125, 0.2]  # 来自第二张图
        # ])
    """
    outputs = []

    for i, tgt in enumerate(targets):
        # 转换边界框格式：XYXY -> CXCYWH
        boxes = torchvision.ops.box_convert(tgt['boxes'], in_fmt='xyxy', out_fmt='cxcywh')

        # 调整形状以便拼接
        labels = tgt['labels'].reshape(-1, 1)      # [N, 1]
        boxes = boxes.reshape(-1, 4)               # [N, 4]
        im_ids = torch.ones_like(labels) * i       # [N, 1]，每行的图像ID

        # 拼接：[image_id, label, cx, cy, w, h]
        outputs.append(torch.cat([im_ids, labels, boxes], dim=1))

    # 拼接所有图像的目标
    return torch.cat(outputs, dim=0)
