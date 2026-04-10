"""
边界框操作工具模块 (Box Operations)

提供边界框的各种操作函数，包括格式转换、IoU计算等。

支持的边界框格式：
    - xyxy: [x1, y1, x2, y2]，左上角和右下角坐标
    - xywh: [x, y, w, h]，中心坐标+宽高
    - cxcywh: [cx, cy, w, h]，中心坐标+宽高（归一化）

IoU类型：
    - IoU: 标准交集/并集比
    - GIoU: Generalized IoU，包含外接框的考虑
    - DIoU, CIoU: 更多IoU变体

作者: lyuwenyu
参考: facebookresearch/detr
"""

import torch
from torchvision.ops.boxes import box_area


def box_cxcywh_to_xyxy(x):
    """
    将边界框从中心坐标格式转换为左上右下坐标格式

    输入格式: [center_x, center_y, width, height]（归一化，范围[0,1]）
    输出格式: [x1, y1, x2, y2]（归一化，范围[0,1]）

    数学公式：
        x1 = cx - w/2
        y1 = cy - h/2
        x2 = cx + w/2
        y2 = cy + h/2

    Args:
        x: 输入张量，最后维度为4，格式为[cx, cy, w, h]

    Returns:
        转换后的张量，格式为[x1, y1, x2, y2]
    """
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)


def box_xyxy_to_cxcywh(x):
    """
    将边界框从左上右下坐标格式转换为中心坐标格式

    输入格式: [x1, y1, x2, y2]（归一化，范围[0,1]）
    输出格式: [cx, cy, w, h]（归一化，范围[0,1]）

    数学公式：
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1

    Args:
        x: 输入张量，最后维度为4，格式为[x1, y1, x2, y2]

    Returns:
        转换后的张量，格式为[cx, cy, w, h]
    """
    x0, y0, x1, y1 = x.unbind(-1)
    b = [(x0 + x1) / 2, (y0 + y1) / 2,
         (x1 - x0), (y1 - y0)]
    return torch.stack(b, dim=-1)


def box_iou(boxes1, boxes2):
    """
    计算两组边界框之间的IoU（Intersection over Union）

    IoU = Intersection / Union，表示两个框的重叠程度，范围[0, 1]

    Args:
        boxes1: 第一组边界框，格式为[x1, y1, x2, y2]
        boxes2: 第二组边界框，格式为[x1, y1, x2, y2]

    Returns:
        iou: IoU矩阵，形状为[N, M]，boxes1中每个与boxes2中每个的IoU
        union: 并集矩阵，形状为[N, M]
    """
    area1 = box_area(boxes1)  # boxes1每个框的面积
    area2 = box_area(boxes2)  # boxes2每个框的面积

    # 计算交集的左上角和右下角
    # lt = [N, M, 2]，boxes1每个框与boxes2每个框的交集左上角
    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    # rb = [N, M, 2]，boxes1每个框与boxes2每个框的交集右下角
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])

    # 计算交集宽高（clamp到0避免负值）
    wh = (rb - lt).clamp(min=0)  # [N, M, 2]
    inter = wh[:, :, 0] * wh[:, :, 1]  # [N, M]，交集面积

    # 计算并集面积
    union = area1[:, None] + area2 - inter

    # 计算IoU
    iou = inter / union
    return iou, union


def generalized_box_iou(boxes1, boxes2):
    """
    计算广义IoU (Generalized IoU, GIoU)

    GIoU是IoU的改进版本，解决了两框不重叠时IoU为0的问题：
    - IoU ∈ [0, 1]，不重叠时无法优化
    - GIoU ∈ [-1, 1]，始终有梯度

    数学公式：
        GIoU = IoU - (C - Union) / C
        其中C是包含两个框的最小外接框面积

    当两框完全重叠时，GIoU = IoU = 1
    当两框完全不重叠且距离很远时，GIoU → -1

    参考: https://giou.stanford.edu/

    Args:
        boxes1: 第一组边界框，格式为[x0, y0, x1, y1]
        boxes2: 第二组边界框，格式为[x0, y0, x1, y1]

    Returns:
        GIoU矩阵，形状为[N, M]

    注意:
        输入框必须是有效的（x2 >= x1, y2 >= y1）
    """
    # 断言检查：确保输入框有效
    assert (boxes1[:, 2:] >= boxes1[:, :2]).all()
    assert (boxes2[:, 2:] >= boxes2[:, :2]).all()

    # 计算标准IoU
    iou, union = box_iou(boxes1, boxes2)

    # 计算最小外接框（包含两个框的最小矩形）
    lt = torch.min(boxes1[:, None, :2], boxes2[:, :2])  # 左上角
    rb = torch.max(boxes1[:, None, 2:], boxes2[:, 2:])  # 右下角

    # 外接框面积
    wh = (rb - lt).clamp(min=0)  # [N, M, 2]
    area = wh[:, :, 0] * wh[:, :, 1]  # [N, M]

    # 计算GIoU
    # GIoU = IoU - (C - Union) / C
    #      = IoU - 外接框中非并集部分的比例
    return iou - (area - union) / area


def masks_to_boxes(masks):
    """
    从分割掩码生成边界框

    根据掩码的非零区域计算边界框

    Args:
        masks: 掩码张量，格式为[N, H, W]，N是掩码数量

    Returns:
        边界框张量，格式为[N, 4]，格式为[x_min, y_min, x_max, y_max]
        如果掩码为空，返回全零框
    """
    if masks.numel() == 0:
        return torch.zeros((0, 4), device=masks.device)

    h, w = masks.shape[-2:]

    # 创建网格坐标
    y = torch.arange(0, h, dtype=torch.float)
    x = torch.arange(0, w, dtype=torch.float)
    y, x = torch.meshgrid(y, x)

    # 计算x方向的边界
    x_mask = (masks * x.unsqueeze(0))  # 掩码区域内的x坐标
    x_max = x_mask.flatten(1).max(-1)[0]  # 最大x坐标
    # 使用masked_fill将非掩码区域填充为大值，然后取最小
    x_min = x_mask.masked_fill(~(masks.bool()), 1e8).flatten(1).min(-1)[0]

    # 计算y方向的边界
    y_mask = (masks * y.unsqueeze(0))
    y_max = y_mask.flatten(1).max(-1)[0]
    y_min = y_mask.masked_fill(~(masks.bool()), 1e8).flatten(1).min(-1)[0]

    # 堆叠为边界框
    return torch.stack([x_min, y_min, x_max, y_max], 1)
