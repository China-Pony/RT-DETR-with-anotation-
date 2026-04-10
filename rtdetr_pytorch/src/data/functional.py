"""
数据增强底层函数模块

提供图像和目标检测数据增强的底层操作函数。

这些函数是数据增强的基础构件，被transforms.py中的高级变换类调用。

主要功能：
    1. 插值函数：支持空batch的图像缩放
    2. 裁剪函数：图像和目标框的同步裁剪
    3. 翻转函数：图像和目标框的水平翻转
    4. 缩放函数：图像和目标框的同步缩放
    5. 填充函数：图像和目标框的填充

目标框格式：
    所有目标框使用XYXY格式 [x1, y1, x2, y2]

作者: lyuwenyu
参考: torchvision, DETR
"""

import torch
import torchvision.transforms.functional as F

from packaging import version
from typing import Optional, List
from torch import Tensor

# 处理PyTorch和torchvision版本兼容性问题
import torchvision
if version.parse(torchvision.__version__) < version.parse('0.7'):
    from torchvision.ops import _new_empty_tensor
    from torchvision.ops.misc import _output_size


def interpolate(input, size=None, scale_factor=None, mode="nearest", align_corners=None):
    """
    图像插值缩放

    兼容PyTorch 0.5版本的空batch支持。
    当batch为空时，某些版本的PyTorch无法正常处理插值操作。

    Args:
        input: 输入张量 [B, C, H, W]
        size: 目标尺寸
        scale_factor: 缩放因子
        mode: 插值模式：'nearest', 'bilinear', 'bicubic'等
        align_corners: 对齐角点参数

    Returns:
        缩放后的张量
    """
    if version.parse(torchvision.__version__) < version.parse('0.7'):
        if input.numel() > 0:
            return torch.nn.functional.interpolate(
                input, size, scale_factor, mode, align_corners
            )

        output_shape = _output_size(2, input, size, scale_factor)
        output_shape = list(input.shape[:-2]) + list(output_shape)
        return _new_empty_tensor(input, output_shape)
    else:
        return torchvision.ops.misc.interpolate(input, size, scale_factor, mode, align_corners)


def crop(image, target, region):
    """
    裁剪图像和目标框

    同步裁剪图像和所有相关的目标框、掩码等。
    裁剪后自动移除面积为零的无效目标。

    Args:
        image: PIL图像
        target: 目标字典，包含:
            - boxes: 边界框列表 [N, 4]，XYXY格式
            - labels: 类别标签 [N]
            - area: 框面积 [N]
            - masks: 分割掩码 [N, H, W]
            - iscrowd: 拥挤标志 [N]
        region: 裁剪区域 (i, j, h, w)
            - i: 裁剪区域左上角y坐标
            - j: 裁剪区域左上角x坐标
            - h: 裁剪区域高度
            - w: 裁剪区域宽度

    Returns:
        cropped_image: 裁剪后的图像
        target: 更新后的目标字典

    处理逻辑：
        1. 裁剪图像
        2. 调整目标框坐标（减去裁剪偏移）
        3. 裁剪掩码
        4. 移除无效目标（框面积为0）
    """
    cropped_image = F.crop(image, *region)

    target = target.copy()
    i, j, h, w = region

    # 更新图像尺寸
    target["size"] = torch.tensor([h, w])

    # 需要同步更新的字段
    fields = ["labels", "area", "iscrowd"]

    # ============ 裁剪边界框 ============
    if "boxes" in target:
        boxes = target["boxes"]
        max_size = torch.as_tensor([w, h], dtype=torch.float32)
        # 调整坐标：减去裁剪偏移
        cropped_boxes = boxes - torch.as_tensor([j, i, j, i])
        # 限制框在裁剪区域内
        cropped_boxes = torch.min(cropped_boxes.reshape(-1, 2, 2), max_size)
        cropped_boxes = cropped_boxes.clamp(min=0)
        # 计算裁剪后的框面积
        area = (cropped_boxes[:, 1, :] - cropped_boxes[:, 0, :]).prod(dim=1)
        target["boxes"] = cropped_boxes.reshape(-1, 4)
        target["area"] = area
        fields.append("boxes")

    # ============ 裁剪掩码 ============
    if "masks" in target:
        target['masks'] = target['masks'][:, i:i + h, j:j + w]
        fields.append("masks")

    # ============ 移除无效目标 ============
    if "boxes" in target or "masks" in target:
        # 优先使用boxes判断有效目标
        if "boxes" in target:
            cropped_boxes = target['boxes'].reshape(-1, 2, 2)
            # 有效框：右下角坐标大于左上角坐标
            keep = torch.all(cropped_boxes[:, 1, :] > cropped_boxes[:, 0, :], dim=1)
        else:
            keep = target['masks'].flatten(1).any(1)

        # 保留有效目标
        for field in fields:
            target[field] = target[field][keep]

    return cropped_image, target


def hflip(image, target):
    """
    水平翻转图像和目标框

    翻转图像并同步翻转所有目标框的坐标。
    目标框的x坐标需要镜像映射。

    数学推导：
        设图像宽度为w，原始框左上角x1，右下角x2
        翻转后：x1' = w - x2, x2' = w - x1

    Args:
        image: PIL图像
        target: 目标字典

    Returns:
        flipped_image: 翻转后的图像
        target: 更新后的目标字典
    """
    flipped_image = F.hflip(image)

    w, h = image.size

    target = target.copy()

    # ============ 翻转边界框 ============
    if "boxes" in target:
        boxes = target["boxes"]
        # 翻转公式：x' = w - x
        # [x1, y1, x2, y2] -> [w-x2, y1, w-x1, y2]
        boxes = boxes[:, [2, 1, 0, 3]] * torch.as_tensor([-1, 1, -1, 1]) + torch.as_tensor([w, 0, w, 0])
        target["boxes"] = boxes

    # ============ 翻转掩码 ============
    if "masks" in target:
        target['masks'] = target['masks'].flip(-1)

    return flipped_image, target


def resize(image, target, size, max_size=None):
    """
    调整图像和目标框大小

    同步缩放图像和所有目标框坐标，同时更新面积等信息。

    Args:
        image: PIL图像
        target: 目标字典
        size: 目标尺寸，可以是：
            - int: 短边目标尺寸，保持宽高比
            - (w, h) tuple: 固定宽高
        max_size: 长边最大尺寸限制

    Returns:
        rescaled_image: 缩放后的图像
        target: 更新后的目标字典
    """
    # ============ 计算目标尺寸 ============
    def get_size_with_aspect_ratio(image_size, size, max_size=None):
        """
        保持宽高比的尺寸计算

        Args:
            image_size: 原始尺寸 (w, h)
            size: 目标短边尺寸
            max_size: 长边最大限制

        Returns:
            (height, width): 目标尺寸
        """
        w, h = image_size

        if max_size is not None:
            # 限制长边不超过max_size
            min_original_size = float(min((w, h)))
            max_original_size = float(max((w, h)))
            if max_original_size / min_original_size * size > max_size:
                size = int(round(max_size * min_original_size / max_original_size))

        # 根据宽高比计算目标尺寸
        if (w <= h and w == size) or (h <= w and h == size):
            return (h, w)

        if w < h:
            ow = size
            oh = int(size * h / w)
        else:
            oh = size
            ow = int(size * w / h)

        return (oh, ow)

    def get_size(image_size, size, max_size=None):
        """解析size参数"""
        if isinstance(size, (list, tuple)):
            return size[::-1]  # PIL使用 (width, height)，但F.resize需要 (height, width)
        else:
            return get_size_with_aspect_ratio(image_size, size, max_size)

    size = get_size(image.size, size, max_size)

    # ============ 缩放图像 ============
    rescaled_image = F.resize(image, size)

    if target is None:
        return rescaled_image, None

    # ============ 计算缩放比例 ============
    ratios = tuple(float(s) / float(s_orig) for s, s_orig in zip(rescaled_image.size, image.size))
    ratio_width, ratio_height = ratios

    target = target.copy()

    # ============ 缩放边界框 ============
    if "boxes" in target:
        boxes = target["boxes"]
        scaled_boxes = boxes * torch.as_tensor([ratio_width, ratio_height, ratio_width, ratio_height])
        target["boxes"] = scaled_boxes

    # ============ 缩放面积 ============
    if "area" in target:
        area = target["area"]
        scaled_area = area * (ratio_width * ratio_height)
        target["area"] = scaled_area

    # 更新尺寸记录
    h, w = size
    target["size"] = torch.tensor([h, w])

    # ============ 缩放掩码 ============
    if "masks" in target:
        target['masks'] = interpolate(
            target['masks'][:, None].float(), size, mode="nearest")[:, 0] > 0.5

    return rescaled_image, target


def pad(image, target, padding):
    """
    填充图像和目标框

    通常在图像右下方进行填充，将图像填充到指定尺寸。
    填充后更新目标框的相关信息。

    Args:
        image: PIL图像
        target: 目标字典
        padding: 填充尺寸 (left, top, right, bottom)

    Returns:
        padded_image: 填充后的图像
        target: 更新后的目标字典
    """
    # 假设只在右下角填充
    padded_image = F.pad(image, (0, 0, padding[0], padding[1]))

    if target is None:
        return padded_image, None

    target = target.copy()
    target["size"] = torch.tensor(padded_image.size[::-1])

    # ============ 填充掩码 ============
    if "masks" in target:
        target['masks'] = torch.nn.functional.pad(target['masks'], (0, padding[0], 0, padding[1]))

    return padded_image, target
