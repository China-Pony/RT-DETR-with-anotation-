"""
数据增强变换模块

提供图像和目标检测数据增强的各种变换操作。

主要功能：
    1. 封装PyTorchv2的图像变换为可注册模块
    2. 自定义变换：PadToSize, ConvertBox, RandomIoUCrop等
    3. 支持YAML配置的数据增强流程

支持的变换类型：
    - 图像变换：Resize, RandomHorizontalFlip, RandomCrop等
    - 像素变换：RandomPhotometricDistort（颜色抖动）
    - 目标框变换：SanitizeBoundingBox, ConvertBox等
    - 组合变换：Compose

使用示例（在YAML中配置）：
    train_dataloader:
        transforms:
            - type: RandomHorizontalFlip
            - type: Resize
              size: [640, 640]
            - type: ConvertBox
              out_fmt: cxcywh
              normalize: true

作者: lyuwenyu
参考: torchvision.transforms.v2
"""

import torch
import torch.nn as nn

import torchvision
torchvision.disable_beta_transforms_warning()
from torchvision import datapoints

import torchvision.transforms.v2 as T
import torchvision.transforms.v2.functional as F

from PIL import Image
from typing import Any, Dict, List, Optional

from src.core import register, GLOBAL_CONFIG


__all__ = ['Compose', ]


# ============ 注册PyTorchv2图像变换 ============
# 将PyTorch的图像变换注册到全局注册表，使其可以通过YAML配置创建

RandomPhotometricDistort = register(T.RandomPhotometricDistort)  # 随机颜色扰动
RandomZoomOut = register(T.RandomZoomOut)  # 随机缩放输出
RandomHorizontalFlip = register(T.RandomHorizontalFlip)  # 随机水平翻转
Resize = register(T.Resize)  # 调整大小
ToImageTensor = register(T.ToImageTensor)  # 转换为图像张量
ConvertDtype = register(T.ConvertDtype)  # 转换数据类型
SanitizeBoundingBox = register(T.SanitizeBoundingBox)  # 清理边界框
RandomCrop = register(T.RandomCrop)  # 随机裁剪
Normalize = register(T.Normalize)  # 归一化


@register
class Compose(T.Compose):
    """
    组合变换

    将多个数据变换组合成一个有序的变换管道。
    支持从YAML配置动态创建变换序列。

    工作流程：
        输入 -> Transform1 -> Transform2 -> ... -> 输出

    与PyTorch原生Compose的区别：
        - 支持从配置字典动态创建变换
        - 可以混合使用配置字典和已创建的变换对象
    """

    def __init__(self, ops) -> None:
        """
        初始化Compose

        Args:
            ops: 变换配置列表，可以是：
                - 配置字典列表：[{'type': 'Resize', 'size': [640, 640]}, ...]
                - 已创建的变换对象列表
        """
        transforms = []
        if ops is not None:
            for op in ops:
                if isinstance(op, dict):
                    # 从配置字典创建变换
                    name = op.pop('type')  # 提取变换类型名称
                    # 从全局注册表获取模块并创建实例
                    transfom = getattr(GLOBAL_CONFIG[name]['_pymodule'], name)(**op)
                    transforms.append(transfom)
                elif isinstance(op, nn.Module):
                    # 直接使用已创建的变换对象
                    transforms.append(op)
                else:
                    raise ValueError('Invalid transform config')
        else:
            # 无变换时使用空变换
            transforms = [EmptyTransform(), ]

        super().__init__(transforms=transforms)


@register
class EmptyTransform(T.Transform):
    """
    空变换

    一个不执行任何操作的变换，直接返回输入。
    用于在没有指定变换时作为默认变换。
    """

    def __init__(self) -> None:
        super().__init__()

    def forward(self, *inputs):
        """直接返回输入"""
        inputs = inputs if len(inputs) > 1 else inputs[0]
        return inputs


@register
class PadToSize(T.Pad):
    """
    填充到指定尺寸

    将图像填充到指定的尺寸，通常用于将不同大小的图像统一为相同尺寸。
    填充只在右侧和底部进行，不改变图像内容的位置。

    示例：
        输入图像 480x360 -> PadToSize(640, 640) -> 640x640
        填充区域用指定值填充

    Attributes:
        spatial_size: 目标尺寸 (height, width)
        fill: 填充值
        padding_mode: 填充模式
    """

    _transformed_types = (
        Image.Image,
        datapoints.Image,
        datapoints.Video,
        datapoints.Mask,
        datapoints.BoundingBox,
    )

    def __init__(self, spatial_size, fill=0, padding_mode='constant') -> None:
        """
        初始化PadToSize

        Args:
            spatial_size: 目标尺寸，可以是int或(height, width)元组
            fill: 填充值
            padding_mode: 填充模式：'constant', 'edge', 'reflect', 'symmetric'
        """
        if isinstance(spatial_size, int):
            spatial_size = (spatial_size, spatial_size)

        self.spatial_size = spatial_size
        super().__init__(0, fill, padding_mode)

    def _get_params(self, flat_inputs: List[Any]) -> Dict[str, Any]:
        """
        计算填充参数

        计算需要填充的像素数，使得图像达到目标尺寸。
        """
        sz = F.get_spatial_size(flat_inputs[0])
        h, w = self.spatial_size[0] - sz[0], self.spatial_size[1] - sz[1]
        self.padding = [0, 0, w, h]
        return dict(padding=self.padding)

    def make_params(self, flat_inputs: List[Any]) -> Dict[str, Any]:
        """兼容性别名"""
        return self._get_params(flat_inputs)

    def _transform(self, inpt: Any, params: Dict[str, Any]) -> Any:
        """执行填充变换"""
        fill = self._fill[type(inpt)]
        padding = params['padding']
        return F.pad(inpt, padding=padding, fill=fill, padding_mode=self.padding_mode)

    def transform(self, inpt: Any, params: Dict[str, Any]) -> Any:
        """兼容性别名"""
        return self._transform(inpt, params)

    def __call__(self, *inputs: Any) -> Any:
        """前向传播"""
        outputs = super().forward(*inputs)
        # 在返回的元组中包含填充信息（用于目标框坐标调整）
        if len(outputs) > 1 and isinstance(outputs[1], dict):
            outputs[1]['padding'] = torch.tensor(self.padding)
        return outputs


@register
class RandomIoUCrop(T.RandomIoUCrop):
    """
    随机IoU裁剪

    继承自PyTorch的RandomIoUCrop，以一定概率执行IoU裁剪。
    主要用于目标检测数据增强，通过裁剪提高模型对遮挡的鲁棒性。

    与父类的区别：
        - 添加了概率参数p，只有当随机数大于等于p时才执行裁剪
        - 增加了数据增强的随机性
    """

    def __init__(self, min_scale: float = 0.3, max_scale: float = 1,
                 min_aspect_ratio: float = 0.5, max_aspect_ratio: float = 2,
                 sampler_options: Optional[List[float]] = None, trials: int = 40,
                 p: float = 1.0):
        """
        初始化随机IoU裁剪

        Args:
            min_scale: 最小裁剪面积比例
            max_scale: 最大裁剪面积比例
            min_aspect_ratio: 最小宽高比
            max_aspect_ratio: 最大宽高比
            sampler_options: IoU采样选项列表
            trials: 最大尝试次数
            p: 执行裁剪的概率
        """
        super().__init__(min_scale, max_scale, min_aspect_ratio, max_aspect_ratio, sampler_options, trials)
        self.p = p

    def __call__(self, *inputs: Any) -> Any:
        """以概率p执行裁剪"""
        if torch.rand(1) >= self.p:
            return inputs if len(inputs) > 1 else inputs[0]

        return super().forward(*inputs)


@register
class ConvertBox(T.Transform):
    """
    边界框格式转换

    在不同的边界框格式之间转换：
    - XYXY: [x1, y1, x2, y2] 左上角+右下角
    - CXCYWH: [cx, cy, w, h] 中心点+宽高

    同时支持归一化操作。

    使用示例：
        ConvertBox(out_fmt='cxcywh', normalize=True)
        # 输入: [100, 100, 200, 200] (xyxy, 像素)
        # 输出: [0.3, 0.3, 0.3, 0.3] (cxcywh, 归一化)
    """

    _transformed_types = (
        datapoints.BoundingBox,
    )

    def __init__(self, out_fmt='', normalize=False) -> None:
        """
        初始化ConvertBox

        Args:
            out_fmt: 输出格式，'xyxy'或'cxcywh'，空字符串表示不转换
            normalize: 是否归一化到[0, 1]
        """
        super().__init__()
        self.out_fmt = out_fmt
        self.normalize = normalize

        # 支持的格式映射
        self.data_fmt = {
            'xyxy': datapoints.BoundingBoxFormat.XYXY,
            'cxcywh': datapoints.BoundingBoxFormat.CXCYWH
        }

    def _transform(self, inpt: Any, params: Dict[str, Any]) -> Any:
        """执行边界框转换"""
        if self.out_fmt:
            # 格式转换
            spatial_size = inpt.spatial_size
            in_fmt = inpt.format.value.lower()
            inpt = torchvision.ops.box_convert(inpt, in_fmt=in_fmt, out_fmt=self.out_fmt)
            # 重新包装为BoundingBox对象
            inpt = datapoints.BoundingBox(
                inpt,
                format=self.data_fmt[self.out_fmt],
                spatial_size=spatial_size
            )

        if self.normalize:
            # 归一化：将坐标除以图像尺寸
            inpt = inpt / torch.tensor(inpt.spatial_size[::-1]).tile(2)[None]

        return inpt

    def transform(self, inpt: Any, params: Dict[str, Any]) -> Any:
        """兼容性别名"""
        return self._transform(inpt, params)
