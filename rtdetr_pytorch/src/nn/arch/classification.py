"""
图像分类模块

提供图像分类任务的模型构建组件。

主要功能：
    1. Classification: 分类模型封装（backbone + head）
    2. ClassHead: 分类预测头

使用示例：
    from src.nn import Classification, PResNet, ClassHead

    backbone = PResNet(depth=50)
    head = ClassHead(hidden_dim=2048, num_classes=1000)
    model = Classification(backbone=backbone, head=head)
    logits = model(images)  # [B, 1000]

作者: lyuwenyu
"""

import torch
import torch.nn as nn

from src.core import register


__all__ = ['Classification', 'ClassHead']


@register
class Classification(nn.Module):
    """
    图像分类模型

    简单的分类模型封装，由骨干网络和预测头组成。
    支持依赖注入模式。

    架构：
        输入 -> Backbone -> (可选 Head) -> 输出

    Attributes:
        backbone: 骨干网络，提取特征
        head: 分类预测头，将特征映射到类别
    """

    __inject__ = ['backbone', 'head']  # 依赖注入

    def __init__(self, backbone: nn.Module, head: nn.Module=None):
        """
        Args:
            backbone: 骨干网络，如ResNet
            head: 分类预测头，如ClassHead，None表示直接使用backbone输出
        """
        super().__init__()

        self.backbone = backbone
        self.head = head


    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入图像 [B, 3, H, W]

        Returns:
            分类logits [B, num_classes]
        """
        x = self.backbone(x)

        if self.head is not None:
            x = self.head(x)

        return x


@register
class ClassHead(nn.Module):
    """
    分类预测头

    将CNN特征转换为分类logits：
    1. 全局平均池化：将特征图池化为单个向量
    2. 线性投影：将特征映射到类别空间

    架构：
        features [B, C, H, W] -> GlobalAvgPool -> [B, C] -> Linear -> [B, num_classes]

    Attributes:
        pool: 全局平均池化
        proj: 线性分类器
    """

    def __init__(self, hidden_dim, num_classes):
        """
        Args:
            hidden_dim: 输入特征维度
            num_classes: 类别数量
        """
        super().__init__()

        # 全局平均池化：将任意尺寸的特征图池化为1x1
        self.pool = nn.AdaptiveAvgPool2d(1)

        # 线性分类器：特征 -> 类别logits
        self.proj = nn.Linear(hidden_dim, num_classes)


    def forward(self, x):
        """
        Args:
            x: 特征张量，可以是：
                - [B, C, H, W] 直接特征
                - [B, C] 已池化的特征
                - list/tuple: 取第一个元素

        Returns:
            logits [B, num_classes]
        """
        # 处理多种输入格式
        x = x[0] if isinstance(x, (list, tuple)) else x

        # 全局平均池化
        x = self.pool(x)  # [B, C, 1, 1]

        # 展平
        x = x.reshape(x.shape[0], -1)  # [B, C]

        # 分类
        x = self.proj(x)  # [B, num_classes]
        return x
