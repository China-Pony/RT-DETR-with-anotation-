"""
DLA (Deep Layer Aggregation) 骨干网络模块

使用PyTorch Image Models (timm) 库的DLA实现，支持多尺度特征输出。

DLA是一种深度层聚合网络，特点：
    - 密集连接：各层之间有跳跃连接
    - 多尺度特征融合：同时提取不同感受野的特征
    - 层次化结构：从细粒度到粗粒度逐步聚合

参考: https://github.com/rwightman/pytorch-image-models

作者: lyuwenyu
"""

import torch
import torch.nn as nn

import timm


from src.core import register

__all__ = ['DLA']


@register
class DLA(nn.Module):
    """
    DLA骨干网络封装

    基于timm库的DLA实现，支持多尺度特征输出。

    支持的变体：
        - dla34: 基础DLA-34
        - dla46_c: 压缩版DLA-46
        - dla50_c: 压缩版DLA-50
        - dla60_c: 压缩版DLA-60
        - dla60_x: 扩展版DLA-60
        - dla102: 深度版DLA-102
        - 等

    输出特征：
        默认返回多尺度特征 [C3, C4, C5]

    使用示例：
        backbone = DLA(pretrained=True, return_idx=[1, 2, 3])
        features = backbone(images)  # 返回3个尺度的特征
    """

    def __init__(self, name='dla34', pretrained=True, return_idx=[1, 2, 3]):
        """
        Args:
            name: DLA模型名称，默认为'dla34'
            pretrained: 是否加载预训练权重
            return_idx: 返回哪些层的特征索引
        """
        super(DLA, self).__init__()

        # 从timm创建DLA模型
        # pretrained='imagenet'表示加载ImageNet预训练权重
        self.model = timm.create_model(
            name,
            pretrained=pretrained if pretrained else False,
            features_only=True,  # 只返回特征，不返回分类logits
            out_indices=return_idx  # 返回指定索引的特征
        )

        self.out_channels = self.model.feature_info.channels()
        self.out_strides = self.model.feature_info.reduction()


    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入图像 [B, 3, H, W]

        Returns:
            features: 多尺度特征列表
        """
        return self.model(x)
