"""
RT-DETR: Real-time Detection Transformer
RT-DETR主模型定义文件

核心思想：
    - RT-DETR结合了YOLO的实时性和DETR的端到端检测能力
    - 模型采用backbone-encoder-decoder架构
    - 支持多尺度训练和数据增强

作者: lyuwenyu
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import random
import numpy as np

from src.core import register


__all__ = ['RTDETR', ]


@register
class RTDETR(nn.Module):
    """
    RT-DETR主模型类

    采用依赖注入(Dependency Injection)模式，通过字符串名称引用backbone、encoder和decoder模块，
    这种设计使得不同模块可以独立配置和替换，提高了代码的灵活性。

    Attributes:
        backbone: 骨干网络，用于提取图像多尺度特征
        encoder: 编码器，融合和增强多尺度特征
        decoder: 解码器，基于Transformer预测目标框和类别
        multi_scale: 多尺度训练时使用的尺寸列表
    """

    # 依赖注入的模块名称，这些模块会在外部配置中根据字符串名称查找
    __inject__ = ['backbone', 'encoder', 'decoder', ]

    def __init__(self, backbone: nn.Module, encoder, decoder, multi_scale=None):
        """
        初始化RT-DETR模型

        Args:
            backbone: 骨干网络模型，负责提取多尺度特征图
            encoder: 混合编码器，负责特征融合和增强
            decoder: Transformer解码器，负责目标检测预测
            multi_scale: 多尺度训练时的尺寸列表，如[320, 352, 384, 416, 448, 480, 512, 544, 576, 608, 640]
        """
        super().__init__()
        self.backbone = backbone
        self.decoder = decoder
        self.encoder = encoder
        self.multi_scale = multi_scale

    def forward(self, x, targets=None):
        """
        前向传播

        完整的检测流程：
        1. (可选)多尺度训练时随机调整输入尺寸
        2. 骨干网络提取多尺度特征
        3. 编码器融合和增强特征
        4. 解码器输出目标检测结果

        Args:
            x: 输入图像张量，形状为 [batch_size, 3, height, width]
            targets: 训练时的真实标签，包含labels和boxes信息，用于计算损失
                    推理时可设置为None

        Returns:
            推理时: 包含 'pred_logits' (类别预测) 和 'pred_boxes' (边界框预测) 的字典
            训练时: 额外包含辅助损失和去噪元信息
        """
        # 多尺度训练：随机选择输入尺寸，增强模型对不同尺度目标的鲁棒性
        if self.multi_scale and self.training:
            sz = np.random.choice(self.multi_scale)
            x = F.interpolate(x, size=[sz, sz])

        # 骨干网络提取多尺度特征（如ResNet输出的C3/C4/C5特征）
        x = self.backbone(x)

        # 混合编码器融合多尺度特征，增强特征表达能力
        x = self.encoder(x)

        # Transformer解码器预测目标框和类别
        x = self.decoder(x, targets)

        return x

    def deploy(self, ):
        """
        部署模式转换

        将模型切换到部署状态，执行以下操作：
        1. 设置为评估模式
        2. 融合可重参数化模块（如RepVGG块）以加速推理

        Returns:
            self: 返回转换后的模型
        """
        self.eval()
        # 遍历所有模块，将支持转换的模块切换到部署模式
        for m in self.modules():
            if hasattr(m, 'convert_to_deploy'):
                m.convert_to_deploy()
        return self
