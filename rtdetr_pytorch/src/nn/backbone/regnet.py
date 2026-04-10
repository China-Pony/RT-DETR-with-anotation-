"""
RegNet骨干网络模块

使用HuggingFace的RegNet实现，支持多尺度特征输出。

RegNet是一种由Facebook AI设计的网络架构，
通过系统的网络设计空间探索发现。
特点：
    - 简洁的参数化设计
    - 良好的性能和效率平衡
    - 支持多尺度特征输出

参考: https://github.com/facebookresearch/RegNet

作者: lyuwenyu
"""

import torch
import torch.nn as nn
from transformers import RegNetModel


from src.core import register

__all__ = ['RegNet']


@register
class RegNet(nn.Module):
    """
    RegNet骨干网络封装

    基于HuggingFace的RegNet实现，
    返回指定层的多尺度特征输出。

    输出特征：
        默认返回第2、3、4层（对应stride 8、16、32）

    使用示例：
        backbone = RegNet(configuration)
        features = backbone(images)  # 返回3个尺度的特征
    """

    def __init__(self, configuration, return_idx=[0, 1, 2, 3]):
        """
        Args:
            configuration: HuggingFace模型配置
            return_idx: 返回哪些层的特征索引
        """
        super(RegNet, self).__init__()

        # 加载预训练的RegNet模型
        self.model = RegNetModel.from_pretrained("facebook/regnet-y-040")
        self.return_idx = return_idx


    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入图像 [B, 3, H, W]

        Returns:
            x: 指定层的隐藏状态列表 [C3, C4, C5]
        """
        # 获取所有隐藏状态
        outputs = self.model(x, output_hidden_states=True)

        # 提取第2、3、4层的隐藏状态
        # outputs.hidden_states[0]是嵌入层输出
        # outputs.hidden_states[1-4]是各阶段输出
        x = outputs.hidden_states[2:5]

        return x
