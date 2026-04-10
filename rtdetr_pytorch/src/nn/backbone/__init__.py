"""
Backbone模块初始化文件

Backbone（骨干网络）负责从输入图像中提取特征。

支持的网络：
    - PResNet: PaddlePaddle风格的ResNet
    - MResNet: 简化版Mini ResNet（用于测试）
    - MobileNetV3: 轻量级网络
    - DLA: Deep Layer Aggregation
    - RegNet: Facebook的RegNet

使用示例：
    from src.nn.backbone import PResNet

    backbone = PResNet(depth=50, return_idx=[1, 2, 3])
    features = backbone(images)  # 返回多尺度特征
"""

from .presnet import *
from .test_resnet import *
from .regnet import *
from .common import *
from .dla import *
from .utils import *
