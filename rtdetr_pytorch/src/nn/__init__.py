"""
NN模块初始化文件

NN模块提供神经网络相关的组件和架构。

子模块：
    - backbone: 骨干网络（ResNet, MobileNet, DLA等）
    - arch: 任务架构（Classification等）
    - criterion: 损失函数

使用示例：
    from src.nn import PResNet
    from src.nn.backbone import ConvNormLayer
"""

from .arch import *
from .criterion import *

# 骨干网络
from .backbone import *
