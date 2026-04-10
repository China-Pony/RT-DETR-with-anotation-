"""
Arch模块初始化文件

Arch模块提供特定任务的架构组件：

    - Classification: 图像分类模型
    - ClassHead: 分类预测头

使用示例：
    from src.nn.arch import Classification

    model = Classification(backbone, head)
"""

from .classification import *
