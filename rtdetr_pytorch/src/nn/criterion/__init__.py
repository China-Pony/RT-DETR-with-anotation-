"""
Criterion模块初始化文件

Criterion（损失函数）模块提供各种损失函数的注册和封装。

导出内容：
    - CrossEntropyLoss: 交叉熵损失函数

使用示例：
    from src.nn.criterion import CrossEntropyLoss

    criterion = CrossEntropyLoss()
"""

import torch.nn as nn
from src.core import register

# 注册PyTorch的CrossEntropyLoss到全局注册表
# 可以通过配置文件使用 type: CrossEntropyLoss 来创建
CrossEntropyLoss = register(nn.CrossEntropyLoss)
