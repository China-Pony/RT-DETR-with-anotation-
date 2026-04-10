"""
优化器和学习率调度器注册模块

将PyTorch内置的优化器和学习率调度器注册到全局注册表，
使其可以通过配置文件（如YAML）动态创建。

核心功能：
    1. 优化器注册：SGD、Adam、AdamW等
    2. 学习率调度器注册：MultiStepLR、CosineAnnealingLR等

使用方式（在YAML配置中）：
    optimizer:
        type: AdamW
        lr: 0.0001
        weight_decay: 0.0001

    lr_scheduler:
        type: MultiStepLR
        milestones: [36, 38]
        gamma: 0.1

作者: lyuwenyu
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler

from src.core import register


__all__ = [
    'AdamW',     # AdamW优化器
    'SGD',       # SGD优化器
    'Adam',      # Adam优化器
    'MultiStepLR',          # 多步学习率调度器
    'CosineAnnealingLR',   # 余弦退火学习率调度器
    'OneCycleLR',           # 单周期学习率调度器
    'LambdaLR'              # 自定义函数学习率调度器
]


# ============ 优化器注册 ============
# 使用@register装饰器将PyTorch优化器注册到全局注册表
# 注册后可以通过字符串名称在配置文件中创建实例

SGD = register(optim.SGD)      # 随机梯度下降优化器
Adam = register(optim.Adam)     # Adam优化器
AdamW = register(optim.AdamW)   # AdamW优化器（带权重衰减）


# ============ 学习率调度器注册 ============
# 学习率调度器在训练过程中自动调整学习率
# 合理的学习率调度可以加速收敛并提升性能

MultiStepLR = register(lr_scheduler.MultiStepLR)        # 多步调度：按指定里程碑降低学习率
CosineAnnealingLR = register(lr_scheduler.CosineAnnealingLR)  # 余弦退火：按余弦曲线调整学习率
OneCycleLR = register(lr_scheduler.OneCycleLR)          # 单周期：从低到高再到低
LambdaLR = register(lr_scheduler.LambdaLR)              # 自定义：使用lambda函数调整学习率
