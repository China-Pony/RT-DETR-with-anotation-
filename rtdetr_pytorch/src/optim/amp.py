"""
混合精度训练 (Automatic Mixed Precision, AMP) 模块

混合精度训练是一种加速训练同时保持模型精度的方法，通过：
    1. 使用FP16（半精度浮点数）进行大部分计算
    2. 使用FP32（单精度浮点数）存储关键参数
    3. 动态调整梯度缩放防止下溢

核心优势：
    - 显存节省：FP16是FP32的一半大小
    - 计算加速：TensorCore等硬件对FP16有特殊优化
    - 精度保持：自动管理精度，不影响模型准确率

工作原理：
    1. GradScaler：梯度缩放器，防止FP16下溢
    2. autocast：自动将操作转换为适当精度

使用方式：
    # 训练时
    scaler = GradScaler()
    with autocast():
        outputs = model(inputs)
        loss = criterion(outputs, targets)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

参考：
    - PyTorch AMP: https://pytorch.org/docs/stable/amp.html
    - NVIDIA AMP: https://developer.nvidia.com/automatic-mixed-precision

作者: lyuwenyu
"""

import torch
import torch.nn as nn
import torch.cuda.amp as amp


from src.core import register
import src.misc.dist as dist


__all__ = ['GradScaler']


# 注册PyTorch的GradScaler到全局注册表
# 可以通过配置文件使用 type: GradScaler 来创建
GradScaler = register(amp.grad_scaler.GradScaler)
