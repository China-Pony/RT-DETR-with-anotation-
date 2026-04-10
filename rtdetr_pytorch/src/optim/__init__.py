"""
Optim模块初始化文件

Optim模块提供训练优化相关的组件：

    - ema: 指数移动平均 (Exponential Moving Average)
    - optim: 优化器和学习率调度器
    - amp: 混合精度训练 (Automatic Mixed Precision)

使用示例：
    from src.optim import ModelEMA, AdamW, GradScaler

    # EMA
    ema = ModelEMA(model, decay=0.9999)

    # 优化器
    optimizer = AdamW(model.parameters(), lr=0.0001)

    # AMP
    scaler = GradScaler()

作者: lyuwenyu
"""

from .ema import *
from .optim import *
from .amp import *
