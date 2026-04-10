"""
指数移动平均 (Exponential Moving Average, EMA) 模块

EMA是一种模型参数平滑技术，通过对模型参数进行指数加权平均来获得更稳定的模型。
在目标检测、图像分割等任务中，EMA often improves模型性能和泛化能力。

核心思想：
    - 训练过程中维护一套独立的模型参数（EMA模型）
    - EMA参数是原始参数的指数移动平均
    - 推理时使用EMA模型而非训练模型

数学公式：
    θ_ema(t) = decay * θ_ema(t-1) + (1 - decay) * θ(t)

其中：
    - θ_ema(t): t时刻的EMA参数
    - θ(t): t时刻的原始参数
    - decay: 衰减率，通常为0.9999

EMA衰减策略：
    - 固定衰减：始终使用固定的decay值
    - 指数衰减：warmup期间逐渐增加decay，帮助早期训练稳定

参考：
    - Ultralytics YOLOv5: https://github.com/ultralytics/yolov5
    - PyTorch Image Models: https://github.com/rwightman/pytorch-image-models
    - TensorFlow EMA: https://www.tensorflow.org/api_docs/python/tf/train/ExponentialMovingAverage

作者: lyuwenyu
"""

import torch
import torch.nn as nn
import math
from copy import deepcopy


from src.core import register
import src.misc.dist as dist


__all__ = ['ModelEMA']


@register
class ModelEMA(object):
    """
    模型指数移动平均

    维护模型参数的指数移动平均，用于稳定训练和提升性能。

    工作原理：
        1. 创建模型副本作为EMA模型（eval模式，FP32）
        2. 训练每个step后，使用指数移动平均更新EMA模型参数
        3. 推理时使用EMA模型替代原始模型

    EMA更新公式（带warmup的指数衰减）：
        decay = base_decay * (1 - exp(-step / warmups))
        θ_ema = decay * θ_ema + (1 - decay) * θ

    特点：
        - 只在训练时更新，不影响推理速度
        - 衰减率从低到高逐渐增加（warmup期间）
        - 可选择是否包含buffers（如BatchNorm的统计量）

    使用示例：
        # 创建EMA
        ema = ModelEMA(model, decay=0.9999, warmups=2000)

        # 训练循环
        for epoch in range(num_epochs):
            for batch in dataloader:
                optimizer.step()
                ema.update(model)  # 更新EMA模型

        # 推理时使用EMA模型
        ema_model = ema.module
    """

    def __init__(self, model: nn.Module, decay: float=0.9999, warmups: int=2000):
        """
        初始化EMA

        Args:
            model: 要跟踪的模型
            decay: 基础衰减率，默认0.9999
            warmups: warmup步数，在这段期间衰减率从0逐渐增加到base_decay
        """
        super().__init__()

        # 深拷贝模型作为EMA模型
        # de_parallel: 如果模型被DDP包装，先解包
        self.module = deepcopy(dist.de_parallel(model)).eval()  # EMA模型设为eval模式，FP32精度

        # 如果使用GPU，可以切换到FP16加速（已注释）
        # if next(model.parameters()).device.type != 'cpu':
        #     self.module.half()

        self.decay = decay              # 基础衰减率
        self.warmups = warmups          # warmup步数
        self.updates = 0               # EMA更新次数计数器

        # 衰减函数：warmup期间指数增长到base_decay
        # decay(t) = base_decay * (1 - exp(-t / warmups))
        # t=0时: decay = base_decay * (1 - 1) = 0（低衰减，EMA快速跟踪）
        # t→∞时: decay → base_decay（高衰减，EMA缓慢更新）
        self.decay_fn = lambda x: decay * (1 - math.exp(-x / warmups))

        # 冻结所有参数，不参与梯度计算
        for p in self.module.parameters():
            p.requires_grad_(False)


    def update(self, model: nn.Module):
        """
        更新EMA模型参数

        执行一次指数移动平均更新：
        θ_ema_new = decay * θ_ema_old + (1 - decay) * θ_current

        Args:
            model: 当前训练模型（从中提取参数）
        """
        with torch.no_grad():  # 不需要梯度
            self.updates += 1
            # 计算当前衰减率（warmup期间逐渐增加）
            d = self.decay_fn(self.updates)

            # 获取当前模型参数
            msd = dist.de_parallel(model).state_dict()

            # 对每个参数执行EMA更新
            for k, v in self.module.state_dict().items():
                if v.dtype.is_floating_point:  # 只处理浮点参数
                    v *= d                      # 旧值乘以衰减率
                    v += (1 - d) * msd[k].detach()  # 加上新值的加权


    def to(self, *args, **kwargs):
        """
        移动EMA模型到指定设备

        Args:
            *args, **kwargs: torch.to()的参数

        Returns:
            self
        """
        self.module = self.module.to(*args, **kwargs)
        return self


    def update_attr(self, model, include=(), exclude=('process_group', 'reducer')):
        """
        从训练模型复制属性到EMA模型

        用于同步模型的一些配置属性（如dropout层的行为模式等）

        Args:
            model: 源模型
            include: 要复制的属性白名单
            exclude: 要排除的属性黑名单
        """
        self.copy_attr(self.module, model, include, exclude)


    @staticmethod
    def copy_attr(a, b, include=(), exclude=()):
        """
        从模型b复制属性到模型a

        Args:
            a: 目标模型
            b: 源模型
            include: 只复制的属性列表
            exclude: 不复制的属性列表
        """
        # 遍历源模型的所有属性
        for k, v in b.__dict__.items():
            # 跳过以下情况：
            # 1. 限定了include但属性不在其中
            # 2. 属性名以下划线开头（私有属性）
            # 3. 属性在exclude列表中
            if (len(include) and k not in include) or k.startswith('_') or k in exclude:
                continue
            else:
                setattr(a, k, v)


    def state_dict(self, ):
        """
        获取EMA状态字典

        用于保存和恢复训练状态

        Returns:
            dict: 包含module、updates、warmups的字典
        """
        return dict(
            module=self.module.state_dict(),
            updates=self.updates,
            warmups=self.warmups
        )


    def load_state_dict(self, state):
        """
        加载EMA状态字典

        Args:
            state: 包含EMA状态的字典
        """
        self.module.load_state_dict(state['module'])
        if 'updates' in state:
            self.updates = state['updates']


    def forwad(self, ):
        """不支持前向传播，只是一个参数容器"""
        raise RuntimeError('ema...')


    def extra_repr(self) -> str:
        """
        返回额外的表示信息（用于print）
        """
        return f'decay={self.decay}, warmups={self.warmups}'



class ExponentialMovingAverage(torch.optim.swa_utils.AveragedModel):
    """
    PyTorch内置的EMA封装

    使用PyTorch自带的AveragedModel实现，功能与ModelEMA类似。
    这是PyTorch 1.6+提供的标准实现。

    EMA更新公式：
        ema_avg = decay * avg_model_param + (1 - decay) * model_param

    与ModelEMA的区别：
        - 使用PyTorch内置实现
        - 使用固定的衰减函数

    参考: https://pytorch.org/docs/stable/optim.html#custom-averaging-strategies
    """

    def __init__(self, model, decay, device="cpu", use_buffers=True):
        """
        初始化EMA

        Args:
            model: 要跟踪的模型
            decay: 衰减率
            device: 设备
            use_buffers: 是否包含buffers（如BatchNorm统计量）
        """
        self.decay_fn = lambda x: decay * (1 - math.exp(-x / 2000))

        def ema_avg(avg_model_param, model_param, num_averaged):
            """
            自定义EMA平均函数

            Args:
                avg_model_param: 历史平均参数
                model_param: 当前参数
                num_averaged: 已平均的样本数

            Returns:
                新的平均参数
            """
            decay = self.decay_fn(num_averaged)
            return decay * avg_model_param + (1 - decay) * model_param

        super().__init__(model, device, ema_avg, use_buffers=use_buffers)
