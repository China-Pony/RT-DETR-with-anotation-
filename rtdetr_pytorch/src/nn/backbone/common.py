"""
骨干网络通用组件模块

提供骨干网络构建所需的通用组件和工具函数。

主要功能：
    1. ConvNormLayer: 卷积+归一化+激活的组合层
    2. FrozenBatchNorm2d: 冻结的BatchNorm（推理时不更新统计量）
    3. get_activation: 根据字符串获取激活函数

这些组件被各种骨干网络共享使用。

作者: lyuwenyu
参考: DETR, torchvision
"""

import torch
import torch.nn as nn



class ConvNormLayer(nn.Module):
    """
    卷积归一化激活组合层

    标准CNN基础组件，按顺序执行：
    1. Conv2d: 卷积操作
    2. BatchNorm2d: 批归一化
    3. Activation: 激活函数

    这种组合在许多CNN架构中广泛使用，如ResNet、VGG等。

    前向传播：
        x -> Conv2d -> BatchNorm2d -> Activation -> out
    """

    def __init__(self, ch_in, ch_out, kernel_size, stride, padding=None, bias=False, act=None):
        """
        Args:
            ch_in: 输入通道数
            ch_out: 输出通道数
            kernel_size: 卷积核大小
            stride: 卷积步长
            padding: 填充大小，默认为(kernel_size-1)//2
            bias: 是否使用偏置（BatchNorm时会忽略）
            act: 激活函数类型，如'relu', 'silu', 'gelu', None
        """
        super().__init__()

        # 卷积层
        self.conv = nn.Conv2d(
            ch_in,
            ch_out,
            kernel_size,
            stride,
            padding=(kernel_size-1)//2 if padding is None else padding,
            bias=bias)

        # 批归一化层
        self.norm = nn.BatchNorm2d(ch_out)

        # 激活函数
        self.act = nn.Identity() if act is None else get_activation(act)


    def forward(self, x):
        """
        前向传播：卷积 -> 归一化 -> 激活
        """
        return self.act(self.norm(self.conv(x)))


class FrozenBatchNorm2d(nn.Module):
    """
    冻结的BatchNorm2d

    在目标检测等任务中，通常使用预训练的Backbone。
    为了保持预训练权重的有效性，BatchNorm的统计量（均值、方差）
    和可学习参数（gamma、beta）在训练时保持不变。

    数学公式：
        y = (x - mean) / sqrt(var + eps) * gamma + beta

    与普通BatchNorm的区别：
        - running_mean/var 在训练时也不更新
        - 不使用batch统计量
        - 始终使用固定的gamma和beta

    参考: DETR, torchvision.ops.misc
    """

    def __init__(self, num_features, eps=1e-5):
        """
        Args:
            num_features: 特征通道数
            eps: 数值稳定性参数
        """
        super(FrozenBatchNorm2d, self).__init__()
        n = num_features

        # 注册为buffer（非可学习参数，但会保存到checkpoint）
        self.register_buffer("weight", torch.ones(n))       # gamma
        self.register_buffer("bias", torch.zeros(n))        # beta
        self.register_buffer("running_mean", torch.zeros(n))  # 均值
        self.register_buffer("running_var", torch.ones(n))    # 方差
        self.eps = eps
        self.num_features = n


    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        """
        从state_dict加载时，删除num_batches_tracked参数

        FrozenBatchNorm不需要跟踪batch数量
        """
        num_batches_tracked_key = prefix + 'num_batches_tracked'
        if num_batches_tracked_key in state_dict:
            del state_dict[num_batches_tracked_key]

        # 调用父类的加载方法
        super(FrozenBatchNorm2d, self)._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs)


    def forward(self, x):
        """
        前向传播：使用固定的统计量和参数进行归一化

        数学推导：
            y = (x - mean) / sqrt(var + eps) * gamma + beta
            写成融合形式：y = x * (gamma/sqrt(var+eps)) + (beta - mean*gamma/sqrt(var+eps))

        Args:
            x: 输入张量 [B, C, H, W]

        Returns:
            归一化后的张量
        """
        # 将参数reshape为与输入兼容的形状
        w = self.weight.reshape(1, -1, 1, 1)     # [1, C, 1, 1]
        b = self.bias.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)

        # 计算缩放因子和偏置
        scale = w * (rv + self.eps).rsqrt()  # gamma / sqrt(var + eps)
        bias = b - rm * scale                  # beta - mean * gamma / sqrt(var + eps)

        # 融合操作
        return x * scale + bias


    def extra_repr(self):
        """
        额外的表示信息（用于print）
        """
        return (
            "{num_features}, eps={eps}".format(**self.__dict__)
        )


def get_activation(act: str, inpace: bool=True):
    """
    根据字符串名称获取激活函数

    Args:
        act: 激活函数名称，支持：
            - 'silu': SiLU/Swish激活函数
            - 'relu': ReLU激活函数
            - 'leaky_relu': LeakyReLU激活函数
            - 'gelu': Gaussian Error Linear Unit
            - None: 恒等映射 (Identity)
        inpace: 是否使用inplace操作（节省内存）

    Returns:
        激活函数模块

    示例：
        get_activation('relu') -> nn.ReLU()
        get_activation('silu') -> nn.SiLU()
        get_activation(None) -> nn.Identity()
    """
    act = act.lower()

    if act == 'silu':
        m = nn.SiLU()

    elif act == 'relu':
        m = nn.ReLU()

    elif act == 'leaky_relu':
        m = nn.LeakyReLU()

    elif act == 'silu':
        m = nn.SiLU()

    elif act == 'gelu':
        m = nn.GELU()

    elif act is None:
        m = nn.Identity()

    elif isinstance(act, nn.Module):
        m = act

    else:
        raise RuntimeError('')

    # 如果支持inplace参数，设置它
    if hasattr(m, 'inplace'):
        m.inplace = inpace

    return m
