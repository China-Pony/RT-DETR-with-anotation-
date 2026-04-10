"""
RT-DETR工具函数模块

提供各种辅助函数，包括：
- 激活函数获取
- 逆sigmoid函数
- 可变形注意力核心计算
- 偏置初始化

作者: lyuwenyu
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def inverse_sigmoid(x: torch.Tensor, eps: float=1e-5) -> torch.Tensor:
    """
    计算逆sigmoid函数

    逆sigmoid是将sigmoid输出反向映射回输入空间的操作：
        y = sigmoid(x) = 1 / (1 + exp(-x))
        x = inverse_sigmoid(y) = log(y / (1 - y))

    主要用途：
        1. 在logit空间（sigmoid之前）存储和操作概率值
        2. 便于加减运算（如残差连接）
        3. 数值稳定性更好

    数学公式：
        x = log(y / (1 - y))
        其中y被裁剪到(eps, 1-eps)范围以避免数值问题

    Args:
        x: 输入张量，范围[0, 1]
        eps: 裁剪边界，防止log(0)或log(负数)

    Returns:
        逆sigmoid输出，范围(-∞, +∞)
    """
    x = x.clip(min=0., max=1.)
    return torch.log(x.clip(min=eps) / (1 - x).clip(min=eps))


def deformable_attention_core_func(value, value_spatial_shapes, sampling_locations, attention_weights):
    """
    可变形注意力的核心计算函数

    实现多尺度可变形注意力的核心逻辑：
    1. 将value按空间形状分割为多个尺度
    2. 在每个尺度上使用采样网格进行双线性插值
    3. 加权求和各尺度的采样值

    数学原理：
        对于标准注意力：output = Σ_i softmax(attention(Q, K_i)) * V_i
        对于可变形注意力：output = Σ_l Σ_k A_lk * bilinear(V_l, p_lk)

    其中：
        - l是特征层级索引
        - k是采样点索引
        - p_lk是采样位置
        - A_lk是注意力权重
        - bilinear是双线性插值

    Args:
        value: 值张量 [bs, value_length, n_head, c]
            - bs: batch大小
            - value_length: 值序列长度（H*W总和）
            - n_head: 注意力头数
            - c: 每头通道数
        value_spatial_shapes: 各特征层的空间形状列表 [[h0, w0], [h1, w1], ...]
        sampling_locations: 采样位置 [bs, query_length, n_head, n_levels, n_points, 2]
            - 范围[0, 1]，表示归一化坐标
            - 最后一维2表示(x, y)
        attention_weights: 注意力权重 [bs, query_length, n_head, n_levels, n_points]

    Returns:
        output: 注意力输出 [bs, query_length, C]
    """
    bs, _, n_head, c = value.shape
    _, Len_q, _, n_levels, n_points, _ = sampling_locations.shape

    # ============ 1. 按空间形状分割value ============
    split_shape = [h * w for h, w in value_spatial_shapes]
    value_list = value.split(split_shape, dim=1)

    # ============ 2. 转换采样位置到网格格式 ============
    # 将[0, 1]映射到[-1, 1]（grid_sample要求的格式）
    sampling_grids = 2 * sampling_locations - 1

    sampling_value_list = []

    # ============ 3. 对每个尺度进行采样 ============
    for level, (h, w) in enumerate(value_spatial_shapes):
        # value_l_: 该层级的值特征
        # 变换形状：[bs, H*W, n_head, c] -> [bs*n_head, c, h, w]
        value_l_ = value_list[level].flatten(2).permute(
            0, 2, 1).reshape(bs * n_head, c, h, w)

        # sampling_grid_l_: 该层级的采样网格
        # 变换形状：[bs, Len_q, n_head, n_points, 2] -> [bs*n_head, Len_q, n_points, 2]
        sampling_grid_l_ = sampling_grids[:, :, :, level].permute(
            0, 2, 1, 3, 4).flatten(0, 1)

        # 使用双线性插值采样值
        # grid_sample自动处理边界情况
        sampling_value_l_ = F.grid_sample(
            value_l_,
            sampling_grid_l_,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=False)
        sampling_value_list.append(sampling_value_l_)

    # ============ 4. 加权求和 ============
    # 调整注意力权重形状：[bs, Len_q, n_head, n_levels, n_points] -> [bs*n_head, 1, Len_q, n_levels*n_points]
    attention_weights = attention_weights.permute(0, 2, 1, 3, 4).reshape(
        bs * n_head, 1, Len_q, n_levels * n_points)

    # 堆叠各层采样值并加权求和
    output = (torch.stack(
        sampling_value_list, dim=-2).flatten(-2) *
              attention_weights).sum(-1).reshape(bs, n_head * c, Len_q)

    # 调整输出维度顺序：[bs, n_head*c, Len_q] -> [bs, Len_q, n_head*c]
    return output.permute(0, 2, 1)


def bias_init_with_prob(prior_prob=0.01):
    """
    根据给定的先验概率初始化偏置

    用于分类头的偏置初始化，使模型开始时倾向于预测少数类。

    数学公式：
        对于sigmoid函数：p = 1 / (1 + exp(-b))
        因此：b = log(p / (1 - p))

    这是sigmoid的逆函数（logit函数）

    Args:
        prior_prob: 期望的先验概率（正样本概率）

    Returns:
        初始偏置值

    示例：
        prior_prob=0.01 -> bias = -4.6（倾向预测负样本）
        prior_prob=0.5  -> bias = 0（无偏）
    """
    bias_init = float(-math.log((1 - prior_prob) / prior_prob))
    return bias_init



def get_activation(act: str, inplace: bool=True):
    """
    根据名称获取激活函数

    Args:
        act: 激活函数名称，支持：
            - 'silu': SiLU/Swish激活函数
            - 'relu': ReLU激活函数
            - 'leaky_relu': LeakyReLU激活函数
            - 'gelu': Gaussian Error Linear Unit
            - None: 恒等映射
        inplace: 是否使用inplace操作（节省内存）

    Returns:
        激活函数模块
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

    if hasattr(m, 'inplace'):
        m.inplace = inplace

    return m
