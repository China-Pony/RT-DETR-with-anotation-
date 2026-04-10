"""
PyTorch Hub模型加载接口

本模块提供了RT-DETR系列模型的PyTorch Hub加载接口，
允许用户通过torch.hub.load()轻松加载预训练模型。

PyTorch Hub是PyTorch官方提供的模型共享协议，
类似于TensorFlow Hub，支持：
    - 统一的模型加载接口
    - 预训练权重自动下载
    - 简单易用的推理API

支持的模型：
    RT-DETR系列：
        - rtdetr_r18vd: ResNet18VD骨干 + RT-DETR
        - rtdetr_r34vd: ResNet34VD骨干 + RT-DETR
        - rtdetr_r50vd: ResNet50VD骨干 + RT-DETR
        - rtdetr_r101vd: ResNet101VD骨干 + RT-DETR
        - rtdetr_r50vd_m: ResNet50VD骨干 + RT-DETR (中规模)

    RT-DETRv2系列（升级版）：
        - rtdetrv2_r18vd ~ rtdetrv2_r101vd
        - 包含更多训练技巧和优化

使用示例：
    import torch

    # 方式1: torch.hub.load
    model = torch.hub.load('lyuwenyu/rt-detr', 'rtdetr_r50vd')
    model.eval()

    # 方式2: 直接导入
    from hubconf import rtdetr_r50vd
    model = rtdetr_r50vd(pretrained=True)

    # 推理
    with torch.no_grad():
        outputs = model(images, torch.tensor([[640, 640]]))

作者: lyuwenyu
版权: Copyright(c) 2024 lyuwenyu. All Rights Reserved.
"""

import os
import sys
from pathlib import Path
from urllib.parse import urlparse

# 设置项目根目录
ROOT = Path(__file__).absolute().parent / 'rtdetrv2_pytorch'
sys.path.append(str(ROOT))

from src.core import YAMLConfig

import torch
import torch.nn as nn

# 依赖库声明：PyTorch Hub会检查这些依赖
dependencies = ['torch', 'torchvision',]


def _load_checkpoint(path: str, map_location='cpu'):
    """
    加载模型checkpoint

    支持两种加载方式：
    1. 本地文件：直接使用torch.load
    2. URL远程：使用torch.hub.load_state_dict_from_url

    Args:
        path: checkpoint路径或URL
        map_location: 设备映射，默认加载到CPU

    Returns:
        state: checkpoint状态字典
    """
    # 解析路径，判断是本地文件还是URL
    scheme = urlparse(str(path)).scheme
    if not scheme:
        # 本地文件：直接加载
        state = torch.load(path, map_location=map_location)
    else:
        # URL：从网络下载并加载
        state = torch.hub.load_state_dict_from_url(path, map_location=map_location)
    return state


def _build_model(args):
    """
    构建模型

    根据配置构建RT-DETR模型并加载预训练权重。

    Args:
        args: 配置对象，包含：
            - config: 配置文件路径
            - resume: checkpoint路径或URL

    Returns:
        Model: 封装后的推理模型
    """
    # 加载YAML配置
    cfg = YAMLConfig(args.config)

    # 加载预训练权重
    if args.resume:
        checkpoint = _load_checkpoint(args.resume, map_location='cpu')

        # 优先使用EMA权重（EMA通常有更好的性能）
        if 'ema' in checkpoint:
            state = checkpoint['ema']['module']
        else:
            state = checkpoint['model']

        # 加载到模型（跳过不匹配的层）
        cfg.model.load_state_dict(state)


    class Model(nn.Module):
        """
        推理模型封装

        将主模型和后处理器封装在一起，
        提供简洁的推理接口。
        """

        def __init__(self):
            super().__init__()
            # 转换为部署模式（融合算子等优化）
            self.model = cfg.model.deploy()
            self.postprocessor = cfg.postprocessor.deploy()

        def forward(self, images, orig_target_sizes):
            """
            前向传播

            Args:
                images: 输入图像张量 [N, 3, H, W]
                orig_target_sizes: 原始图像尺寸 [N, 2]，每行为[height, width]

            Returns:
                检测结果列表，每个元素对应一张图像
            """
            outputs = self.model(images)
            outputs = self.postprocessor(outputs, orig_target_sizes)
            return outputs

    return Model()


# ============ 模型配置表 ============
# 定义所有可用模型的配置（配置文件路径 + 预训练权重URL）

CONFIG = {
    # ==================== RT-DETR 系列 ====================
    # RT-DETR: 结合YOLO实时性和DETR端到端检测能力的模型
    # vd后缀表示使用改良的ResNet骨干（PaddlePaddle训练）

    'rtdetr_r18vd': {
        'config': ROOT / 'configs/rtdetr/rtdetr_r18vd_6x_coco.yml',
        'resume': 'https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth',
    },
    'rtdetr_r34vd': {
        'config': ROOT / 'configs/rtdetr/rtdetr_r34vd_6x_coco.yml',
        'resume': 'https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r34vd_dec4_6x_coco_from_paddle.pth',
    },
    'rtdetr_r50vd_m': {
        'config': ROOT / 'configs/rtdetr/rtdetr_r50vd_m_6x_coco.yml',
        'resume': 'https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r50vd_m_6x_coco_from_paddle.pth',
    },
    'rtdetr_r50vd': {
        'config': ROOT / 'configs/rtdetr/rtdetr_r50vd_6x_coco.yml',
        'resume': 'https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r50vd_6x_coco_from_paddle.pth',
    },
    'rtdetr_r101vd': {
        'config': ROOT / 'configs/rtdetr/rtdetr_r101vd_6x_coco.yml',
        'resume': 'https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r101vd_6x_coco_from_paddle.pth',
    },

    # ==================== RT-DETRv2 系列 ====================
    # RT-DETRv2: 升级版RT-DETR，包含更多训练技巧
    # 训练epoch更多（120e vs 6e），性能更好

    'rtdetrv2_r18vd': {
        'config': ROOT / 'configs/rtdetrv2/rtdetrv2_r18vd_120e_coco.yml',
        'resume': 'https://github.com/lyuwenyu/storage/releases/download/v0.2/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth',
    },
    'rtdetrv2_r34vd': {
        'config': ROOT / 'configs/rtdetrv2/rtdetrv2_r34vd_120e_coco.yml',
        'resume': 'https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetrv2_r34vd_120e_coco_ema.pth',
    },
    'rtdetrv2_r50vd_m': {
        'config': ROOT / 'configs/rtdetrv2/rtdetrv2_r50vd_m_7x_coco.yml',
        'resume': 'https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetrv2_r50vd_m_7x_coco_ema.pth',
    },
    'rtdetrv2_r50vd': {
        'config': ROOT / 'configs/rtdetrv2/rtdetrv2_r50vd_6x_coco.yml',
        'resume': 'https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetrv2_r50vd_6x_coco_ema.pth',
    },
    'rtdetrv2_r101vd': {
        'config': ROOT / 'configs/rtdetrv2/rtdetrv2_r101vd_6x_coco.yml',
        'resume': 'https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetrv2_r101vd_6x_coco_from_paddle.pth',
    },
}


# ==================== RT-DETR 系列接口 ====================

def rtdetr_r18vd(pretrained=True):
    """
    RT-DETR with ResNet18VD骨干

    轻量级模型，适合资源受限场景

    Args:
        pretrained: 是否加载预训练权重，默认True

    Returns:
        Model: 推理模型
    """
    args = type('Args', (), CONFIG['rtdetr_r18vd'])()
    args.resume = args.resume if pretrained else ''
    return _build_model(args)


def rtdetr_r34vd(pretrained=True):
    """
    RT-DETR with ResNet34VD骨干

    Args:
        pretrained: 是否加载预训练权重，默认True

    Returns:
        Model: 推理模型
    """
    args = type('Args', (), CONFIG['rtdetr_r34vd'])()
    args.resume = args.resume if pretrained else ''
    return _build_model(args)


def rtdetr_r50vd_m(pretrained=True):
    """
    RT-DETR with ResNet50VD骨干 (Medium)

    Args:
        pretrained: 是否加载预训练权重，默认True

    Returns:
        Model: 推理模型
    """
    args = type('Args', (), CONFIG['rtdetr_r50vd_m'])()
    args.resume = args.resume if pretrained else ''
    return _build_model(args)


def rtdetr_r50vd(pretrained=True):
    """
    RT-DETR with ResNet50VD骨干

    平衡性能和速度的版本

    Args:
        pretrained: 是否加载预训练权重，默认True

    Returns:
        Model: 推理模型
    """
    args = type('Args', (), CONFIG['rtdetr_r50vd'])()
    args.resume = args.resume if pretrained else ''
    return _build_model(args)


def rtdetr_r101vd(pretrained=True):
    """
    RT-DETR with ResNet101VD骨干

    更高精度，适合对精度要求高的场景

    Args:
        pretrained: 是否加载预训练权重，默认True

    Returns:
        Model: 推理模型
    """
    args = type('Args', (), CONFIG['rtdetr_r101vd'])()
    args.resume = args.resume if pretrained else ''
    return _build_model(args)


# ==================== RT-DETRv2 系列接口 ====================

def rtdetrv2_r18vd(pretrained=True):
    """
    RT-DETRv2 with ResNet18VD骨干

    Args:
        pretrained: 是否加载预训练权重，默认True

    Returns:
        Model: 推理模型
    """
    args = type('Args', (), CONFIG['rtdetrv2_r18vd'])()
    args.resume = args.resume if pretrained else ''
    return _build_model(args)


def rtdetrv2_r34vd(pretrained=True):
    """
    RT-DETRv2 with ResNet34VD骨干

    Args:
        pretrained: 是否加载预训练权重，默认True

    Returns:
        Model: 推理模型
    """
    args = type('Args', (), CONFIG['rtdetrv2_r34vd'])()
    args.resume = args.resume if pretrained else ''
    return _build_model(args)


def rtdetrv2_r50vd_m(pretrained=True):
    """
    RT-DETRv2 with ResNet50VD骨干 (Medium)

    Args:
        pretrained: 是否加载预训练权重，默认True

    Returns:
        Model: 推理模型
    """
    args = type('Args', (), CONFIG['rtdetrv2_r50vd_m'])()
    args.resume = args.resume if pretrained else ''
    return _build_model(args)


def rtdetrv2_r50vd(pretrained=True):
    """
    RT-DETRv2 with ResNet50VD骨干

    Args:
        pretrained: 是否加载预训练权重，默认True

    Returns:
        Model: 推理模型
    """
    args = type('Args', (), CONFIG['rtdetrv2_r50vd'])()
    args.resume = args.resume if pretrained else ''
    return _build_model(args)


def rtdetrv2_r101vd(pretrained=True):
    """
    RT-DETRv2 with ResNet101VD骨干

    Args:
        pretrained: 是否加载预训练权重，默认True

    Returns:
        Model: 推理模型
    """
    args = type('Args', (), CONFIG['rtdetrv2_r101vd'])()
    args.resume = args.resume if pretrained else ''
    return _build_model(args)


# ==================== 别名接口 ====================
# 提供更友好的模型大小名称

rtdetrv2_s = rtdetrv2_r18vd              # Small
rtdetrv2_m_r34 = rtdetrv2_r34vd           # Medium (ResNet34)
rtdetrv2_m_r50 = rtdetrv2_r50vd_m        # Medium (ResNet50)
rtdetrv2_l = rtdetrv2_r50vd              # Large
rtdetrv2_x = rtdetrv2_r101vd             # Extra Large
