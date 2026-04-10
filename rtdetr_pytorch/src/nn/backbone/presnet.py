"""
ResNet骨干网络模块

提供PaddlePaddle预训练风格的ResNet实现，支持多尺度特征输出。

主要特性：
    1. 支持多种深度：ResNet18/34/50/101
    2. 支持多种变体：a/b/c/d
    3. 多尺度特征输出：返回指定层级的特征
    4. 预训练权重加载
    5. 冻结参数支持

网络架构：
    输入 -> Conv1 -> ResStage2 -> ResStage3 -> ResStage4 -> ResStage5 -> 输出
                    ↓           ↓           ↓           ↓
                   C3         C4          C5          C6(如返回)

返回特征：
    - return_idx=[0,1,2,3]: 返回C3/C4/C5/C6特征，stride=[8, 16, 32, 32]

作者: lyuwenyu
参考: PaddlePaddle, torchvision, DETR
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from collections import OrderedDict

from .common import get_activation, ConvNormLayer, FrozenBatchNorm2d

from src.core import register


__all__ = ['PResNet']


# ResNet不同深度的残差块数量配置
# [stage2_blocks, stage3_blocks, stage4_blocks, stage5_blocks]
ResNet_cfg = {
    18: [2, 2, 2, 2],      # BasicBlock, expansion=1
    34: [3, 4, 6, 3],      # BasicBlock, expansion=1
    50: [3, 4, 6, 3],      # BottleNeck, expansion=4
    101: [3, 4, 23, 3],    # BottleNeck, expansion=4
}


# 预训练权重下载链接（来自PaddlePaddle）
donwload_url = {
    18: 'https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet18_vd_pretrained_from_paddle.pth',
    34: 'https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet34_vd_pretrained_from_paddle.pth',
    50: 'https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet50_vd_ssld_v2_pretrained_from_paddle.pth',
    101: 'https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet101_vd_ssld_pretrained_from_paddle.pth',
}


class BasicBlock(nn.Module):
    """
    ResNet基础残差块

    用于ResNet18/34，由两个3x3卷积组成。
    特点：expansion=1，输出通道数等于残差路径通道数

    架构：
        x -> Conv3x3 -> BN -> ReLU -> Conv3x3 -> BN -> + -> ReLU -> out
          |_______________________________________________|
                                                          (shortcut)
    """

    expansion = 1  # 通道扩展倍数

    def __init__(self, ch_in, ch_out, stride, shortcut, act='relu', variant='b'):
        """
        Args:
            ch_in: 输入通道数
            ch_out: 输出通道数（不含expansion）
            stride: 主路径第一个卷积的步长
            shortcut: 是否使用shortcut连接
            act: 激活函数类型
            variant: 残差块变体，'d'表示下采样变体
        """
        super().__init__()
        self.shortcut = shortcut

        # ============ Shortcut路径 ============
        if not shortcut:
            if variant == 'd' and stride == 2:
                # variant='d'下采样变体：使用AvgPool下采样
                self.short = nn.Sequential(OrderedDict([
                    ('pool', nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                    ('conv', ConvNormLayer(ch_in, ch_out, 1, 1))
                ]))
            else:
                # 标准shortcut：1x1卷积调整通道和步长
                self.short = ConvNormLayer(ch_in, ch_out, 1, stride)

        # ============ 主残差路径 ============
        # 分支2a
        self.branch2a = ConvNormLayer(ch_in, ch_out, 3, stride, act=act)
        # 分支2b
        self.branch2b = ConvNormLayer(ch_out, ch_out, 3, 1, act=None)
        # 最终激活
        self.act = nn.Identity() if act is None else get_activation(act)


    def forward(self, x):
        """
        前向传播：主路径 + Shortcut残差连接
        """
        out = self.branch2a(x)
        out = self.branch2b(out)

        # 残差连接
        if self.shortcut:
            short = x
        else:
            short = self.short(x)

        out = out + short
        out = self.act(out)
        return out


class BottleNeck(nn.Module):
    """
    ResNet瓶颈残差块

    用于ResNet50/101，由1x1、3x3、1x1三个卷积组成。
    特点：expansion=4，输出通道数是残差路径的4倍

    架构：
        x -> Conv1x1 -> BN -> ReLU -> Conv3x3 -> BN -> ReLU -> Conv1x1 -> BN -> + -> ReLU -> out
          |___________________________________________________________________________|
                                                                              (shortcut)
    """

    expansion = 4  # 瓶颈结构：输出通道数是中间的4倍

    def __init__(self, ch_in, ch_out, stride, shortcut, act='relu', variant='b'):
        """
        Args:
            ch_in: 输入通道数
            ch_out: 中间层通道数（实际输出为ch_out * expansion）
            stride: 主路径的步长配置
            shortcut: 是否使用shortcut
            act: 激活函数
            variant: 变体类型
        """
        super().__init__()

        # variant='a': stride1=1, stride2=stride
        # variant='b'/'d': stride1=stride, stride2=1
        if variant == 'a':
            stride1, stride2 = stride, 1
        else:
            stride1, stride2 = 1, stride

        width = ch_out  # 中间层宽度

        # ============ 主残差路径 ============
        # 1x1降维
        self.branch2a = ConvNormLayer(ch_in, width, 1, stride1, act=act)
        # 3x3卷积（核心计算层）
        self.branch2b = ConvNormLayer(width, width, 3, stride2, act=act)
        # 1x1升维
        self.branch2c = ConvNormLayer(width, ch_out * self.expansion, 1, 1)

        # ============ Shortcut路径 ============
        self.shortcut = shortcut
        if not shortcut:
            if variant == 'd' and stride == 2:
                self.short = nn.Sequential(OrderedDict([
                    ('pool', nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                    ('conv', ConvNormLayer(ch_in, ch_out * self.expansion, 1, 1))
                ]))
            else:
                self.short = ConvNormLayer(ch_in, ch_out * self.expansion, 1, stride)

        self.act = nn.Identity() if act is None else get_activation(act)


    def forward(self, x):
        """前向传播"""
        out = self.branch2a(x)
        out = self.branch2b(out)
        out = self.branch2c(out)

        # 残差连接
        if self.shortcut:
            short = x
        else:
            short = self.short(x)

        out = out + short
        out = self.act(out)
        return out


class Blocks(nn.Module):
    """
    ResNet阶段模块

    堆叠多个残差块组成一个阶段

    Attributes:
        blocks: 残差块列表
    """

    def __init__(self, block, ch_in, ch_out, count, stage_num, act='relu', variant='b'):
        """
        Args:
            block: BasicBlock或BottleNeck
            ch_in: 输入通道数
            ch_out: 输出通道数（不含expansion）
            count: 残差块数量
            stage_num: 阶段编号（2,3,4,5）
            act: 激活函数
            variant: 变体类型
        """
        super().__init__()

        self.blocks = nn.ModuleList()
        for i in range(count):
            # 第一个块：可能需要下采样（stride=2）
            # 后续块：stride=1，保持尺寸
            self.blocks.append(
                block(
                    ch_in,
                    ch_out,
                    stride=2 if i == 0 and stage_num != 2 else 1,
                    shortcut=False if i == 0 else True,  # 第一个块需要shortcut调整尺寸
                    variant=variant,
                    act=act)
            )

            # 更新输入通道数（第一个块后通道已扩展）
            if i == 0:
                ch_in = ch_out * block.expansion


    def forward(self, x):
        """逐块前向传播"""
        out = x
        for block in self.blocks:
            out = block(out)
        return out


@register
class PResNet(nn.Module):
    """
    PaddlePaddle风格的ResNet骨干网络

    支持多尺度特征输出，可用于目标检测、分割等任务。

    特征输出（假设return_idx=[0,1,2,3]）：
        C3: stride=8,  channels=256/512/2048
        C4: stride=16, channels=512/1024/2048
        C5: stride=32, channels=1024/2048
        C6: stride=32 (可选), channels=2048

    使用示例：
        backbone = PResNet(depth=50, return_idx=[1,2,3])
        feats = backbone(images)  # 返回[C4, C5, C6]特征
    """

    def __init__(
        self,
        depth,                        # ResNet深度：18/34/50/101
        variant='d',                  # 变体类型：a/b/c/d
        num_stages=4,                 # 阶段数量（不含conv1和最后的pool）
        return_idx=[0, 1, 2, 3],     # 返回哪些阶段的特征
        act='relu',                   # 激活函数
        freeze_at=-1,                 # 冻结到哪个阶段（-1表示不冻结）
        freeze_norm=True,             # 是否冻结BatchNorm
        pretrained=False):            # 是否加载预训练权重
        super().__init__()

        # 获取残差块数量配置
        block_nums = ResNet_cfg[depth]
        ch_in = 64

        # ============ Conv1层 ============
        # variant='c'或'd'：更深的conv1（3个卷积）
        # 其他：标准conv1（1个7x7卷积）
        if variant in ['c', 'd']:
            conv_def = [
                [3, ch_in // 2, 3, 2, "conv1_1"],     # 3->32, stride=2
                [ch_in // 2, ch_in // 2, 3, 1, "conv1_2"],  # 32->32, stride=1
                [ch_in // 2, ch_in, 3, 1, "conv1_3"],  # 32->64, stride=1
            ]
        else:
            conv_def = [[3, ch_in, 7, 2, "conv1_1"]]   # 标准7x7卷积

        self.conv1 = nn.Sequential(OrderedDict([
            (_name, ConvNormLayer(c_in, c_out, k, s, act=act)) for c_in, c_out, k, s, _name in conv_def
        ]))

        # ============ ResNet主体 ============
        ch_out_list = [64, 128, 256, 512]  # 各阶段输出通道数
        block = BottleNeck if depth >= 50 else BasicBlock  # 根据深度选择残差块类型

        # 输出通道数和步长
        _out_channels = [block.expansion * v for v in ch_out_list]
        _out_strides = [4, 8, 16, 32]

        # 构建各阶段
        self.res_layers = nn.ModuleList()
        for i in range(num_stages):
            stage_num = i + 2  # stage编号从2开始
            self.res_layers.append(
                Blocks(block, ch_in, ch_out_list[i], block_nums[i], stage_num, act=act, variant=variant)
            )
            ch_in = _out_channels[i]

        # ============ 配置输出 ============
        self.return_idx = return_idx
        self.out_channels = [_out_channels[_i] for _i in return_idx]
        self.out_strides = [_out_strides[_i] for _i in return_idx]

        # ============ 冻结参数 ============
        if freeze_at >= 0:
            self._freeze_parameters(self.conv1)
            for i in range(min(freeze_at, num_stages)):
                self._freeze_parameters(self.res_layers[i])

        # 冻结BatchNorm为FrozenBatchNorm2d
        if freeze_norm:
            self._freeze_norm(self)

        # ============ 加载预训练权重 ============
        if pretrained:
            state = torch.hub.load_state_dict_from_url(donwload_url[depth])
            self.load_state_dict(state)
            print(f'Load PResNet{depth} state_dict')


    def _freeze_parameters(self, m: nn.Module):
        """
        冻结模块参数

        Args:
            m: 要冻结的模块
        """
        for p in m.parameters():
            p.requires_grad = False


    def _freeze_norm(self, m: nn.Module):
        """
        将BatchNorm替换为FrozenBatchNorm2d

        FrozenBatchNorm2d在推理时固定统计量，不更新。

        Args:
            m: 要处理的模块
        """
        if isinstance(m, nn.BatchNorm2d):
            m = FrozenBatchNorm2d(m.num_features)
        else:
            for name, child in m.named_children():
                _child = self._freeze_norm(child)
                if _child is not child:
                    setattr(m, name, _child)
        return m


    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入图像 [B, 3, H, W]

        Returns:
            outs: 特征列表，如[C3, C4, C5, C6]
        """
        # Conv1：7x7卷积 + MaxPool
        conv1 = self.conv1(x)
        x = F.max_pool2d(conv1, kernel_size=3, stride=2, padding=1)

        # 各级ResNet阶段
        outs = []
        for idx, stage in enumerate(self.res_layers):
            x = stage(x)
            if idx in self.return_idx:
                outs.append(x)

        return outs
