"""
Mini ResNet模块

一个简化版的ResNet实现，用于快速测试或小型任务。
与标准ResNet的区别：
    1. 第一层使用3x3卷积而非7x7（无MaxPool）
    2. 层数较少（默认2,2,2,2）
    3. 主要用于测试目的

架构：
    输入 -> Conv3x3 -> Layer1 -> Layer2 -> Layer3 -> Layer4 -> AvgPool -> Linear -> 输出

作者: lyuwenyu
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from collections import OrderedDict


from src.core import register


class BasicBlock(nn.Module):
    """
    简化版ResNet基础残差块

    架构：
        x -> Conv3x3+BN -> ReLU -> Conv3x3+BN -> + -> ReLU -> out
          |_____________________________________|
                                                    (shortcut)
    """

    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        """
        Args:
            in_planes: 输入通道数
            planes: 输出通道数（不含expansion）
            stride: 步长
        """
        super(BasicBlock, self).__init__()

        # 第一个3x3卷积
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)

        # 第二个3x3卷积
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        # Shortcut连接
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )


    def forward(self, x):
        """前向传播"""
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out



class _ResNet(nn.Module):
    """
    简化版ResNet基础结构

    与标准ResNet的区别：
        1. conv1使用3x3卷积代替7x7
        2. 没有第一个MaxPool层
        3. 通道数较少
    """

    def __init__(self, block, num_blocks, num_classes=10):
        """
        Args:
            block: BasicBlock或Bottleneck
            num_blocks: 每层的块数量列表，如[2,2,2,2]
            num_classes: 分类类别数
        """
        super().__init__()
        self.in_planes = 64

        # 第一个卷积层（无MaxPool）
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        # 四个残差层
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)

        # 分类头
        self.linear = nn.Linear(512 * block.expansion, num_classes)


    def _make_layer(self, block, planes, num_blocks, stride):
        """
        构建一个残差层

        Args:
            block: 残差块类型
            planes: 输出通道数
            num_blocks: 块数量
            stride: 第一个块的步长

        Returns:
            Sequential模块
        """
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)


    def forward(self, x):
        """前向传播"""
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out


@register
class MResNet(nn.Module):
    """
    Mini ResNet

    简化版ResNet，用于测试或小型任务。
    默认配置：[2,2,2,2]块，与ResNet18/34类似但更简单。
    """

    def __init__(self, num_classes=10, num_blocks=[2, 2, 2, 2]) -> None:
        """
        Args:
            num_classes: 分类类别数，默认10
            num_blocks: 每层残差块数量，默认[2,2,2,2]
        """
        super().__init__()
        self.model = _ResNet(BasicBlock, num_blocks, num_classes)


    def forward(self, x):
        """前向传播"""
        return self.model(x)
