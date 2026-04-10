"""
骨干网络工具模块

提供从模型中提取中间层输出的工具类。

参考: torchvision.models._utils

作者: lyuwenyu
"""

from collections import OrderedDict
from typing import Dict, List


import torch.nn as nn


class IntermediateLayerGetter(nn.ModuleDict):
    """
    中间层获取器

    一个模型封装器，用于从模型中获取指定中间层的输出。
    常用于需要多尺度特征图的目标检测任务。

    使用前提：
        1. 模块必须按照使用顺序注册到模型中
        2. 不能重复使用同一个模块两次（如果想要正确获取）
        3. 只能获取直接分配给模型的子模块

    示例：
        model = nn.Sequential(OrderedDict([
            ('conv1', nn.Conv2d(3, 64, 3)),
            ('relu1', nn.ReLU()),
            ('layer1', ResNetLayer1()),
            ('layer2', ResNetLayer2()),
            ('layer3', ResNetLayer3()),
        ]))
        # 获取layer1和layer2的输出
        getter = IntermediateLayerGetter(model, ['layer1', 'layer2'])
        outputs = getter(x)  # 返回layer1和layer2的输出列表
    """

    _version = 3

    def __init__(self, model: nn.Module, return_layers: List[str]) -> None:
        """
        初始化中间层获取器

        Args:
            model: 要封装的模型
            return_layers: 要返回的层名称列表

        Raises:
            ValueError: 如果指定的层名称不存在于模型中
        """
        # 检查指定的层是否都存在于模型中
        if not set(return_layers).issubset([name for name, _ in model.named_children()]):
            raise ValueError("return_layers are not present in model. {}"\
                .format([name for name, _ in model.named_children()]))

        orig_return_layers = return_layers
        # 将层名称转换为字符串
        return_layers = {str(k): str(k) for k in return_layers}

        # 构建新的有序字典，只包含到指定层为止的所有模块
        layers = OrderedDict()
        for name, module in model.named_children():
            layers[name] = module
            if name in return_layers:
                del return_layers[name]  # 移除已匹配的层
            if not return_layers:  # 所有目标层都已匹配
                break

        # 调用父类构造函数
        super().__init__(layers)
        self.return_layers = orig_return_layers


    def forward(self, x):
        """
        前向传播，返回指定层的输出

        Args:
            x: 输入张量

        Returns:
            outputs: 指定层的输出列表，按return_layers中的顺序排列
        """
        outputs = []
        for name, module in self.items():
            x = module(x)
            if name in self.return_layers:
                outputs.append(x)

        return outputs
