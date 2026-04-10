"""
可视化工具模块

提供目标检测结果的可视化功能。

主要功能：
    1. 显示样本：显示图像和边界框标注
    2. 支持COCO数据集格式

使用示例：
    from src.misc import show_sample

    # 从dataloader获取样本
    sample = next(iter(dataloader))
    show_sample(sample)

作者: lyuwenyu
"""

import torch
import torch.utils.data

import torchvision
torchvision.disable_beta_transforms_warning()

import PIL

__all__ = ['show_sample']


def show_sample(sample):
    """
    显示样本：图像和边界框标注

    用于调试和可视化数据集中的标注。

    Args:
        sample: 样本元组 (image, target)
            - image: PIL图像或张量
            - target: 目标字典，包含:
                - boxes: 边界框 [N, 4]，XYXY格式
                - labels: 类别标签 [N]

    示例输出：
        显示图像，边界框用黄色绘制
    """
    import matplotlib.pyplot as plt
    from torchvision.transforms.v2 import functional as F
    from torchvision.utils import draw_bounding_boxes

    image, target = sample

    # 如果是PIL图像，转换为张量
    if isinstance(image, PIL.Image.Image):
        image = F.to_image_tensor(image)

    # 转换为uint8格式（draw_bounding_boxes需要）
    image = F.convert_dtype(image, torch.uint8)

    # 在图像上绘制边界框
    annotated_image = draw_bounding_boxes(
        image,
        target["boxes"],
        colors="yellow",  # 黄色边框
        width=3          # 边框宽度
    )

    # 使用matplotlib显示
    fig, ax = plt.subplots()
    ax.imshow(annotated_image.permute(1, 2, 0).numpy())
    ax.set(xticklabels=[], yticklabels=[], xticks=[], yticks=[])
    fig.tight_layout()
    fig.show()
    plt.show()
