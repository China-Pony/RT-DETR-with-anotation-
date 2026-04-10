"""
Data模块初始化文件

数据模块负责数据加载、增强和管理。

导出内容：
    - COCO数据集：CocoDetection, coco_eval等
    - 数据加载器：DataLoader, default_collate_fn
    - 数据变换：Compose, Resize, RandomHorizontalFlip等
    - CIFAR10数据集（备用）

使用示例：
    from src.data import CocoDetection, DataLoader, Compose, Resize

    dataset = CocoDetection(
        img_folder='train2017',
        ann_file='annotations/instances_train2017.json',
        transforms=Compose([
            Resize(size=[640, 640]),
            RandomHorizontalFlip(p=0.5),
        ])
    )

    dataloader = DataLoader(dataset, batch_size=8, num_workers=4)
"""

from .coco import *
from .cifar10 import CIFAR10

from .dataloader import *
from .transforms import *
