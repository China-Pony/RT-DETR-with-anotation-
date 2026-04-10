"""
COCO数据模块初始化文件

导出COCO数据集相关的类和函数：

    - CocoDetection: COCO检测数据集类
    - mscoco_category2label: COCO类别ID到连续标签的映射
    - mscoco_label2category: 连续标签到COCO类别ID的映射
    - mscoco_category2name: COCO类别ID到类别名称的映射
    - coco_eval: COCO评估工具
    - get_coco_api_from_dataset: 获取COCO API的辅助函数
"""

from .coco_dataset import (
    CocoDetection,
    mscoco_category2label,
    mscoco_label2category,
    mscoco_category2name,
)
from .coco_eval import *

from .coco_utils import get_coco_api_from_dataset
