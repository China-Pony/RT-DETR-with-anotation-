"""
RT-DETR模块初始化文件

本模块是RT-DETR目标检测模型的完整实现，包含：
    - 主模型定义 (RTDETR)
    - 混合编码器 (HybridEncoder)
    - Transformer解码器 (RTDETRTransformer)
    - 损失函数 (SetCriterion)
    - 匈牙利匹配器 (HungarianMatcher)
    - 后处理器 (RTDETRPostProcessor)

模块注册机制：
    使用@register装饰器将各个组件注册到全局注册表中，
    可以通过字符串名称在配置文件中引用，方便模型构建和替换。

导出内容：
    - RTDETR: 主模型类
    - HybridEncoder: 混合编码器
    - RTDETRTransformer: Transformer解码器
    - RTDETRPostProcessor: 后处理器
    - SetCriterion: 损失函数
    - HungarianMatcher: 匈牙利匹配器

作者: lyuwenyu
"""


from .rtdetr import *

from .hybrid_encoder import *
from .rtdetr_decoder import *
from .rtdetr_postprocessor import *
from .rtdetr_criterion import *

from .matcher import *
