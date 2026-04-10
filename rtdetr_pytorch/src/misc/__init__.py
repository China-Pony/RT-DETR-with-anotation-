"""
Misc模块初始化文件

Misc模块提供各种辅助工具，包括：

    - 日志记录：MetricLogger, SmoothedValue
    - 可视化：show_sample
    - 分布式训练：dist模块（通过misc.dist访问）

使用示例：
    from src.misc import MetricLogger, SmoothedValue, show_sample

    # 日志记录
    logger = MetricLogger(delimiter="\t")
    logger.add_meter('loss', SmoothedValue())

    # 可视化
    sample = next(iter(dataloader))
    show_sample(sample)

    # 分布式训练工具
    from src.misc.dist import init_distributed, set_seed

作者: lyuwenyu
"""

from .logger import *
from .visualizer import *
