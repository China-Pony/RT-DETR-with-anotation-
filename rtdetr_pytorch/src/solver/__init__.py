"""
Solver模块初始化文件

Solver模块提供训练器和训练引擎：

    - BaseSolver: 训练器基类，提供通用训练功能
    - DetSolver: 目标检测训练器实现
    - train_one_epoch: 单epoch训练函数
    - evaluate: 模型评估函数

使用示例：
    from src.solver import TASKS, DetSolver

    # 通过任务名称获取训练器
    solver = TASKS['detection'](config)
    solver.fit()  # 开始训练

作者: lyuwenyu
"""

from .solver import BaseSolver
from .det_solver import DetSolver


from typing import Dict

# 任务注册表：根据任务类型映射到对应的训练器
# 扩展方式：添加新的任务类型和对应的Solver
TASKS :Dict[str, BaseSolver] = {
    'detection': DetSolver,  # 目标检测任务
}
