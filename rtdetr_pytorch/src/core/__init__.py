"""
Core模块初始化文件

Core模块是RT-DETR配置系统的核心，提供：
    - YAML配置文件解析
    - 配置注册机制
    - 对象工厂创建

导出内容：
    - GLOBAL_CONFIG: 全局配置注册表
    - register: 类/函数注册装饰器
    - create: 根据配置创建对象实例
    - load_config: 加载YAML配置文件
    - merge_config: 合并配置字典
    - merge_dict: 递归合并字典
    - BaseConfig: 配置基类
    - YAMLConfig: YAML配置解析类

使用示例：
    from src.core import YAMLConfig

    # 加载配置
    cfg = YAMLConfig('configs/rtdetr_r50vd.yml')

    # 获取模型（自动构建）
    model = cfg.model

    # 获取优化器（自动构建）
    optimizer = cfg.optimizer

作者: lyuwenyu
"""

# 从yaml_utils导入所有公开API
from .yaml_utils import *

# 导入配置基类
from .config import BaseConfig

# 导入YAML配置解析类
from .yaml_config import YAMLConfig
