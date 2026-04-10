"""
YAML配置文件解析模块

从YAML文件加载配置并构建完整的训练环境。

核心功能：
    1. 加载YAML配置文件
    2. 解析并构建模型、优化器、数据集等组件
    3. 支持配置的继承和合并
    4. 支持参数组配置（为不同层设置不同学习率）

使用流程：
    cfg = YAMLConfig('configs/rtdetr_r50vd.yml')
    model = cfg.model          # 自动构建模型
    optimizer = cfg.optimizer   # 自动构建优化器
    dataloader = cfg.train_dataloader  # 自动构建数据加载器

作者: lyuwenyu
"""

import torch
import torch.nn as nn

import re
import copy

from .config import BaseConfig
from .yaml_utils import load_config, merge_config, create, merge_dict


class YAMLConfig(BaseConfig):
    """
    YAML配置类

    继承自BaseConfig，从YAML文件加载配置并实现组件的延迟构建。
    所有组件（model, optimizer等）都通过属性访问，在首次访问时自动构建。

    配置加载流程：
        1. 加载YAML文件得到配置字典
        2. 合并命令行参数
        3. 访问属性时动态创建组件

    支持的配置项：
        - model: 模型配置
        - postprocessor: 后处理器配置
        - criterion: 损失函数配置
        - optimizer: 优化器配置
        - lr_scheduler: 学习率调度器配置
        - train_dataloader: 训练数据加载器配置
        - val_dataloader: 验证数据加载器配置
        - ema: EMA配置
        - scaler: 混合精度配置
    """

    def __init__(self, cfg_path: str, **kwargs) -> None:
        """
        初始化YAMLConfig

        Args:
            cfg_path: YAML配置文件路径
            **kwargs: 命令行参数，会覆盖YAML中的配置
        """
        super().__init__()

        # ============ 加载YAML配置 ============
        cfg = load_config(cfg_path)

        # ============ 合并命令行参数 ============
        # 命令行参数（如resume, use_amp等）会覆盖YAML文件中的配置
        merge_dict(cfg, kwargs)

        # 保存完整配置字典
        self.yaml_cfg = cfg

        # ============ 加载基础配置项 ============
        # 这些是YAML中可选的基础配置项
        self.log_step = cfg.get('log_step', 100)           # 日志打印频率
        self.checkpoint_step = cfg.get('checkpoint_step', 1)  # checkpoint保存频率
        self.epoches = cfg.get('epoches', -1)             # 训练轮数
        self.resume = cfg.get('resume', '')                # 断点续训路径
        self.tuning = cfg.get('tuning', '')                # 微调路径
        self.sync_bn = cfg.get('sync_bn', False)          # 同步批归一化
        self.output_dir = cfg.get('output_dir', None)      # 输出目录

        self.use_ema = cfg.get('use_ema', False)          # 是否使用EMA
        self.use_amp = cfg.get('use_amp', False)           # 是否使用混合精度
        self.autocast = cfg.get('autocast', dict())       # 自动混合精度配置
        self.find_unused_parameters = cfg.get('find_unused_parameters', None)  # 查找未使用参数
        self.clip_max_norm = cfg.get('clip_max_norm', 0.)  # 梯度裁剪


    # ============ 模型组件属性 ============

    @property
    def model(self) -> torch.nn.Module:
        """
        主模型

        延迟构建：首次访问时根据yaml_cfg['model']配置创建模型
        模型通过注册机制（@register）根据类型名称创建
        """
        if self._model is None and 'model' in self.yaml_cfg:
            merge_config(self.yaml_cfg)  # 合并配置中的引用
            self._model = create(self.yaml_cfg['model'])  # 创建模型实例
        return self._model

    @property
    def postprocessor(self) -> torch.nn.Module:
        """
        后处理器

        用于将模型输出转换为最终检测结果
        """
        if self._postprocessor is None and 'postprocessor' in self.yaml_cfg:
            merge_config(self.yaml_cfg)
            self._postprocessor = create(self.yaml_cfg['postprocessor'])
        return self._postprocessor

    @property
    def criterion(self):
        """
        损失函数

        用于计算模型预测与真实标签之间的损失
        """
        if self._criterion is None and 'criterion' in self.yaml_cfg:
            merge_config(self.yaml_cfg)
            self._criterion = create(self.yaml_cfg['criterion'])
        return self._criterion


    # ============ 优化器组件属性 ============

    @property
    def optimizer(self):
        """
        优化器

        延迟构建：根据配置创建优化器实例
        支持参数组：为不同层设置不同的学习率
        """
        if self._optimizer is None and 'optimizer' in self.yaml_cfg:
            merge_config(self.yaml_cfg)
            # 获取模型参数组配置
            params = self.get_optim_params(self.yaml_cfg['optimizer'], self.model)
            self._optimizer = create('optimizer', params=params)

        return self._optimizer

    @property
    def lr_scheduler(self):
        """
        学习率调度器

        根据优化器创建学习率调度器
        支持多种调度策略：StepLR, CosineAnnealingLR等
        """
        if self._lr_scheduler is None and 'lr_scheduler' in self.yaml_cfg:
            merge_config(self.yaml_cfg)
            self._lr_scheduler = create('lr_scheduler', optimizer=self.optimizer)
            print('Initial lr: ', self._lr_scheduler.get_last_lr())

        return self._lr_scheduler


    # ============ 数据加载器属性 ============

    @property
    def train_dataloader(self):
        """
        训练数据加载器

        延迟构建：根据配置创建DataLoader
        支持自定义collate_fn和shuffle设置
        """
        if self._train_dataloader is None and 'train_dataloader' in self.yaml_cfg:
            merge_config(self.yaml_cfg)
            self._train_dataloader = create('train_dataloader')
            self._train_dataloader.shuffle = self.yaml_cfg['train_dataloader'].get('shuffle', False)

        return self._train_dataloader

    @property
    def val_dataloader(self):
        """
        验证数据加载器

        延迟构建：根据配置创建DataLoader
        """
        if self._val_dataloader is None and 'val_dataloader' in self.yaml_cfg:
            merge_config(self.yaml_cfg)
            self._val_dataloader = create('val_dataloader')
            self._val_dataloader.shuffle = self.yaml_cfg['val_dataloader'].get('shuffle', False)

        return self._val_dataloader


    # ============ EMA和AMP属性 ============

    @property
    def ema(self):
        """
        指数移动平均 (Exponential Moving Average)

        用于稳定训练和提升模型性能
        """
        if self._ema is None and self.yaml_cfg.get('use_ema', False):
            merge_config(self.yaml_cfg)
            self._ema = create('ema', model=self.model)

        return self._ema

    @property
    def scaler(self):
        """
        混合精度训练的梯度缩放器

        用于AMP (Automatic Mixed Precision) 训练
        """
        if self._scaler is None and self.yaml_cfg.get('use_amp', False):
            merge_config(self.yaml_cfg)
            self._scaler = create('scaler')

        return self._scaler


    # ============ 参数组配置方法 ============

    @staticmethod
    def get_optim_params(cfg: dict, model: nn.Module):
        """
        解析优化器参数组配置

        支持灵活的参数分组，可以为不同层设置不同的学习率和其他参数。

        参数匹配模式（正则表达式）：
            ^(?=.*a)(?=.*b).*$         - 同时包含a和b的参数
            ^((?!b.)*a((?!b).)*$       - 包含a但不包含b的参数
            ^((?!b|c).)*a((?!b|c).)*$  - 包含a但不包含b或c的参数

        配置示例：
            optimizer:
                type: AdamW
                lr: 0.0001
                params:
                    - params: '.*backbone.*'
                      lr: 0.00001
                    - params: '.*decoder.*'
                      lr: 0.0001

        Args:
            cfg: 优化器配置字典
            model: 模型实例

        Returns:
            param_groups: PyTorch优化器参数组格式
        """
        assert 'type' in cfg, 'optimizer config must have type field'
        cfg = copy.deepcopy(cfg)

        # 如果没有指定参数组，返回所有可学习参数
        if 'params' not in cfg:
            return model.parameters()

        assert isinstance(cfg['params'], list), 'params must be a list'

        param_groups = []
        visited = []

        # 遍历每个参数组配置
        for pg in cfg['params']:
            pattern = pg['params']  # 正则表达式模式
            # 根据模式筛选参数
            params = {k: v for k, v in model.named_parameters()
                     if v.requires_grad and len(re.findall(pattern, k)) > 0}
            pg['params'] = params.values()
            param_groups.append(pg)
            visited.extend(list(params.keys()))

        # 检查是否有未分配的参数
        names = [k for k, v in model.named_parameters() if v.requires_grad]

        if len(visited) < len(names):
            # 将剩余参数分配到默认组
            unseen = set(names) - set(visited)
            params = {k: v for k, v in model.named_parameters()
                     if v.requires_grad and k in unseen}
            param_groups.append({'params': params.values()})
            visited.extend(list(params.keys()))

        # 确保所有参数都已分配
        assert len(visited) == len(names), f'Not all parameters assigned: {set(names) - set(visited)}'

        return param_groups
