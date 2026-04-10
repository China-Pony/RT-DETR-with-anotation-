"""
配置基类模块

提供RT-DETR训练所需的所有配置管理功能。

BaseConfig是整个训练流程的配置中心，管理：
    - 模型配置
    - 优化器配置
    - 数据集配置
    - 训练超参数
    - 运行时配置

使用属性装饰器实现延迟初始化和类型检查。

作者: lyuwenyu
"""

from pprint import pprint
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.cuda.amp.grad_scaler import GradScaler

from typing import Callable, List, Dict


__all__ = ['BaseConfig', ]


class BaseConfig(object):
    """
    训练配置基类

    使用Python属性(property)实现配置的延迟初始化和类型检查。
    所有配置项都通过getter/setter接口访问，确保类型安全。

    配置分类：
        1. 模型组件：model, postprocessor, criterion
        2. 优化器组件：optimizer, lr_scheduler, scaler
        3. 数据集组件：train_dataset, val_dataset, dataloader
        4. 训练超参数：batch_size, epoches, learning_rate等
        5. EMA配置：ema相关
        6. 运行时配置：device, resume, tuning等

    设计特点：
        - 延迟初始化：只有在访问时才创建对象
        - 类型检查：setter中检查类型是否正确
        - 默认值：为常用配置提供合理的默认值
    """

    def __init__(self) -> None:
        super().__init__()

        # ============ 任务类型 ============
        self.task: str = None  # 任务类型，如'detection'

        # ============ 模型组件 ============
        self._model: nn.Module = None           # 主模型
        self._postprocessor: nn.Module = None   # 后处理器
        self._criterion: nn.Module = None       # 损失函数

        # ============ 优化器组件 ============
        self._optimizer: Optimizer = None        # 优化器
        self._lr_scheduler: LRScheduler = None # 学习率调度器
        self._scaler: GradScaler = None        # 混合精度训练的梯度缩放器

        # ============ EMA组件 ============
        self._ema: nn.Module = None            # 指数移动平均模型

        # ============ 数据集组件 ============
        self.train_dataset: Dataset = None      # 训练数据集
        self.val_dataset: Dataset = None        # 验证数据集
        self.num_workers: int = 0               # DataLoader的工作进程数
        self.collate_fn: Callable = None       # 自定义批处理函数

        # ============ Batch Size配置 ============
        self.batch_size: int = None             # 全局batch size
        self._train_batch_size: int = None     # 训练batch size
        self._val_batch_size: int = None       # 验证batch size
        self._train_shuffle: bool = None       # 训练数据是否shuffle
        self._val_shuffle: bool = None         # 验证数据是否shuffle

        # ============ 评估器 ============
        self.evaluator: Callable[[nn.Module, DataLoader, str],] = None

        # ============ 运行时配置 ============
        self.resume: str = None    # 断点续训路径
        self.tuning: str = None    # 微调路径

        # ============ 训练参数 ============
        self.epoches: int = None          # 总训练轮数
        self.last_epoch: int = -1          # 上次结束的epoch，用于断点续训
        self.end_epoch: int = None         # 结束epoch

        # ============ 训练选项 ============
        self.use_amp: bool = False         # 是否使用混合精度训练 (AMP)
        self.use_ema: bool = False         # 是否使用指数移动平均 (EMA)
        self.sync_bn: bool = False         # 是否使用同步批归一化
        self.clip_max_norm: float = None   # 梯度裁剪的最大范数
        self.find_unused_parameters: bool = None  # 是否查找未使用的参数

        # ============ 日志配置 ============
        self.log_dir: str = './logs/'      # 日志目录
        self.log_step: int = 10            # 日志打印频率
        self._output_dir: str = None       # 输出目录
        self._print_freq: int = None       # 打印频率
        self.checkpoint_step: int = 1      # checkpoint保存频率（每N个epoch保存一次）

        # ============ 设备配置 ============
        # 自动检测CUDA可用性，选择GPU或CPU
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)


    # ============ 模型组件属性 ============

    @property
    def model(self) -> nn.Module:
        """主模型"""
        return self._model

    @model.setter
    def model(self, m):
        """设置主模型，带类型检查"""
        assert isinstance(m, nn.Module), f'{type(m)} != nn.Module, please check your model class'
        self._model = m

    @property
    def postprocessor(self) -> nn.Module:
        """后处理器"""
        return self._postprocessor

    @postprocessor.setter
    def postprocessor(self, m):
        """设置后处理器，带类型检查"""
        assert isinstance(m, nn.Module), f'{type(m)} != nn.Module, please check your model class'
        self._postprocessor = m

    @property
    def criterion(self) -> nn.Module:
        """损失函数"""
        return self._criterion

    @criterion.setter
    def criterion(self, m):
        """设置损失函数，带类型检查"""
        assert isinstance(m, nn.Module), f'{type(m)} != nn.Module, please check your model class'
        self._criterion = m


    # ============ 优化器组件属性 ============

    @property
    def optimizer(self) -> Optimizer:
        """优化器"""
        return self._optimizer

    @optimizer.setter
    def optimizer(self, m):
        """设置优化器，带类型检查"""
        assert isinstance(m, Optimizer), f'{type(m)} != optim.Optimizer, please check your model class'
        self._optimizer = m

    @property
    def lr_scheduler(self) -> LRScheduler:
        """学习率调度器"""
        return self._lr_scheduler

    @lr_scheduler.setter
    def lr_scheduler(self, m):
        """设置学习率调度器，带类型检查"""
        assert isinstance(m, LRScheduler), f'{type(m)} != LRScheduler, please check your model class'
        self._lr_scheduler = m


    # ============ 数据加载器属性 ============

    @property
    def train_dataloader(self):
        """
        训练数据加载器

        延迟初始化：如果尚未创建，则根据train_dataset创建DataLoader
        """
        if self._train_dataloader is None and self.train_dataset is not None:
            loader = DataLoader(self.train_dataset,
                                batch_size=self.train_batch_size,
                                num_workers=self.num_workers,
                                collate_fn=self.collate_fn,
                                shuffle=self.train_shuffle, )
            loader.shuffle = self.train_shuffle
            self._train_dataloader = loader

        return self._train_dataloader

    @train_dataloader.setter
    def train_dataloader(self, loader):
        """设置训练数据加载器"""
        self._train_dataloader = loader

    @property
    def val_dataloader(self):
        """
        验证数据加载器

        延迟初始化：如果尚未创建，则根据val_dataset创建DataLoader
        """
        if self._val_dataloader is None and self.val_dataset is not None:
            loader = DataLoader(self.val_dataset,
                                batch_size=self.val_batch_size,
                                num_workers=self.num_workers,
                                drop_last=False,
                                collate_fn=self.collate_fn,
                                shuffle=self.val_shuffle)
            loader.shuffle = self.val_shuffle
            self._val_dataloader = loader

        return self._val_dataloader

    @val_dataloader.setter
    def val_dataloader(self, loader):
        """设置验证数据加载器"""
        self._val_dataloader = loader


    # ============ EMA属性 ============

    @property
    def ema(self) -> nn.Module:
        """指数移动平均模型"""
        return self._ema

    @ema.setter
    def ema(self, obj):
        """设置EMA模型"""
        self._ema = obj


    # ============ 混合精度训练属性 ============

    @property
    def scaler(self) -> GradScaler:
        """
        梯度缩放器

        延迟初始化：只在启用AMP且CUDA可用时创建
        """
        if self._scaler is None and self.use_amp and torch.cuda.is_available():
            self._scaler = GradScaler()
        return self._scaler

    @scaler.setter
    def scaler(self, obj: GradScaler):
        """设置梯度缩放器"""
        self._scaler = obj


    # ============ Shuffle属性 ============

    @property
    def val_shuffle(self):
        """验证数据是否shuffle"""
        if self._val_shuffle is None:
            print('warning: set default val_shuffle=False')
            return False
        return self._val_shuffle

    @val_shuffle.setter
    def val_shuffle(self, shuffle):
        """设置验证数据shuffle"""
        assert isinstance(shuffle, bool), 'shuffle must be bool'
        self._val_shuffle = shuffle

    @property
    def train_shuffle(self):
        """训练数据是否shuffle"""
        if self._train_shuffle is None:
            print('warning: set default train_shuffle=True')
            return True
        return self._train_shuffle

    @train_shuffle.setter
    def train_shuffle(self, shuffle):
        """设置训练数据shuffle"""
        assert isinstance(shuffle, bool), 'shuffle must be bool'
        self._train_shuffle = shuffle


    # ============ Batch Size属性 ============

    @property
    def train_batch_size(self):
        """训练batch size"""
        if self._train_batch_size is None and isinstance(self.batch_size, int):
            print(f'warning: set train_batch_size=batch_size={self.batch_size}')
            return self.batch_size
        return self._train_batch_size

    @train_batch_size.setter
    def train_batch_size(self, batch_size):
        """设置训练batch size"""
        assert isinstance(batch_size, int), 'batch_size must be int'
        self._train_batch_size = batch_size

    @property
    def val_batch_size(self):
        """验证batch size"""
        if self._val_batch_size is None:
            print(f'warning: set val_batch_size=batch_size={self.batch_size}')
            return self.batch_size
        return self._val_batch_size

    @val_batch_size.setter
    def val_batch_size(self, batch_size):
        """设置验证batch size"""
        assert isinstance(batch_size, int), 'batch_size must be int'
        self._val_batch_size = batch_size


    # ============ 输出目录属性 ============

    @property
    def output_dir(self):
        """输出目录"""
        if self._output_dir is None:
            return self.log_dir
        return self._output_dir

    @output_dir.setter
    def output_dir(self, root):
        """设置输出目录"""
        self._output_dir = root


    # ============ 打印频率属性 ============

    @property
    def print_freq(self):
        """打印频率"""
        if self._print_freq is None:
            return self.log_step
        return self._print_freq

    @print_freq.setter
    def print_freq(self, n):
        """设置打印频率"""
        assert isinstance(n, int), 'print_freq must be int'
        self._print_freq = n
