"""
训练器基类模块

提供训练器的基础架构和通用功能。

BaseSolver是所有训练器的基类，负责：
    1. 模型、优化器、EMA等组件初始化
    2. 训练状态保存和恢复（checkpoint）
    3. 从预训练模型加载权重（微调）

设计模式：
    - 使用依赖注入：组件通过BaseConfig创建
    - 支持断点续训：保存和恢复完整训练状态
    - 支持微调：加载预训练权重并跳过不匹配的层

作者: lyuwenyu
"""

import torch
import torch.nn as nn

from datetime import datetime
from pathlib import Path
from typing import Dict

from src.misc import dist
from src.core import BaseConfig


class BaseSolver(object):
    """
    训练器基类

    提供训练的通用流程和状态管理。

    主要职责：
        1. 组件初始化：模型、损失函数、优化器、EMA等
        2. 状态管理：保存/加载checkpoint
        3. 断点续训：恢复训练进度
        4. 微调支持：加载预训练权重

    使用方式：
        class MySolver(BaseSolver):
            def fit(self):
                # 实现训练循环
                pass

            def val(self):
                # 实现验证循环
                pass
    """

    def __init__(self, cfg: BaseConfig) -> None:
        """
        初始化训练器

        Args:
            cfg: 配置对象，包含所有训练组件和超参数
        """
        self.cfg = cfg


    def setup(self, ):
        """
        设置训练环境

        初始化所有训练组件：
        1. 模型（支持DDP分布式）
        2. 损失函数
        3. 后处理器
        4. EMA模型
        5. 混合精度缩放器
        6. 输出目录

        注意：
            此方法在train()或eval()中被调用
        """
        cfg = self.cfg
        device = cfg.device
        self.device = device
        self.last_epoch = cfg.last_epoch

        # 包装模型（支持DDP分布式训练）
        self.model = dist.warp_model(
            cfg.model.to(device),
            cfg.find_unused_parameters,
            cfg.sync_bn
        )
        # 损失函数
        self.criterion = cfg.criterion.to(device)
        # 后处理器
        self.postprocessor = cfg.postprocessor

        # 如果是微调模式，先加载预训练权重
        # 注意：必须在EMA构建之前加载
        if self.cfg.tuning:
            print(f'Tuning checkpoint from {self.cfg.tuning}')
            self.load_tuning_state(self.cfg.tuning)

        # 混合精度训练的梯度缩放器
        self.scaler = cfg.scaler
        # EMA模型
        self.ema = cfg.ema.to(device) if cfg.ema is not None else None

        # 创建输出目录
        self.output_dir = Path(cfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)


    def train(self, ):
        """
        训练初始化

        设置优化器、学习率调度器，并准备数据加载器。
        如果指定了resume路径，则恢复训练状态。
        """
        self.setup()
        self.optimizer = self.cfg.optimizer
        self.lr_scheduler = self.cfg.lr_scheduler

        # 如果是断点续训，加载之前的状态
        if self.cfg.resume:
            print(f'Resume checkpoint from {self.cfg.resume}')
            self.resume(self.cfg.resume)

        # 包装数据加载器（支持分布式采样）
        self.train_dataloader = dist.warp_loader(
            self.cfg.train_dataloader,
            shuffle=self.cfg.train_dataloader.shuffle
        )
        self.val_dataloader = dist.warp_loader(
            self.cfg.val_dataloader,
            shuffle=self.cfg.val_dataloader.shuffle
        )


    def eval(self, ):
        """
        验证初始化

        仅设置模型和验证数据加载器，不设置优化器。
        用于仅运行验证的场景。
        """
        self.setup()

        self.val_dataloader = dist.warp_loader(
            self.cfg.val_dataloader,
            shuffle=self.cfg.val_dataloader.shuffle
        )

        # 如果有指定checkpoint，加载它
        if self.cfg.resume:
            print(f'resume from {self.cfg.resume}')
            self.resume(self.cfg.resume)


    def state_dict(self, last_epoch):
        """
        获取完整训练状态字典

        用于保存checkpoint，包含：
        - 模型参数
        - 优化器状态
        - 学习率调度器状态
        - EMA状态
        - 混合精度缩放器状态
        - 当前epoch
        - 保存时间

        Args:
            last_epoch: 当前epoch编号

        Returns:
            state: 包含所有训练状态的字典
        """
        state = {}
        # 解包DDP模型，只保存参数
        state['model'] = dist.de_parallel(self.model).state_dict()
        state['date'] = datetime.now().isoformat()
        state['last_epoch'] = last_epoch

        # 保存各组件状态
        if self.optimizer is not None:
            state['optimizer'] = self.optimizer.state_dict()

        if self.lr_scheduler is not None:
            state['lr_scheduler'] = self.lr_scheduler.state_dict()

        if self.ema is not None:
            state['ema'] = self.ema.state_dict()

        if self.scaler is not None:
            state['scaler'] = self.scaler.state_dict()

        return state


    def load_state_dict(self, state):
        """
        加载训练状态字典

        从checkpoint恢复训练状态。

        Args:
            state: 包含训练状态的字典
        """
        # 加载epoch
        if getattr(self, 'last_epoch', None) and 'last_epoch' in state:
            self.last_epoch = state['last_epoch']
            print('Loading last_epoch')

        # 加载模型
        if getattr(self, 'model', None) and 'model' in state:
            if dist.is_parallel(self.model):
                self.model.module.load_state_dict(state['model'])
            else:
                self.model.load_state_dict(state['model'])
            print('Loading model.state_dict')

        # 加载EMA
        if getattr(self, 'ema', None) and 'ema' in state:
            self.ema.load_state_dict(state['ema'])
            print('Loading ema.state_dict')

        # 加载优化器
        if getattr(self, 'optimizer', None) and 'optimizer' in state:
            self.optimizer.load_state_dict(state['optimizer'])
            print('Loading optimizer.state_dict')

        # 加载学习率调度器
        if getattr(self, 'lr_scheduler', None) and 'lr_scheduler' in state:
            self.lr_scheduler.load_state_dict(state['lr_scheduler'])
            print('Loading lr_scheduler.state_dict')

        # 加载混合精度缩放器
        if getattr(self, 'scaler', None) and 'scaler' in state:
            self.scaler.load_state_dict(state['scaler'])
            print('Loading scaler.state_dict')


    def save(self, path):
        """
        保存checkpoint

        Args:
            path: 保存路径
        """
        state = self.state_dict()
        # 只有主进程保存，避免文件冲突
        dist.save_on_master(state, path)


    def resume(self, path):
        """
        恢复训练

        从checkpoint加载完整训练状态。

        Args:
            path: checkpoint路径
        """
        # 先加载到CPU，避免CUDA内存问题
        state = torch.load(path, map_location='cpu')
        self.load_state_dict(state)


    def load_tuning_state(self, path):
        """
        加载微调权重

        用于从预训练模型开始微调：
        1. 支持从URL加载
        2. 跳过不匹配的层
        3. 优先使用EMA权重

        Args:
            path: 预训练模型路径或URL
        """
        # 支持从URL加载预训练权重
        if 'http' in path:
            state = torch.hub.load_state_dict_from_url(path, map_location='cpu')
        else:
            state = torch.load(path, map_location='cpu')

        # 解包模型（DDP包装）
        module = dist.de_parallel(self.model)

        # 优先使用EMA权重
        if 'ema' in state:
            stat, infos = self._matched_state(module.state_dict(), state['ema']['module'])
        else:
            stat, infos = self._matched_state(module.state_dict(), state['model'])

        # 加载权重，skip不匹配的层
        module.load_state_dict(stat, strict=False)
        print(f'Load model.state_dict, {infos}')


    @staticmethod
    def _matched_state(state: Dict[str, torch.Tensor], params: Dict[str, torch.Tensor]):
        """
        匹配模型状态

        比较当前模型状态和预训练权重，返回匹配的部分。

        Args:
            state: 当前模型状态字典
            params: 预训练权重字典

        Returns:
            matched_state: 匹配且形状一致的权重
            infos: 匹配信息（missed和unmatched的key列表）
        """
        missed_list = []
        unmatched_list = []
        matched_state = {}

        for k, v in state.items():
            if k in params:
                if v.shape == params[k].shape:
                    matched_state[k] = params[k]
                else:
                    unmatched_list.append(k)
            else:
                missed_list.append(k)

        return matched_state, {'missed': missed_list, 'unmatched': unmatched_list}


    def fit(self, ):
        """执行训练 - 子类必须实现"""
        raise NotImplementedError('')


    def val(self, ):
        """执行验证 - 子类必须实现"""
        raise NotImplementedError('')
