"""
分布式训练工具模块

提供PyTorch分布式训练的各种辅助函数。

主要功能：
    1. 分布式环境初始化
    2. 分布式数据采样
    3. 模型DDP封装
    4. 多进程同步
    5. 随机种子设置

分布式训练概念：
    - RANK: 当前进程在所有进程中的编号
    - WORLD_SIZE: 总进程数
    - LOCAL_RANK: 当前节点内的进程编号
    - 主进程 (RANK=0): 负责日志输出和模型保存

参考:
    - PyTorch Distributed: https://pytorch.org/docs/stable/elastic/run.html
    - PyTorch Vision: https://github.com/pytorch/vision
    - DETR: https://github.com/facebookresearch/detr

作者: lyuwenyu
"""

import random
import numpy as np

import torch
import torch.nn as nn
import torch.distributed
import torch.distributed as tdist

from torch.nn.parallel import DistributedDataParallel as DDP

from torch.utils.data import DistributedSampler
from torch.utils.data.dataloader import DataLoader


def init_distributed():
    """
    初始化分布式训练环境

    通过环境变量初始化分布式进程组，支持：
    - NCCL后端（GPU推荐）
    - Gloo后端（CPU）

    环境变量（由torchrun设置）：
        - RANK: 全局进程编号
        - LOCAL_RANK: 本地进程编号
        - WORLD_SIZE: 总进程数

    Returns:
        bool: 是否成功初始化分布式模式
    """
    try:
        # 通过环境变量初始化进程组
        # torchrun会自动设置这些环境变量
        tdist.init_process_group(init_method='env://')
        # 同步所有进程，确保都已完成初始化
        torch.distributed.barrier()

        # 获取当前进程的rank和设备
        rank = get_rank()
        device = torch.device(f'cuda:{rank}')
        torch.cuda.set_device(device)

        # 设置主进程打印（只有rank=0的进程打印日志）
        setup_print(rank == 0)
        print('Initialized distributed mode...')

        return True

    except:
        print('Not init distributed mode.')
        return False


def setup_print(is_main):
    """
    设置主进程打印控制

    在分布式训练中，只有主进程（RANK=0）应该打印日志，
    其他进程的打印会被禁用以避免输出混乱。

    Args:
        is_main: 当前是否是主进程
    """
    import builtins as __builtin__
    builtin_print = __builtin__.print

    def print(*args, **kwargs):
        """自定义打印函数"""
        force = kwargs.pop('force', False)  # 允许强制打印
        if is_main or force:  # 只有主进程或强制打印时才输出
            builtin_print(*args, **kwargs)

    __builtin__.print = print


def is_dist_available_and_initialized():
    """
    检查分布式训练是否可用且已初始化

    Returns:
        bool: 分布式训练是否已初始化
    """
    if not tdist.is_available():
        return False
    if not tdist.is_initialized():
        return False
    return True


def get_rank():
    """
    获取当前进程的全局编号

    RANK是进程在所有进程中的唯一标识：
    - RANK=0: 主进程，负责日志和模型保存
    - RANK=1,2,...: 其他进程

    Returns:
        int: 当前进程的RANK，未初始化则返回0
    """
    if not is_dist_available_and_initialized():
        return 0
    return tdist.get_rank()


def get_world_size():
    """
    获取总进程数

    Returns:
        int: 总进程数，未初始化则返回1（单卡模式）
    """
    if not is_dist_available_and_initialized():
        return 1
    return tdist.get_world_size()


def is_main_process():
    """
    判断当前是否是主进程

    Returns:
        bool: RANK==0时返回True
    """
    return get_rank() == 0


def save_on_master(*args, **kwargs):
    """
    仅在主进程保存模型

    分布式训练中，所有进程都会调用模型保存，
    但只有主进程实际执行保存操作，避免文件冲突。

    Args:
        *args, **kwargs: torch.save的参数
    """
    if is_main_process():
        torch.save(*args, **kwargs)


def warp_model(model, find_unused_parameters=False, sync_bn=False,):
    """
    将模型包装为分布式数据并行（DDP）模型

    DDP是PyTorch推荐的分布式训练方式：
    - 每个进程有独立的模型副本
    - 梯度通过all-reduce同步
    - 比DP更高效，支持多节点

    Args:
        model: 要包装的模型
        find_unused_parameters: 是否查找未使用的参数（用于有分支的网络）
        sync_bn: 是否使用同步BatchNorm

    Returns:
        包装后的模型（单卡或DDP）
    """
    if is_dist_available_and_initialized():
        rank = get_rank()
        # 同步BatchNorm：将各卡的BatchNorm统计量同步
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model) if sync_bn else model
        # DDP包装
        model = DDP(model, device_ids=[rank], output_device=rank,
                    find_unused_parameters=find_unused_parameters)
    return model


def warp_loader(loader, shuffle=False):
    """
    将数据加载器包装为分布式采样

    分布式训练时，需要使用DistributedSampler来分配数据：
    - 每个进程看到不同的数据子集
    - 保证各进程处理的数据不重复

    Args:
        loader: 原始数据加载器
        shuffle: 是否打乱数据

    Returns:
        包装后的数据加载器
    """
    if is_dist_available_and_initialized():
        # 创建分布式采样器
        sampler = DistributedSampler(loader.dataset, shuffle=shuffle)
        # 使用采样器创建新的数据加载器
        loader = DataLoader(loader.dataset,
                           loader.batch_size,
                           sampler=sampler,
                           drop_last=loader.drop_last,
                           collate_fn=loader.collate_fn,
                           pin_memory=loader.pin_memory,
                           num_workers=loader.num_workers, )
    return loader


def is_parallel(model) -> bool:
    """
    判断模型是否是并行模式

    检查模型类型是否为DataParallel或DistributedDataParallel

    Returns:
        bool: 是否是并行模式
    """
    return type(model) in (torch.nn.parallel.DataParallel,
                            torch.nn.parallel.DistributedDataParallel)


def de_parallel(model) -> nn.Module:
    """
    解并行化模型

    将DP/DDP包装的模型还原为单卡模型，
    用于推理或模型导出。

    Args:
        model: 并行化的模型

    Returns:
        单卡模型
    """
    return model.module if is_parallel(model) else model


def reduce_dict(data, avg=True):
    """
    归并字典中的张量

    分布式训练中，将所有进程的字典按key对齐后，
    对value进行all-reduce操作（求和或平均）。

    用于收集各进程的统计量（如损失值）。

    Args:
        data: 字典，值为张量
        avg: 是否取平均（True=平均，False=求和）

    Returns:
        归并后的字典
    """
    world_size = get_world_size()
    if world_size < 2:
        return data

    with torch.no_grad():
        keys, values = [], []
        # 按key排序保证各进程顺序一致
        for k in sorted(data.keys()):
            keys.append(k)
            values.append(data[k])

        # 堆叠并all-reduce
        values = torch.stack(values, dim=0)
        tdist.all_reduce(values)

        # 取平均
        if avg is True:
            values /= world_size

        # 重新组装为字典
        _data = {k: v for k, v in zip(keys, values)}

    return _data


def all_gather(data):
    """
    收集所有进程的数据

    将各进程的数据收集到列表中，
    支持任意可pickle的数据类型。

    Args:
        data: 任意可序列化数据

    Returns:
        list: 各进程数据的列表，长度为world_size
    """
    world_size = get_world_size()
    if world_size == 1:
        return [data]

    # 使用all_gather_object收集任意Python对象
    data_list = [None] * world_size
    tdist.all_gather_object(data_list, data)
    return data_list


import time


def sync_time():
    """
    同步各进程的时间

    在分布式训练中使用，确保所有进程都到达某一点后，
    再获取当前时间，避免时间不一致。

    Returns:
        float: 同步后的当前时间戳
    """
    if torch.cuda.is_available():
        # 等待所有CUDA操作完成
        torch.cuda.synchronize()

    return time.time()


def set_seed(seed):
    """
    设置随机种子以确保可复现性

    设置以下库的随机种子：
    - PyTorch
    - NumPy
    - Python random

    Args:
        seed: 随机种子值
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
