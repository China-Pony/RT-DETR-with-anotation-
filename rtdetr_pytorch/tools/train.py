"""
RT-DETR训练脚本

提供RT-DETR模型的训练、验证和微调功能。

支持的功能：
    1. 从头训练 (from scratch)
    2. 断点续训 (resume)
    3. 模型微调 (tuning/finetune)
    4. 仅验证 (test_only)
    5. 混合精度训练 (AMP)
    6. 分布式训练 (DDP)
    7. 随机种子设置 (reproducibility)

使用方式：
    # 从头训练
    python tools/train.py -c configs/rtdetr_r50vd.yml

    # 断点续训
    python tools/train.py -c configs/rtdetr_r50vd.yml -r checkpoint.pth

    # 微调
    python tools/train.py -c configs/rtdetr_r50vd.yml -t pretrained_weights/

    # 仅验证
    python tools/train.py -c configs/rtdetr_r50vd.yml --test-only

    # 混合精度训练
    python tools/train.py -c configs/rtdetr_r50vd.yml --amp

作者: lyuwenyu
"""

import os
import sys

# 将项目根目录添加到Python路径
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import argparse

import src.misc.dist as dist
from src.core import YAMLConfig
from src.solver import TASKS


def main(args) -> None:
    """
    主训练函数

    训练流程：
        1. 初始化分布式环境（如果启用）
        2. 设置随机种子（如果指定）
        3. 加载配置文件
        4. 创建任务Solver
        5. 执行训练或验证

    Args:
        args: 命令行参数，包含:
            - config: 配置文件路径
            - resume: 断点续训的checkpoint路径
            - tuning: 微调的预训练权重路径
            - test_only: 是否仅运行验证
            - amp: 是否使用混合精度训练
            - seed: 随机种子
    """
    # 初始化分布式训练环境
    # 如果未设置分布式相关环境变量，则为单机模式
    dist.init_distributed()

    # 设置随机种子以确保可复现性
    if args.seed is not None:
        dist.set_seed(args.seed)

    # 断言检查：只能选择一种训练模式
    assert not all([args.tuning, args.resume]), \
        'Only support from_scrach or resume or tuning at one time'

    # ============ 加载配置文件 ============
    # YAMLConfig负责解析配置文件并构建模型、优化器等组件
    cfg = YAMLConfig(
        args.config,           # 配置文件路径
        resume=args.resume,    # 断点续训路径
        use_amp=args.amp,      # 混合精度训练
        tuning=args.tuning     # 微调路径
    )

    # ============ 创建任务Solver ============
    # 根据配置文件中的task字段选择对应的Solver
    # task字段指定了训练/验证的具体任务类型
    solver = TASKS[cfg.yaml_cfg['task']](cfg)

    # ============ 执行训练或验证 ============
    if args.test_only:
        # 仅运行验证
        solver.val()
    else:
        # 运行完整训练流程
        solver.fit()


if __name__ == '__main__':
    # ============ 命令行参数解析 ============
    parser = argparse.ArgumentParser(description='RT-DETR训练参数')

    # 必需参数：配置文件路径
    parser.add_argument(
        '--config', '-c',
        type=str,
        help='配置文件路径，YAML格式'
    )

    # 可选参数：断点续训
    # 指定checkpoint路径以继续中断的训练
    parser.add_argument(
        '--resume', '-r',
        type=str,
        help='断点续训的checkpoint路径'
    )

    # 可选参数：微调
    # 指定预训练权重路径用于微调
    parser.add_argument(
        '--tuning', '-t',
        type=str,
        help='微调的预训练权重路径'
    )

    # 可选参数：仅验证模式
    # 不进行训练，仅在验证集上评估模型
    parser.add_argument(
        '--test-only',
        action='store_true',
        default=False,
        help='仅运行验证，不训练'
    )

    # 可选参数：混合精度训练
    # 启用AMP (Automatic Mixed Precision) 以加速训练
    parser.add_argument(
        '--amp',
        action='store_true',
        default=False,
        help='启用混合精度训练 (AMP)'
    )

    # 可选参数：随机种子
    # 设置所有随机库的种子以确保可复现性
    parser.add_argument(
        '--seed',
        type=int,
        help='随机种子，用于结果可复现'
    )

    # 解析命令行参数
    args = parser.parse_args()

    # 执行主函数
    main(args)
