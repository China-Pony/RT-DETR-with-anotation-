"""
目标检测训练引擎模块

提供单个epoch的训练和评估函数。

核心功能：
    1. train_one_epoch: 训练一个epoch
    2. evaluate: 在验证集上评估模型

这些函数被DetSolver调用，构成完整的训练流程。

训练流程（每个batch）：
    1. 前向传播：模型预测
    2. 计算损失：损失函数
    3. 反向传播：梯度计算
    4. 梯度裁剪（可选）：防止梯度爆炸
    5. 参数更新：优化器
    6. EMA更新：更新EMA模型

作者: lyuwenyu
参考: DETR, torchvision
"""

import torch
import torch.nn as nn

from torch.cuda.amp import autocast

from src.misc import MetricLogger, SmoothedValue, reduce_dict, dist
from src.data.coco import CocoEvaluator


@torch.no_grad()
def evaluate(
    model,
    criterion,
    postprocessor,
    data_loader,
    base_ds,
    device,
    output_dir=None
):
    """
    在验证集上评估模型

    评估流程：
        1. 模型推理
        2. 后处理
        3. 统计预测结果
        4. COCO评估

    Args:
        model: 待评估模型
        criterion: 损失函数（用于计算训练统计）
        postprocessor: 后处理器
        data_loader: 验证数据加载器
        base_ds: COCO格式的ground truth
        device: 计算设备
        output_dir: 输出目录

    Returns:
        stats: 评估统计字典
        coco_evaluator: COCO评估器
    """
    model.eval()

    metric_logger = MetricLogger(delimiter="  ")
    metric_logger.add_meter('class_error', SmoothedValue(window_size=1, fmt='{value:.2f}'))

    # 存储所有预测结果
    preds = []

    # ============ 遍历验证集 ============
    for samples, targets in metric_logger.log_every(data_loader, 10):
        samples = samples.to(device)

        # 收集目标图像ID
        target_sizes = torch.tensor([t["orig_size"] for t in targets])
        target_sizes = target_sizes.to(device)

        # 模型推理
        with autocast(enabled=True):
            outputs = model(samples)

        # 后处理
        results = postprocessor(outputs, target_sizes)

        # 收集预测结果（按图像ID索引）
        for result, target in zip(results, targets):
            image_id = int(target['image_id'])
            preds.append({
                'image_id': image_id,
                'category_id': 1,
                'boxes': result['boxes'].cpu().numpy(),
                'scores': result['scores'].cpu().numpy(),
                'labels': result['labels'].cpu().numpy(),
            })

    # ============ 分布式同步 ============
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)

    # ============ COCO评估 ============
    # 收集所有预测并按图像ID组织
    predictions = {}
    for p in preds:
        image_id = p['image_id']
        if image_id not in predictions:
            predictions[image_id] = []
        predictions[image_id].append(p)

    # 创建COCO评估器
    coco_evaluator = CocoEvaluator(base_ds, iou_types=['bbox'])

    # 更新评估器
    coco_evaluator.update(predictions)

    # 等待所有进程完成
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # 分布式同步评估结果
    coco_evaluator.synchronize_between_processes()

    # 累积评估指标
    coco_evaluator.accumulate()

    # 汇总评估结果
    stats = {}
    if coco_evaluator is not None:
        stats = coco_evaluator.coco_eval['bbox'].stats.tolist()

    # 打印评估结果
    coco_evaluator.summarize()

    return stats, coco_evaluator


def train_one_epoch(
    model,
    criterion,
    data_loader,
    optimizer,
    device,
    epoch,
    clip_max_norm=0.,
    print_freq=10,
    ema=None,
    scaler=None
):
    """
    训练一个epoch

    训练流程（每个batch）：
        1. 数据转移到设备
        2. 前向传播（可选AMP）
        3. 计算损失
        4. 反向传播（可选AMP）
        5. 梯度裁剪
        6. 参数更新
        7. EMA更新

    Args:
        model: 待训练模型
        criterion: 损失函数
        data_loader: 训练数据加载器
        optimizer: 优化器
        device: 计算设备
        epoch: 当前epoch编号
        clip_max_norm: 梯度裁剪阈值，0表示不裁剪
        print_freq: 日志打印频率
        ema: EMA模型，None表示不使用
        scaler: AMP梯度缩放器，None表示不使用AMP

    Returns:
        stats: 训练统计字典
    """
    model.train()

    # 创建指标日志记录器
    metric_logger = MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter('class_error', SmoothedValue(window_size=1, fmt='{value:.2f}'))
    metric_logger.add_meter('loss', SmoothedValue(window_size=1, fmt='{value:.4f}'))

    # 遍历训练数据
    for samples, targets in metric_logger.log_every(data_loader, print_freq):
        # 将数据移到设备上
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        # ============ 前向传播 + 计算损失 ============
        with autocast(enabled=scaler is not None):
            outputs = model(samples, targets)
            loss_dict = criterion(outputs, targets)

        # 计算总损失
        weight_dict = criterion.weight_dict
        losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict.keys() if k in weight_dict)

        # 减少损失值（分布式训练时各进程同步）
        loss_dict_reduced = reduce_dict(loss_dict)
        loss_reduced = sum(loss_dict_reduced[k] * weight_dict[k] for k in loss_dict_reduced.keys() if k in weight_dict)

        # 检查损失是否有效
        loss_value = loss_reduced.item()
        if not torch.isfinite(loss_reduced):
            print("Loss is {}, stopping training".format(loss_reduced))
            print(loss_dict_reduced)
            continue

        # ============ 反向传播 + 参数更新 ============
        if scaler is not None:
            # AMP模式：使用梯度缩放器
            scaler.scale(losses).backward()

            # 梯度裁剪
            if clip_max_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_max_norm)

            scaler.step(optimizer)
            scaler.update()
        else:
            # 普通模式
            losses.backward()

            # 梯度裁剪
            if clip_max_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_max_norm)

            optimizer.step()

        # ============ 更新指标 ============
        metric_logger.update(loss=loss_value, **loss_dict_reduced)
        metric_logger.update(class_error=loss_dict_reduced['class_error'])
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        # 清空梯度
        optimizer.zero_grad()

        # ============ 更新EMA模型 ============
        if ema is not None:
            ema.update(model)

    # 分布式同步
    metric_logger.synchronize_between_processes()

    # 收集最终统计
    print("Train stats: {}".format(metric_logger))

    stats = {}
    for k, v in metric_logger.meters.items():
        stats[k] = v.global_avg

    return stats
