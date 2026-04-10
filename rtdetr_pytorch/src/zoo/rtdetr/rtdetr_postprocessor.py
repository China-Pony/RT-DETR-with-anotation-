"""
RT-DETR后处理器模块 (PostProcessor)

后处理器负责将模型的原始输出转换为最终的可视化结果。

主要功能：
    1. 从模型输出中提取类别分数和边界框预测
    2. 筛选top-k个最高分数的检测结果
    3. 边界框格式转换（cxcywh -> xyxy）
    4. 将相对坐标转换为原始图像尺寸
    5. MSCOCO类别映射（可选）

推理流程：
    模型输出（归一化cxcywh格式）
        ↓
    格式转换（归一化xyxy格式）
        ↓
    坐标映射到原始图像尺寸
        ↓
    分数排序和Top-k筛选
        ↓
    类别标签计算
        ↓
    最终检测结果

作者: lyuwenyu
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import torchvision

from src.core import register


__all__ = ['RTDETRPostProcessor']


@register
class RTDETRPostProcessor(nn.Module):
    """
    RT-DETR后处理器

    将模型输出的logits和boxes转换为最终检测结果。

    处理流程：
        1. 边界框格式转换：cxcywh(归一化) -> xyxy(归一化) -> xyxy(像素)
        2. 分数处理：sigmoid/softmax得到各类别分数
        3. Top-k筛选：选出分数最高的检测结果
        4. 类别计算：根据索引计算类别标签
        5. 结果打包：组织为统一的输出格式

    Attributes:
        use_focal_loss: 是否使用Focal Loss（影响分数处理方式）
        num_top_queries: 最终保留的检测数量
        num_classes: 目标类别数
        remap_mscoco_category: 是否将COCO类别映射到超类
        deploy_mode: 部署模式标志
    """

    # 共享参数：这些属性会在所有实例间共享
    __share__ = ['num_classes', 'use_focal_loss', 'num_top_queries', 'remap_mscoco_category']

    def __init__(self, num_classes=80, use_focal_loss=True, num_top_queries=300, remap_mscoco_category=False) -> None:
        """
        初始化后处理器

        Args:
            num_classes: 目标类别数（不含背景）
            use_focal_loss: 训练时是否使用Focal Loss
            num_top_queries: 最终输出的检测结果数量
            remap_mscoco_category: 是否将80类COCO标签映射到11个超类
        """
        super().__init__()
        self.use_focal_loss = use_focal_loss
        self.num_top_queries = num_top_queries
        self.num_classes = num_classes
        self.remap_mscoco_category = remap_mscoco_category
        self.deploy_mode = False

    def extra_repr(self) -> str:
        """
        返回额外的表示信息，用于print时的调试输出
        """
        return f'use_focal_loss={self.use_focal_loss}, num_classes={self.num_classes}, num_top_queries={self.num_top_queries}'

    def forward(self, outputs, orig_target_sizes):
        """
        前向传播：处理模型输出得到最终检测结果

        Args:
            outputs: 模型输出字典，包含：
                - pred_logits: [batch_size, num_queries, num_classes] 类别预测logits
                - pred_boxes: [batch_size, num_queries, 4] 边界框预测(cxcywh格式，归一化)
            orig_target_sizes: 原始图像尺寸 [batch_size, 2]，每行为[height, width]

        Returns:
            results: 检测结果列表，每个元素对应一个图像的检测结果：
                - labels: [num_top_queries] 检测类别
                - boxes: [num_top_queries, 4] 边界框坐标(xyxy格式)
                - scores: [num_top_queries] 置信度分数
        """
        # 提取模型输出
        logits, boxes = outputs['pred_logits'], outputs['pred_boxes']

        # ============ 1. 边界框格式转换和坐标映射 ============
        # 格式转换：cxcywh -> xyxy（归一化坐标）
        bbox_pred = torchvision.ops.box_convert(boxes, in_fmt='cxcywh', out_fmt='xyxy')

        # 坐标映射：将归一化坐标乘以原始图像尺寸
        # orig_target_sizes: [batch, 2] -> [batch, 1, 2] -> [batch, 1, 4]
        # 复制width两次(height, width, height, width)，然后相乘得到像素坐标
        bbox_pred *= orig_target_sizes.repeat(1, 2).unsqueeze(1)

        # ============ 2. 分数处理和Top-k筛选 ============
        if self.use_focal_loss:
            # Focal Loss模式：使用sigmoid处理多标签分类
            # scores: [batch, num_queries, num_classes]
            scores = F.sigmoid(logits)

            # 展平并选取top-k个最高分数
            # flatten(1): [batch, num_queries*num_classes]
            # topk: 返回最大值和索引
            scores, index = torch.topk(scores.flatten(1), self.num_top_queries, axis=-1)

            # 计算类别标签：index = class_id + query_id * num_classes
            # 因此 class_id = index % num_classes
            labels = index % self.num_classes
            # 计算查询索引：query_id = index // num_classes
            index = index // self.num_classes

            # 根据查询索引收集对应的边界框
            boxes = bbox_pred.gather(dim=1, index=index.unsqueeze(-1).repeat(1, 1, bbox_pred.shape[-1]))

        else:
            # Softmax模式：用于单标签分类（不使用Focal Loss时）
            # 取最后一个类别（背景类）之外的分数
            scores = F.softmax(logits)[:, :, :-1]  # [batch, num_queries, num_classes-1]

            # 取最大分数和对应类别
            scores, labels = scores.max(dim=-1)  # labels: [batch, num_queries]
            boxes = bbox_pred

            # 如果查询数超过num_top_queries，筛选top-k
            if scores.shape[1] > self.num_top_queries:
                scores, index = torch.topk(scores, self.num_top_queries, dim=1)
                # 根据索引重新排列labels和boxes
                labels = torch.gather(labels, dim=1, index=index)
                boxes = torch.gather(boxes, dim=1, index=index.unsqueeze(-1).tile(1, 1, boxes.shape[-1]))

        # ============ 3. 部署模式处理 ============
        if self.deploy_mode:
            # 部署模式：直接返回labels, boxes, scores
            return labels, boxes, scores

        # ============ 4. MSCOCO类别映射（可选） ============
        if self.remap_mscoco_category:
            # 将80类COCO类别映射到11个超类
            # 例如：person -> person, car -> vehicle等
            from ...data.coco import mscoco_label2category
            labels = torch.tensor([mscoco_label2category[int(x.item())] for x in labels.flatten()])\
                .to(boxes.device).reshape(labels.shape)

        # ============ 5. 打包结果 ============
        results = []
        for lab, box, sco in zip(labels, boxes, scores):
            result = dict(labels=lab, boxes=box, scores=sco)
            results.append(result)

        return results

    def deploy(self, ):
        """
        切换到部署模式

        部署模式下：
        1. 设置评估模式
        2. 简化输出格式（不打包为字典列表）
        3. 跳过类别映射等后处理

        Returns:
            self: 返回自身以便链式调用
        """
        self.eval()
        self.deploy_mode = True
        return self

    @property
    def iou_types(self, ):
        """
        返回支持的IoU类型

        用于评估指标计算和结果格式化。
        当前只支持边界框检测。
        """
        return ('bbox', )
