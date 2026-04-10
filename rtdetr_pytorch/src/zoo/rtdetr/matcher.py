"""
匈牙利匹配器模块

匈牙利匹配算法(Hungarian Algorithm)用于解决二分图最优匹配问题。
在目标检测中，用于将网络预测的300个查询(Query)与真实目标进行最优匹配。

核心思想：
    - DETR等端到端检测器输出固定数量的预测框（如300个）
    - 图像中实际目标数量通常远小于预测框数量
    - 匈牙利算法找到预测框与真实框之间总成本最低的一对一匹配
    - 未匹配的预测框被标记为"无目标"(背景)

作者: lyuwenyu
参考: facebookresearch/detr
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# scipy库提供的linear_sum_assignment实现了匈牙利算法
from scipy.optimize import linear_sum_assignment
from torch import nn

from .box_ops import box_cxcywh_to_xyxy, generalized_box_iou

from src.core import register


@register
class HungarianMatcher(nn.Module):
    """
    匈牙利匹配器

    该模块计算预测框与真实框之间的最优匹配，通过最小化总匹配成本实现。
    匹配成本由三部分组成：分类成本、边界框L1距离成本、GIoU成本。

    工作流程：
        1. 计算每个(预测框, 真实框)对的匹配成本
        2. 构建成本矩阵 [num_queries, num_targets]
        3. 使用匈牙利算法求解最优匹配
        4. 返回匹配对索引 (预测索引, 真实索引)

    Attributes:
        cost_class: 分类成本在总成本中的权重
        cost_bbox: 边界框L1距离成本的权重
        cost_giou: GIoU成本的权重
        use_focal_loss: 是否使用Focal Loss计算分类成本
        alpha: Focal Loss的alpha参数
        gamma: Focal Loss的gamma参数
    """

    # 共享参数：use_focal_loss会在所有实例间共享
    __share__ = ['use_focal_loss', ]

    def __init__(self, weight_dict, use_focal_loss=False, alpha=0.25, gamma=2.0):
        """
        初始化匈牙利匹配器

        Args:
            weight_dict: 成本权重字典，包含 'cost_class', 'cost_bbox', 'cost_giou'
            use_focal_loss: 是否使用Focal Loss（对于密集目标检测任务更有效）
            alpha: Focal Loss的聚焦参数，控制易分类样本的衰减率
            gamma: Focal Loss的指数参数，控制难分类样本的权重提升
        """
        super().__init__()
        # 提取各类成本的权重
        self.cost_class = weight_dict['cost_class']      # 分类成本权重
        self.cost_bbox = weight_dict['cost_bbox']        # L1边界框成本权重
        self.cost_giou = weight_dict['cost_giou']        # GIoU成本权重

        self.use_focal_loss = use_focal_loss
        self.alpha = alpha
        self.gamma = gamma

        # 确保至少有一个成本不为零
        assert self.cost_class != 0 or self.cost_bbox != 0 or self.cost_giou != 0, "all costs cant be 0"

    @torch.no_grad()
    def forward(self, outputs, targets):
        """
        执行匈牙利匹配

        Args:
            outputs: 模型输出字典，包含:
                - "pred_logits": [batch_size, num_queries, num_classes] 分类logits
                - "pred_boxes": [batch_size, num_queries, 4] 边界框预测 (cxcywh格式，归一化)
            targets: 真实标签列表，长度为batch_size，每个元素包含:
                - "labels": [num_target_boxes] 真实类别标签
                - "boxes": [num_target_boxes, 4] 真实边界框 (cxcywh格式，归一化)

        Returns:
            indices: 匹配结果列表，每个元素为(batch_idx, (pred_idx, target_idx))元组
                - batch_idx: batch中的样本索引
                - pred_idx: 匹配的预测框索引
                - target_idx: 对应的真实目标索引
                - 每个样本返回min(num_queries, num_target_boxes)个匹配对
        """
        bs, num_queries = outputs["pred_logits"].shape[:2]  # batch大小和查询数量

        # 将预测logits展平为 [batch_size * num_queries, num_classes]
        # 用于后续计算所有预测框的类别概率
        if self.use_focal_loss:
            # Focal Loss版本：计算sigmoid概率
            out_prob = F.sigmoid(outputs["pred_logits"].flatten(0, 1))
        else:
            # 标准版本：计算softmax概率
            out_prob = outputs["pred_logits"].flatten(0, 1).softmax(-1)

        # 将预测边界框展平为 [batch_size * num_queries, 4]
        out_bbox = outputs["pred_boxes"].flatten(0, 1)

        # 拼接所有样本的真实标签和边界框
        tgt_ids = torch.cat([v["labels"] for v in targets])      # 所有真实类别
        tgt_bbox = torch.cat([v["boxes"] for v in targets])      # 所有真实框

        # ============ 计算分类成本 ============
        # 对于每个预测框，计算其对每个真实类别的"负对数似然"
        # cost_class[i,j] 表示预测框i匹配真实目标j的分类成本
        # 近似为 1 - prob[target_class]，即概率越低成本越高
        if self.use_focal_loss:
            # Focal Loss版本的分类成本计算
            # neg_cost_class: 负样本成本（概率越高成本越低）
            # pos_cost_class: 正样本成本（概率越低成本越高）
            out_prob = out_prob[:, tgt_ids]  # 提取目标类别的概率
            neg_cost_class = (1 - self.alpha) * (out_prob**self.gamma) * (-(1 - out_prob + 1e-8).log())
            pos_cost_class = self.alpha * ((1 - out_prob)**self.gamma) * (-(out_prob + 1e-8).log())
            cost_class = pos_cost_class - neg_cost_class
        else:
            # 标准版本的分类成本：-log(prob[target_class])
            # 概率越高，成本越低（接近0）
            cost_class = -out_prob[:, tgt_ids]

        # ============ 计算L1边界框成本 ============
        # 使用欧几里得距离（C何范数）计算边界框差异
        # cost_bbox[i,j] 表示预测框i与真实目标j的L1距离
        cost_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)

        # ============ 计算GIoU成本 ============
        # GIoU是一种比IoU更好的度量，不仅考虑重叠还考虑尺度差异
        # cost_giou[i,j] 表示预测框i与真实目标j的GIoU成本（负值，越接近1成本越低）
        # 需要将cxcywh格式转换为xyxy格式
        cost_giou = -generalized_box_iou(
            box_cxcywh_to_xyxy(out_bbox),
            box_cxcywh_to_xyxy(tgt_bbox)
        )

        # ============ 构建最终成本矩阵 ============
        # 总成本 = 分类成本 + 边界框成本 + GIoU成本（各有权重）
        C = self.cost_bbox * cost_bbox + self.cost_class * cost_class + self.cost_giou * cost_giou

        # 重塑为 [batch_size, num_queries, num_targets]
        C = C.view(bs, num_queries, -1).cpu()

        # 计算每个样本的真实目标数量
        sizes = [len(v["boxes"]) for v in targets]

        # ============ 匈牙利算法求解 ============
        # 对每个样本分别进行最优匹配
        # linear_sum_assignment是scipy实现的匈牙利算法
        # 输入：成本矩阵
        # 输出：(行索引, 列索引)表示最优匹配对
        indices = [linear_sum_assignment(c[i]) for i, c in enumerate(C.split(sizes, -1))]

        # 转换为PyTorch张量格式
        return [(torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)) for i, j in indices]
