"""
损失函数模块 (Criterion)

损失函数是训练DETR类模型的核心组件，负责计算模型预测与真实标签之间的差异。

核心组件：
    1. 匈牙利匹配器 (HungarianMatcher)：将预测框与真实框进行最优匹配
    2. 分类损失：计算类别预测的损失
    3. 边界框损失：计算位置预测的损失（L1 + GIoU）
    4. 辅助损失：增强训练稳定性

支持的损失类型：
    - CE: 交叉熵损失
    - BCE: 二元交叉熵损失
    - Focal: Focal Loss（适合密集目标检测）
    - VFL: Varifocal Loss（适合目标检测中的类别不平衡）

训练流程：
    1. 匈牙利匹配：建立预测与真实目标之间的对应关系
    2. 计算匹配对的损失：分类损失 + 边界框损失
    3. 汇总损失：加权求和所有损失项
    4. 反向传播：更新模型参数

作者: lyuwenyu
参考: facebookresearch/detr
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from .box_ops import box_cxcywh_to_xyxy, box_iou, generalized_box_iou

from src.misc.dist import get_world_size, is_dist_available_and_initialized
from src.core import register


@register
class SetCriterion(nn.Module):
    """
    DETR损失函数计算器

    使用匈牙利匹配算法建立预测与真实目标之间的最优匹配，
    然后计算匹配对之间的分类损失和边界框损失。

    工作流程：
        1. 使用匈牙利匹配器获取每个样本的匹配结果
        2. 根据匹配结果提取对应的预测和真实值
        3. 计算各类损失：分类损失、边界框损失、GIoU损失等
        4. 汇总所有损失项并返回

    损失组成：
        - loss_ce/loss_bce/loss_focal/loss_vfl: 分类损失
        - loss_bbox: L1边界框损失
        - loss_giou: GIoU损失
        - cardinality_error: 基数误差（用于监控）

    Attributes:
        num_classes: 目标类别数（不含背景）
        matcher: 匈牙利匹配器实例
        weight_dict: 各损失项的权重
        losses: 要计算的损失类型列表
        alpha: Focal Loss的alpha参数
        gamma: Focal Loss的gamma参数
        eos_coef: 背景类的权重系数
    """

    # 共享参数：num_classes会在所有实例间共享
    __share__ = ['num_classes', ]
    # 依赖注入：matcher通过字符串名称引用
    __inject__ = ['matcher', ]

    def __init__(self, matcher, weight_dict, losses, alpha=0.2, gamma=2.0, eos_coef=1e-4, num_classes=80):
        """
        初始化损失函数计算器

        Args:
            matcher: 匈牙利匹配器，用于建立预测与真实的对应关系
            weight_dict: 损失权重字典，如 {'loss_ce': 1, 'loss_bbox': 5, 'loss_giou': 2}
            losses: 要计算的损失类型列表，如 ['labels', 'boxes']
            alpha: Focal Loss的alpha参数，控制正负样本平衡
            gamma: Focal Loss的gamma参数，控制难易样本权重
            eos_coef: 背景类（no-object）的相对权重，用于处理类别不平衡
            num_classes: 目标类别数（不含背景类）
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.losses = losses

        # 创建背景类的权重向量
        # 背景类（最后一个类别）的权重较低，用于处理正负样本不平衡
        empty_weight = torch.ones(self.num_classes + 1)
        empty_weight[-1] = eos_coef  # 背景类权重
        self.register_buffer('empty_weight', empty_weight)

        self.alpha = alpha
        self.gamma = gamma


    def loss_labels(self, outputs, targets, indices, num_boxes, log=True):
        """
        计算分类损失（交叉熵）

        Args:
            outputs: 模型输出字典，包含 'pred_logits'
            targets: 真实标签列表
            indices: 匈牙利匹配结果
            num_boxes: 正样本数量（用于损失归一化）
            log: 是否记录分类准确率

        Returns:
            losses: 损失字典，包含 'loss_ce' 和可选的 'class_error'
        """
        assert 'pred_logits' in outputs
        src_logits = outputs['pred_logits']

        # 获取预测与真实匹配的索引
        idx = self._get_src_permutation_idx(indices)

        # 收集匹配的真实类别
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        # 创建完整的目标类别张量（未匹配的位置填充为背景类）
        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o

        # 计算交叉熵损失
        loss_ce = F.cross_entropy(src_logits.transpose(1, 2), target_classes, self.empty_weight)
        losses = {'loss_ce': loss_ce}

        if log:
            # 记录分类误差
            losses['class_error'] = 100 - accuracy(src_logits[idx], target_classes_o)[0]
        return losses


    def loss_labels_bce(self, outputs, targets, indices, num_boxes, log=True):
        """
        计算二元交叉熵损失

        使用BCEWithLogitsLoss计算每个类别的二分类概率
        """
        src_logits = outputs['pred_logits']
        idx = self._get_src_permutation_idx(indices)

        # 收集匹配的类别
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o

        # 转换为one-hot编码
        target = F.one_hot(target_classes, num_classes=self.num_classes + 1)[..., :-1]
        # 计算BCE损失
        loss = F.binary_cross_entropy_with_logits(src_logits, target * 1., reduction='none')
        loss = loss.mean(1).sum() * src_logits.shape[1] / num_boxes
        return {'loss_bce': loss}


    def loss_labels_focal(self, outputs, targets, indices, num_boxes, log=True):
        """
        计算Focal Loss

        Focal Loss通过调整易分类样本的权重来解决类别不平衡问题：
        FL(p) = -α(1-p)^γ * log(p)  for 正样本
        FL(p) = -(1-α)p^γ * log(1-p)  for 负样本

        适合密集目标检测任务，可以有效处理大量背景类样本。

        Args:
            outputs: 模型输出
            targets: 真实标签
            indices: 匹配结果
            num_boxes: 正样本数量

        Returns:
            losses: 包含 'loss_focal' 的字典
        """
        assert 'pred_logits' in outputs
        src_logits = outputs['pred_logits']
        idx = self._get_src_permutation_idx(indices)

        # 收集匹配的类别
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o

        # 转换为one-hot编码
        target = F.one_hot(target_classes, num_classes=self.num_classes+1)[..., :-1]

        # 使用torchvision的sigmoid_focal_loss
        loss = torchvision.ops.sigmoid_focal_loss(src_logits, target, self.alpha, self.gamma, reduction='none')
        loss = loss.mean(1).sum() * src_logits.shape[1] / num_boxes

        return {'loss_focal': loss}


    def loss_labels_vfl(self, outputs, targets, indices, num_boxes, log=True):
        """
        计算Varifocal Loss (VFL)

        Varifocal Loss是一种非对称的损失函数，用于目标检测中的IoU感知分类评分：
        - 正样本：根据预测IoU动态调整权重
        - 负样本：标准Focal Loss

        这种设计使模型能够学习到更准确的置信度分数。

        参考: VarifocalNet: An IoU-aware Dense Object Detector
        """
        assert 'pred_boxes' in outputs
        idx = self.get_src_permutation_idx(indices)

        # 获取匹配的预测框和真实框
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)

        # 计算预测框与真实框的IoU
        ious, _ = box_iou(box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(target_boxes))
        ious = torch.diag(ious).detach()  # 只保留匹配的IoU，并分离梯度

        # 获取分类预测
        src_logits = outputs['pred_logits']
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o

        # 转换为one-hot编码
        target = F.one_hot(target_classes, num_classes=self.num_classes + 1)[..., :-1]

        # 创建目标分数（用IoU替代0/1标签）
        target_score_o = torch.zeros_like(target_classes, dtype=src_logits.dtype)
        target_score_o[idx] = ious.to(target_score_o.dtype)
        target_score = target_score_o.unsqueeze(-1) * target

        # 计算预测分数的权重
        pred_score = F.sigmoid(src_logits).detach()
        weight = self.alpha * pred_score.pow(self.gamma) * (1 - target) + target_score

        # 计算VFL损失
        loss = F.binary_cross_entropy_with_logits(src_logits, target_score, weight=weight, reduction='none')
        loss = loss.mean(1).sum() * src_logits.shape[1] / num_boxes
        return {'loss_vfl': loss}


    @torch.no_grad()
    def loss_cardinality(self, outputs, targets, indices, num_boxes):
        """
        计算基数误差（Cardinality Error）

        这不是一个真正的损失，而是用于监控的指标。
        计算预测的非背景目标数量与真实目标数量之间的绝对误差。

        用于观察模型是否倾向于预测过多或过少的检测框。
        """
        pred_logits = outputs['pred_logits']
        device = pred_logits.device

        # 统计每个样本的真实目标数量
        tgt_lengths = torch.as_tensor([len(v["labels"]) for v in targets], device=device)

        # 统计每个样本预测为非背景的数量
        card_pred = (pred_logits.argmax(-1) != pred_logits.shape[-1] - 1).sum(1)

        # 计算L1误差
        card_err = F.l1_loss(card_pred.float(), tgt_lengths.float())
        losses = {'cardinality_error': card_err}
        return losses


    def loss_boxes(self, outputs, targets, indices, num_boxes):
        """
        计算边界框损失

        包含两部分：
        1. L1损失：预测框与真实框的绝对位置差异
        2. GIoU损失：Generalized IoU，衡量框的重叠程度

        两者结合可以同时优化位置精度和框的重叠程度。

        Args:
            outputs: 包含 'pred_boxes' 的字典
            targets: 真实标签
            indices: 匹配结果
            num_boxes: 正样本数量

        Returns:
            losses: 包含 'loss_bbox' 和 'loss_giou' 的字典
        """
        assert 'pred_boxes' in outputs
        idx = self._get_src_permutation_idx(indices)

        # 收集匹配的预测框和真实框
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)

        losses = {}

        # L1损失：计算预测与真实框的绝对差异
        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none')
        losses['loss_bbox'] = loss_bbox.sum() / num_boxes

        # GIoU损失：计算预测与真实框的重叠程度
        # 1 - GIoU 使得重叠越多损失越小
        loss_giou = 1 - torch.diag(generalized_box_iou(
                box_cxcywh_to_xyxy(src_boxes),
                box_cxcywh_to_xyxy(target_boxes)))
        losses['loss_giou'] = loss_giou.sum() / num_boxes
        return losses


    def loss_masks(self, outputs, targets, indices, num_boxes):
        """
        计算分割掩码损失

        用于实例分割任务，包含：
        - Focal Loss：掩码预测的分类损失
        - Dice Loss：掩码重叠度损失

        这里主要用于实例分割，但在目标检测中通常不使用。
        """
        assert "pred_masks" in outputs

        src_idx = self._get_src_permutation_idx(indices)
        tgt_idx = self._get_tgt_permutation_idx(indices)
        src_masks = outputs["pred_masks"]
        src_masks = src_masks[src_idx]
        masks = [t["masks"] for t in targets]

        target_masks, valid = nested_tensor_from_tensor_list(masks).decompose()
        target_masks = target_masks.to(src_masks)
        target_masks = target_masks[tgt_idx]

        # 上采样预测掩码到目标尺寸
        src_masks = interpolate(src_masks[:, None], size=target_masks.shape[-2:],
                                mode="bilinear", align_corners=False)
        src_masks = src_masks[:, 0].flatten(1)

        target_masks = target_masks.flatten(1)
        target_masks = target_masks.view(src_masks.shape)

        losses = {
            "loss_mask": sigmoid_focal_loss(src_masks, target_masks, num_boxes),
            "loss_dice": dice_loss(src_masks, target_masks, num_boxes),
        }
        return losses


    def _get_src_permutation_idx(self, indices):
        """
        获取预测侧的排列索引

        用于将预测结果按照匹配结果重新排列，
        使得预测与真实可以一一对应计算损失。
        """
        # 批次索引：标记每个匹配对属于哪个样本
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        # 预测索引：每个匹配对的预测框索引
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx


    def _get_tgt_permutation_idx(self, indices):
        """
        获取真实侧的排列索引
        """
        # 批次索引
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        # 真实索引
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx


    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        """
        获取指定类型的损失

        Args:
            loss: 损失类型名称
            outputs: 模型输出
            targets: 真实标签
            indices: 匹配结果
            num_boxes: 正样本数量

        Returns:
            损失字典
        """
        loss_map = {
            'labels': self.loss_labels,       # 交叉熵损失
            'cardinality': self.loss_cardinality,  # 基数误差
            'boxes': self.loss_boxes,         # 边界框损失
            'masks': self.loss_masks,          # 掩码损失

            # 可选的分类损失
            'bce': self.loss_labels_bce,      # BCE损失
            'focal': self.loss_labels_focal,  # Focal Loss
            'vfl': self.loss_labels_vfl,      # Varifocal Loss
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)


    def forward(self, outputs, targets):
        """
        计算所有损失

        这是损失函数的主入口，被调用时执行完整的损失计算流程：
        1. 移除辅助输出
        2. 匈牙利匹配
        3. 计算各项损失
        4. 处理辅助损失
        5. 处理去噪辅助损失

        Args:
            outputs: 模型输出字典，包含:
                - pred_logits: [batch, num_queries, num_classes]
                - pred_boxes: [batch, num_queries, 4]
                - aux_outputs: 辅助输出列表
                - dn_aux_outputs: 去噪辅助输出
            targets: 真实标签列表，每个元素包含:
                - labels: 类别张量
                - boxes: 边界框张量

        Returns:
            losses: 所有损失的加权和字典
        """
        # 移除辅助输出，只保留主输出
        outputs_without_aux = {k: v for k, v in outputs.items() if 'aux' not in k}

        # 匈牙利匹配：获取预测与真实的最优匹配
        indices = self.matcher(outputs_without_aux, targets)

        # 计算正样本数量（用于损失归一化）
        num_boxes = sum(len(t["labels"]) for t in targets)
        num_boxes = torch.as_tensor([num_boxes], dtype=torch.float, device=next(iter(outputs.values())).device)

        # 分布式训练时同步正样本数量
        if is_dist_available_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()

        # ============ 计算主输出的损失 ============
        losses = {}
        for loss in self.losses:
            # 计算单个损失项
            l_dict = self.get_loss(loss, outputs, targets, indices, num_boxes)
            # 应用损失权重
            l_dict = {k: l_dict[k] * self.weight_dict[k] for k in l_dict if k in self.weight_dict}
            losses.update(l_dict)

        # ============ 处理解码器辅助损失 ============
        # 每层解码器都有预测输出，计算各层的损失
        if 'aux_outputs' in outputs:
            for i, aux_outputs in enumerate(outputs['aux_outputs']):
                # 重新进行匈牙利匹配
                indices = self.matcher(aux_outputs, targets)
                for loss in self.losses:
                    if loss == 'masks':
                        # 掩码损失计算代价较高，跳过中间层
                        continue

                    kwargs = {}
                    if loss == 'labels':
                        # 只在最后一层记录分类准确率
                        kwargs = {'log': False}

                    # 计算辅助损失
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_boxes, **kwargs)
                    l_dict = {k: l_dict[k] * self.weight_dict[k] for k in l_dict if k in self.weight_dict}
                    l_dict = {k + f'_aux_{i}': v for k, v in l_dict.items()}
                    losses.update(l_dict)

        # ============ 处理去噪辅助损失 ============
        # 对比去噪的损失，用于增强模型鲁棒性
        if 'dn_aux_outputs' in outputs:
            assert 'dn_meta' in outputs, 'dn_meta is required for dn_aux_outputs'

            # 获取去噪匹配的索引
            indices = self.get_cdn_matched_indices(outputs['dn_meta'], targets)
            # 去噪样本数量是原始数量的倍数
            num_boxes = num_boxes * outputs['dn_meta']['dn_num_group']

            for i, aux_outputs in enumerate(outputs['dn_aux_outputs']):
                for loss in self.losses:
                    if loss == 'masks':
                        continue

                    kwargs = {}
                    if loss == 'labels':
                        kwargs = {'log': False}

                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_boxes, **kwargs)
                    l_dict = {k: l_dict[k] * self.weight_dict[k] for k in l_dict if k in self.weight_dict}
                    l_dict = {k + f'_dn_{i}': v for k, v in l_dict.items()}
                    losses.update(l_dict)

        return losses


    @staticmethod
    def get_cdn_matched_indices(dn_meta, targets):
        """
        获取去噪匹配的索引

        用于将去噪查询的预测与对应的真实目标匹配

        Args:
            dn_meta: 去噪元信息，包含正样本索引和组数
            targets: 真实标签

        Returns:
            dn_match_indices: 匹配索引列表
        """
        dn_positive_idx, dn_num_group = dn_meta["dn_positive_idx"], dn_meta["dn_num_group"]
        num_gts = [len(t['labels']) for t in targets]
        device = targets[0]['labels'].device

        dn_match_indices = []
        for i, num_gt in enumerate(num_gts):
            if num_gt > 0:
                # 复制真实目标索引以匹配去噪组
                gt_idx = torch.arange(num_gt, dtype=torch.int64, device=device)
                gt_idx = gt_idx.tile(dn_num_group)
                assert len(dn_positive_idx[i]) == len(gt_idx)
                dn_match_indices.append((dn_positive_idx[i], gt_idx))
            else:
                # 没有真实目标时返回空索引
                dn_match_indices.append((torch.zeros(0, dtype=torch.int64, device=device),
                                         torch.zeros(0, dtype=torch.int64, device=device)))

        return dn_match_indices



@torch.no_grad()
def accuracy(output, target, topk=(1,)):
    """
    计算分类准确率

    Args:
        output: 分类 logits [batch, num_classes]
        target: 真实类别 [batch]
        topk: 返回前k个准确率

    Returns:
        topk准确率列表
    """
    if target.numel() == 0:
        return [torch.zeros([], device=output.device)]
    maxk = max(topk)
    batch_size = target.size(0)

    # 获取top-k预测
    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].view(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res
