"""
对比去噪训练模块 (Contrastive Denoising Training)

对比去噪训练是RT-DETR引入的一种训练策略，用于提高模型对噪声标签的鲁棒性。

核心思想：
    - 对真实目标添加噪声（标签噪声+位置噪声）
    - 模型需要"去噪"才能正确预测
    - 这使得模型学习到更鲁棒的特征表示

噪声类型：
    1. 标签噪声 (Label Noise)：随机翻转部分目标的类别标签
    2. 位置噪声 (Box Noise)：随机偏移部分目标的位置

对比去噪的工作流程：
    1. 为每个真实目标创建正样本对（加噪声）和负样本对（不加噪声）
    2. 正样本对：模型需要预测接近原始标签的输出
    3. 负样本对：模型需要预测为"背景"类别
    4. 使用注意力掩码隔离正负样本之间的交互

作者: lyuwenyu
"""


import torch

from .utils import inverse_sigmoid
from .box_ops import box_cxcywh_to_xyxy, box_xyxy_to_cxcywh



def get_contrastive_denoising_training_group(targets,
                                             num_classes,
                                             num_queries,
                                             class_embed,
                                             num_denoising=100,
                                             label_noise_ratio=0.5,
                                             box_noise_scale=1.0,):
    """
    生成对比去噪训练的查询和掩码

    对比去噪训练的核心是创建正负样本对：
    - 正样本：带有噪声的真实目标（标签+位置）
    - 负样本：真实目标的副本但不添加噪声
    - 模型需要学会区分并"去噪"正样本

    Args:
        targets: 真实标签列表，每个元素包含 'labels' 和 'boxes'
        num_classes: 目标类别数
        num_queries: 原始查询数量
        class_embed: 类别嵌入层，用于将类别ID映射到特征
        num_denoising: 去噪查询总数
        label_noise_ratio: 标签噪声比例
        box_noise_scale: 边界框噪声规模

    Returns:
        input_query_class: 去噪查询的类别嵌入
        input_query_bbox: 去噪查询的边界框（未激活）
        attn_mask: 注意力掩码，控制查询之间的交互
        dn_meta: 去噪元信息，包含正样本索引等

    工作流程：
        1. 填充真实目标到batch最大长度
        2. 复制真实目标创建正负样本对
        3. 对正样本添加标签噪声和位置噪声
        4. 生成注意力掩码隔离正负样本
    """
    # 如果去噪数量<=0，直接返回None
    if num_denoising <= 0:
        return None, None, None, None

    # 统计每个样本的真实目标数量
    num_gts = [len(t['labels']) for t in targets]
    device = targets[0]['labels'].device

    # 获取batch中最大真实目标数量
    max_gt_num = max(num_gts)
    if max_gt_num == 0:
        return None, None, None, None

    # 计算每组包含的正样本数量（正负样本对）
    # 每组包含2*max_gt_num个样本（max_gt_num个正样本 + max_gt_num个负样本）
    num_group = num_denoising // max_gt_num
    num_group = 1 if num_group == 0 else num_group

    bs = len(num_gts)  # batch大小

    # ============ 1. 初始化去噪查询容器 ============
    # 类别：填充为背景类（num_classes）
    input_query_class = torch.full([bs, max_gt_num], num_classes, dtype=torch.int32, device=device)
    # 边界框：初始化为全零
    input_query_bbox = torch.zeros([bs, max_gt_num, 4], device=device)
    # 有效掩码：标记哪些是有效的真实目标
    pad_gt_mask = torch.zeros([bs, max_gt_num], dtype=torch.bool, device=device)

    # ============ 2. 填充真实目标 ============
    for i in range(bs):
        num_gt = num_gts[i]
        if num_gt > 0:
            # 填充类别和边界框
            input_query_class[i, :num_gt] = targets[i]['labels']
            input_query_bbox[i, :num_gt] = targets[i]['boxes']
            # 标记有效位置
            pad_gt_mask[i, :num_gt] = 1

    # ============ 3. 创建正负样本对 ============
    # 复制每个样本以创建正负对
    # 正样本（后半部分）：将添加噪声
    # 负样本（前半部分）：不添加噪声
    input_query_class = input_query_class.tile([1, 2 * num_group])  # [bs, max_gt_num * 2 * num_group]
    input_query_bbox = input_query_bbox.tile([1, 2 * num_group, 1])
    pad_gt_mask = pad_gt_mask.tile([1, 2 * num_group])

    # ============ 4. 生成正负样本掩码 ============
    # negative_gt_mask: 标记哪些是负样本位置
    negative_gt_mask = torch.zeros([bs, max_gt_num * 2, 1], device=device)
    negative_gt_mask[:, max_gt_num:] = 1  # 后半部分为负样本
    negative_gt_mask = negative_gt_mask.tile([1, num_group, 1])

    # positive_gt_mask: 标记哪些是正样本位置
    positive_gt_mask = 1 - negative_gt_mask

    # ============ 5. 记录正样本索引 ============
    # 用于后续损失计算时匹配正样本
    positive_gt_mask = positive_gt_mask.squeeze(-1) * pad_gt_mask  # 只保留有效的正样本
    dn_positive_idx = torch.nonzero(positive_gt_mask)[:, 1]  # 获取正样本的索引
    # 按每个样本分割正样本索引
    dn_positive_idx = torch.split(dn_positive_idx, [n * num_group for n in num_gts])

    # 计算总去噪查询数量
    num_denoising = int(max_gt_num * 2 * num_group)

    # ============ 6. 添加标签噪声 ============
    if label_noise_ratio > 0:
        # 随机选择一部分正样本添加噪声
        mask = torch.rand_like(input_query_class, dtype=torch.float) < (label_noise_ratio * 0.5)
        # 生成随机的新标签（从所有类别中随机选择）
        new_label = torch.randint_like(mask, 0, num_classes, dtype=input_query_class.dtype)
        # 只对有效的正样本添加噪声
        input_query_class = torch.where(mask & pad_gt_mask, new_label, input_query_class)

    # ============ 7. 添加边界框噪声 ============
    if box_noise_scale > 0:
        # 转换为xyxy格式便于添加噪声
        known_bbox = box_cxcywh_to_xyxy(input_query_bbox)

        # 计算噪声幅度（与边界框大小成正比）
        diff = torch.tile(input_query_bbox[..., 2:] * 0.5, [1, 1, 2]) * box_noise_scale

        # 生成随机噪声
        rand_sign = torch.randint_like(input_query_bbox, 0, 2) * 2.0 - 1.0  # 随机正负号
        rand_part = torch.rand_like(input_query_bbox)  # 随机比例
        # 负样本使用较小的噪声
        rand_part = (rand_part + 1.0) * negative_gt_mask.squeeze(-1) + rand_part * (1 - negative_gt_mask.squeeze(-1))
        rand_part *= rand_sign

        # 应用噪声
        known_bbox += rand_part * diff
        known_bbox.clip_(min=0.0, max=1.0)  # 裁剪到有效范围

        # 转换回cxcywh格式
        input_query_bbox = box_xyxy_to_cxcywh(known_bbox)
        # 转换到未激活空间
        input_query_bbox = inverse_sigmoid(input_query_bbox)

    # ============ 8. 转换为类别嵌入 ============
    input_query_class = class_embed(input_query_class)

    # ============ 9. 生成注意力掩码 ============
    # 总序列长度 = 去噪查询数 + 原始查询数
    tgt_size = num_denoising + num_queries

    # 初始化注意力掩码（全False表示可以交互）
    attn_mask = torch.full([tgt_size, tgt_size], False, dtype=torch.bool, device=device)

    # 原始查询不能看到去噪查询（避免信息泄露）
    attn_mask[num_denoising:, :num_denoising] = True

    # 去噪查询内部：同组内不能互相看到（避免正负样本混淆）
    for i in range(num_group):
        if i == 0:
            # 第一组：只能看到自己组内的正样本
            attn_mask[max_gt_num * 2 * i: max_gt_num * 2 * (i + 1), max_gt_num * 2 * (i + 1): num_denoising] = True
        elif i == num_group - 1:
            # 最后一组：只能看到自己组内的正样本
            attn_mask[max_gt_num * 2 * i: max_gt_num * 2 * (i + 1), :max_gt_num * i * 2] = True
        else:
            # 中间组：只能看到自己组内和之前的组
            attn_mask[max_gt_num * 2 * i: max_gt_num * 2 * (i + 1), max_gt_num * 2 * (i + 1): num_denoising] = True
            attn_mask[max_gt_num * 2 * i: max_gt_num * 2 * (i + 1), :max_gt_num * 2 * i] = True

    # ============ 10. 返回结果 ============
    dn_meta = {
        "dn_positive_idx": dn_positive_idx,       # 正样本索引
        "dn_num_group": num_group,                 # 组数
        "dn_num_split": [num_denoising, num_queries]  # 分割点
    }

    return input_query_class, input_query_bbox, attn_mask, dn_meta
