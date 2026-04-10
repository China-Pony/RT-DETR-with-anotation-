"""
RT-DETR Transformer解码器模块

解码器是RT-DETR的核心组件，负责从编码器输出的特征中预测目标框和类别。

核心创新：
    1. 可变形注意力机制 (Deformable Attention)：高效处理多尺度特征
    2. 动态参考点 (Dynamic Reference Points)：基于上一层预测调整当前层参考点
    3. 对比去噪训练 (Contrastive Denoising)：提高模型鲁棒性
    4. 两阶段查询选择 (Two-stage Query Selection)：从编码器输出中选择高质量查询

解码器架构：
    1. 编码器输出处理：将多尺度特征展平并拼接
    2. 查询选择：从编码器输出中选择top-k个高质量查询
    3. 解码器层堆叠：多层解码器逐步优化预测
    4. 预测头：类别预测头和边界框预测头

作者: lyuwenyu
"""

import math
import copy
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init

from .denoising import get_contrastive_denoising_training_group
from .utils import deformable_attention_core_func, get_activation, inverse_sigmoid
from .utils import bias_init_with_prob


from src.core import register


__all__ = ['RTDETRTransformer']


class MLP(nn.Module):
    """
    多层感知机 (Multi-Layer Perceptron)

    标准的FFN结构，用于将特征维度从input_dim映射到output_dim。
    中间层使用指定激活函数，输出层不使用激活函数。

    结构：[input_dim -> hidden_dim -> ... -> hidden_dim -> output_dim]
    """

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers, act='relu'):
        """
        Args:
            input_dim: 输入特征维度
            hidden_dim: 中间层特征维度
            output_dim: 输出特征维度
            num_layers: 总层数（包括输入和输出层）
            act: 激活函数类型
        """
        super().__init__()
        self.num_layers = num_layers
        # 创建层列表：[input_dim, hidden_dim, ..., hidden_dim, output_dim]
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))
        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(self, x):
        """
        逐层前向传播
        """
        for i, layer in enumerate(self.layers):
            # 前num_layers-1层使用激活函数，最后一层不使用
            x = self.act(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


class MSDeformableAttention(nn.Module):
    """
    多尺度可变形注意力模块 (Multi-Scale Deformable Attention)

    可变形注意力是一种高效注意力机制，每个注意力头只采样少数几个关键位置，
    大幅降低了计算复杂度，同时保持了捕获局部细节的能力。

    核心思想：
        标准注意力：对所有位置计算注意力权重 -> O(HW × HW)
        可变形注意力：对每个查询，只采样K个关键位置 -> O(HW × K)

    论文参考：Deformable DETR, ICCV 2021
    """

    def __init__(self, embed_dim=256, num_heads=8, num_levels=4, num_points=4,):
        """
        Args:
            embed_dim: 查询/值的特征维度
            num_heads: 注意力头数量
            num_levels: 特征层级数（多尺度）
            num_points: 每个头采样的点数
        """
        super(MSDeformableAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.num_points = num_points
        # 总采样点数 = num_heads × num_levels × num_points
        self.total_points = num_heads * num_levels * num_points

        # 每个头的维度
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == self.embed_dim, "embed_dim must be divisible by num_heads"

        # 采样偏移量预测网络：Q -> 预测每个采样点的2D偏移
        self.sampling_offsets = nn.Linear(embed_dim, self.total_points * 2,)
        # 注意力权重预测网络：Q -> 预测每个采样点的注意力权重
        self.attention_weights = nn.Linear(embed_dim, self.total_points)
        # 值投影：输入 -> 多头值
        self.value_proj = nn.Linear(embed_dim, embed_dim)
        # 输出投影：多头注意力输出 -> 最终输出
        self.output_proj = nn.Linear(embed_dim, embed_dim)

        # 可变形注意力的核心计算函数
        self.ms_deformable_attn_core = deformable_attention_core_func

        self._reset_parameters()


    def _reset_parameters(self):
        """
        初始化参数

        采样偏移量使用特定的初始化方式，使每个头关注不同尺度的位置
        """
        # 初始化采样偏移量为0
        init.constant_(self.sampling_offsets.weight, 0)

        # 初始化采样偏移量偏置
        # 为每个头生成不同方向的初始偏移（形成圆形分布）
        thetas = torch.arange(self.num_heads, dtype=torch.float32) * (2.0 * math.pi / self.num_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)  # [num_heads, 2]
        # 归一化到[-1, 1]范围
        grid_init = grid_init / grid_init.abs().max(-1, keepdim=True).values
        # 扩展为[num_heads, num_levels, num_points, 2]
        grid_init = grid_init.reshape(self.num_heads, 1, 1, 2).tile([1, self.num_levels, self.num_points, 1])
        # 缩放因子，使不同层的采样点有不同的初始尺度
        scaling = torch.arange(1, self.num_points + 1, dtype=torch.float32).reshape(1, 1, -1, 1)
        grid_init *= scaling
        self.sampling_offsets.bias.data[...] = grid_init.flatten()

        # 注意力权重初始化为0
        init.constant_(self.attention_weights.weight, 0)
        init.constant_(self.attention_weights.bias, 0)

        # 投影层使用Xavier初始化
        init.xavier_uniform_(self.value_proj.weight)
        init.constant_(self.value_proj.bias, 0)
        init.xavier_uniform_(self.output_proj.weight)
        init.constant_(self.output_proj.bias, 0)


    def forward(self,
                query,
                reference_points,
                value,
                value_spatial_shapes,
                value_mask=None):
        """
        多尺度可变形注意力前向传播

        Args:
            query: 查询特征 [bs, query_length, C]
            reference_points: 参考点坐标 [bs, query_length, n_levels, 2]，范围[0, 1]
                              2表示(x, y)归一化坐标
            value: 值特征 [bs, value_length, C]
            value_spatial_shapes: 各特征层的空间形状列表 [[H_0, W_0], [H_1, W_1], ...]
            value_mask: 值特征的有效性掩码 [bs, value_length]，True表示有效

        Returns:
            output: 注意力输出 [bs, query_length, C]
        """
        bs, Len_q = query.shape[:2]
        Len_v = value.shape[1]

        # ============ 1. 值投影 ============
        value = self.value_proj(value)
        if value_mask is not None:
            # 无效位置（padding）置零
            value_mask = value_mask.astype(value.dtype).unsqueeze(-1)
            value *= value_mask
        # 重塑为多头形式 [bs, Len_v, num_heads, head_dim]
        value = value.reshape(bs, Len_v, self.num_heads, self.head_dim)

        # ============ 2. 采样偏移量和注意力权重预测 ============
        # 预测采样偏移：[bs, Len_q, num_heads, num_levels, num_points, 2]
        sampling_offsets = self.sampling_offsets(query).reshape(
            bs, Len_q, self.num_heads, self.num_levels, self.num_points, 2)
        # 预测注意力权重：[bs, Len_q, num_heads, num_levels, num_points]
        attention_weights = self.attention_weights(query).reshape(
            bs, Len_q, self.num_heads, self.num_levels * self.num_points)
        # Softmax归一化
        attention_weights = F.softmax(attention_weights, dim=-1).reshape(
            bs, Len_q, self.num_heads, self.num_levels, self.num_points)

        # ============ 3. 计算采样位置 ============
        if reference_points.shape[-1] == 2:
            # 使用归一化坐标：[0, 1] -> 实际像素位置
            offset_normalizer = torch.tensor(value_spatial_shapes)
            # 翻转并reshape为 [1, 1, 1, n_levels, 1, 2]
            offset_normalizer = offset_normalizer.flip([1]).reshape(
                1, 1, 1, self.num_levels, 1, 2)
            # 采样位置 = 参考点 + 偏移量 / 归一化因子
            sampling_locations = reference_points.reshape(
                bs, Len_q, 1, self.num_levels, 1, 2
            ) + sampling_offsets / offset_normalizer
        elif reference_points.shape[-1] == 4:
            # 使用边界框格式：[x_center, y_center, width, height]
            # 偏移量相对于边界框大小的比例
            sampling_locations = (
                reference_points[:, :, None, :, None, :2] +
                sampling_offsets / self.num_points * reference_points[:, :, None, :, None, 2:] * 0.5)
        else:
            raise ValueError(
                "Last dim of reference_points must be 2 or 4, but get {} instead.".
                format(reference_points.shape[-1]))

        # ============ 4. 可变形注意力核心计算 ============
        output = self.ms_deformable_attn_core(value, value_spatial_shapes, sampling_locations, attention_weights)

        # ============ 5. 输出投影 ============
        output = self.output_proj(output)

        return output


class TransformerDecoderLayer(nn.Module):
    """
    Transformer解码器层

    包含三个子模块：
    1. 自注意力 (Self-Attention)：查询之间的交互
    2. 交叉注意力 (Cross-Attention)：查询与编码器输出的交互
    3. 前馈网络 (FFN)：进一步的特征变换
    """

    def __init__(self,
                 d_model=256,
                 n_head=8,
                 dim_feedforward=1024,
                 dropout=0.,
                 activation="relu",
                 n_levels=4,
                 n_points=4,):
        """
        Args:
            d_model: 模型维度
            n_head: 注意力头数量
            dim_feedforward: FFN中间层维度
            dropout: Dropout比例
            activation: FFN激活函数
            n_levels: 特征层级数（用于可变形注意力）
            n_points: 每头采样点数
        """
        super(TransformerDecoderLayer, self).__init__()

        # ============ 1. 自注意力 ============
        self.self_attn = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # ============ 2. 交叉注意力（可变形） ============
        self.cross_attn = MSDeformableAttention(d_model, n_head, n_levels, n_points)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

        # ============ 3. 前馈网络 ============
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.activation = getattr(F, activation)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)


    def with_pos_embed(self, tensor, pos):
        """
        添加位置编码
        """
        return tensor if pos is None else tensor + pos


    def forward_ffn(self, tgt):
        """
        前馈网络前向传播
        """
        return self.linear2(self.dropout3(self.activation(self.linear1(tgt))))


    def forward(self,
                tgt,
                reference_points,
                memory,
                memory_spatial_shapes,
                memory_level_start_index,
                attn_mask=None,
                memory_mask=None,
                query_pos_embed=None):
        """
        解码器层前向传播

        Args:
            tgt: 目标查询特征 [bs, num_queries, d_model]
            reference_points: 参考点坐标 [bs, num_queries, n_levels, 2]
            memory: 编码器输出 [bs, memory_length, d_model]
            memory_spatial_shapes: 编码器特征的空间形状
            memory_level_start_index: 各层在memory中的起始索引
            attn_mask: 自注意力掩码
            memory_mask: 交叉注意力掩码
            query_pos_embed: 查询的位置编码

        Returns:
            tgt: 更新后的查询特征
        """
        # ============ 1. 自注意力 ============
        q = k = self.with_pos_embed(tgt, query_pos_embed)
        tgt2, _ = self.self_attn(q, k, value=tgt, attn_mask=attn_mask)
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)

        # ============ 2. 交叉注意力（可变形） ============
        tgt2 = self.cross_attn(
            self.with_pos_embed(tgt, query_pos_embed),
            reference_points,
            memory,
            memory_spatial_shapes,
            memory_mask)
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)

        # ============ 3. 前馈网络 ============
        tgt2 = self.forward_ffn(tgt)
        tgt = tgt + self.dropout4(tgt2)
        tgt = self.norm3(tgt.clamp(min=-65504, max=65504))  # 防止数值溢出

        return tgt


class TransformerDecoder(nn.Module):
    """
    Transformer解码器

    由多个解码器层组成，逐步优化目标查询的预测。
    支持辅助损失（每层输出都有损失）和动态参考点更新。
    """

    def __init__(self, hidden_dim, decoder_layer, num_layers, eval_idx=-1):
        """
        Args:
            hidden_dim: 模型维度
            decoder_layer: 解码器层实例
            num_layers: 解码器层数
            eval_idx: 推理时使用的层索引，-1表示使用最后一层
        """
        super(TransformerDecoder, self).__init__()
        # 深拷贝多个解码器层
        self.layers = nn.ModuleList([copy.deepcopy(decoder_layer) for _ in range(num_layers)])
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        # 推理时只输出指定层的预测
        self.eval_idx = eval_idx if eval_idx >= 0 else num_layers + eval_idx


    def forward(self,
                tgt,
                ref_points_unact,
                memory,
                memory_spatial_shapes,
                memory_level_start_index,
                bbox_head,
                score_head,
                query_pos_head,
                attn_mask=None,
                memory_mask=None):
        """
        解码器前向传播

        Args:
            tgt: 初始查询嵌入 [bs, num_queries, hidden_dim]
            ref_points_unact: 初始参考点（未激活）[bs, num_queries, 4]
            memory: 编码器输出特征 [bs, memory_length, hidden_dim]
            memory_spatial_shapes: 编码器特征的空间形状
            memory_level_start_index: 编码器各层的起始索引
            bbox_head: 边界框预测头列表
            score_head: 类别分数预测头列表
            query_pos_head: 查询位置编码头
            attn_mask: 自注意力掩码
            memory_mask: 交叉注意力掩码

        Returns:
            out_bboxes: 堆叠的边界框预测 [num_layers, bs, num_queries, 4]
            out_logits: 堆叠的类别预测 [num_layers, bs, num_queries, num_classes]
        """
        output = tgt
        dec_out_bboxes = []
        dec_out_logits = []
        # 将参考点从sigmoid空间分离出来（用于残差连接）
        ref_points_detach = F.sigmoid(ref_points_unact)

        for i, layer in enumerate(self.layers):
            # 为当前层准备参考点输入
            ref_points_input = ref_points_detach.unsqueeze(2)  # [bs, num_queries, 1, 4]
            # 从参考点生成位置编码
            query_pos_embed = query_pos_head(ref_points_detach)

            # 解码器层前向
            output = layer(output, ref_points_input, memory,
                           memory_spatial_shapes, memory_level_start_index,
                           attn_mask, memory_mask, query_pos_embed)

            # ============ 边界框预测 ============
            # 使用隐式边界框预测：直接预测相对参考点的偏移
            inter_ref_bbox = F.sigmoid(bbox_head[i](output) + inverse_sigmoid(ref_points_detach))

            # ============ 收集输出 ============
            if self.training:
                # 训练时：保存所有层的输出
                dec_out_logits.append(score_head[i](output))
                if i == 0:
                    # 第一层直接使用预测的参考点
                    dec_out_bboxes.append(inter_ref_bbox)
                else:
                    # 后续层使用基于上一参考点的残差预测
                    dec_out_bboxes.append(F.sigmoid(bbox_head[i](output) + inverse_sigmoid(ref_points)))
            elif i == self.eval_idx:
                # 推理时：只保存指定层的输出
                dec_out_logits.append(score_head[i](output))
                dec_out_bboxes.append(inter_ref_bbox)
                break

            # 更新参考点用于下一层
            ref_points = inter_ref_bbox
            # 训练时分离梯度，避免层级间过度耦合
            ref_points_detach = inter_ref_bbox.detach() if self.training else inter_ref_bbox

        # 堆叠所有层的输出
        return torch.stack(dec_out_bboxes), torch.stack(dec_out_logits)


@register
class RTDETRTransformer(nn.Module):
    """
    RT-DETR Transformer解码器

    完整的解码器模块，包含：
    1. 编码器输入准备
    2. 查询选择机制
    3. 解码器层堆叠
    4. 预测头

    支持的功能：
    - 对比去噪训练 (Contrastive Denoising)
    - 两阶段查询选择 (Two-stage Query Selection)
    - 辅助损失
    """

    # 共享参数：num_classes会在所有实例间共享
    __share__ = ['num_classes']

    def __init__(self,
                 num_classes=80,
                 hidden_dim=256,
                 num_queries=300,
                 position_embed_type='sine',
                 feat_channels=[512, 1024, 2048],
                 feat_strides=[8, 16, 32],
                 num_levels=3,
                 num_decoder_points=4,
                 nhead=8,
                 num_decoder_layers=6,
                 dim_feedforward=1024,
                 dropout=0.,
                 activation="relu",
                 num_denoising=100,
                 label_noise_ratio=0.5,
                 box_noise_scale=1.0,
                 learnt_init_query=False,
                 eval_spatial_size=None,
                 eval_idx=-1,
                 eps=1e-2,
                 aux_loss=True):
        """
        Args:
            num_classes: 目标类别数（不含背景）
            hidden_dim: 模型内部特征维度
            num_queries: 查询数量（也是最大检测数量）
            position_embed_type: 位置编码类型 ('sine' 或 'learned')
            feat_channels: 骨干网络各层通道数列表
            feat_strides: 骨干网络各层下采样倍数
            num_levels: 特征层级数
            num_decoder_points: 可变形注意力每头采样点数
            nhead: 注意力头数
            num_decoder_layers: 解码器层数
            dim_feedforward: FFN中间层维度
            dropout: Dropout比例
            activation: 激活函数
            num_denoising: 对比去噪的样本数
            label_noise_ratio: 标签噪声比例
            box_noise_scale: 边界框噪声规模
            learnt_init_query: 是否使用可学习的初始查询
            eval_spatial_size: 推理时的图像尺寸
            eval_idx: 推理使用的解码器层索引
            eps: 数值稳定性参数
            aux_loss: 是否使用辅助损失
        """
        super(RTDETRTransformer, self).__init__()
        assert position_embed_type in ['sine', 'learned'], \
            f'ValueError: position_embed_type not supported {position_embed_type}!'
        assert len(feat_channels) <= num_levels
        assert len(feat_strides) == len(feat_channels)
        # 如果特征层级多于输入通道，补齐下采样倍数
        for _ in range(num_levels - len(feat_strides)):
            feat_strides.append(feat_strides[-1] * 2)

        self.hidden_dim = hidden_dim
        self.nhead = nhead
        self.feat_strides = feat_strides
        self.num_levels = num_levels
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.eps = eps
        self.num_decoder_layers = num_decoder_layers
        self.eval_spatial_size = eval_spatial_size
        self.aux_loss = aux_loss

        # ============ 1. 输入投影层 ============
        self._build_input_proj_layer(feat_channels)

        # ============ 2. 解码器层 ============
        decoder_layer = TransformerDecoderLayer(
            hidden_dim, nhead, dim_feedforward, dropout, activation, num_levels, num_decoder_points)
        self.decoder = TransformerDecoder(hidden_dim, decoder_layer, num_decoder_layers, eval_idx)

        # ============ 3. 对比去噪配置 ============
        self.num_denoising = num_denoising
        self.label_noise_ratio = label_noise_ratio
        self.box_noise_scale = box_noise_scale
        if num_denoising > 0:
            # 去噪嵌入层：额外的一个类别用于padding
            self.denoising_class_embed = nn.Embedding(num_classes+1, hidden_dim, padding_idx=num_classes)

        # ============ 4. 查询嵌入 ============
        self.learnt_init_query = learnt_init_query
        if learnt_init_query:
            # 可学习的固定查询
            self.tgt_embed = nn.Embedding(num_queries, hidden_dim)
        # 从参考点坐标生成位置编码
        self.query_pos_head = MLP(4, 2 * hidden_dim, hidden_dim, num_layers=2)

        # ============ 5. 编码器输出处理 ============
        self.enc_output = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim,)
        )
        # 编码器预测头（用于查询选择）
        self.enc_score_head = nn.Linear(hidden_dim, num_classes)
        self.enc_bbox_head = MLP(hidden_dim, hidden_dim, 4, num_layers=3)

        # ============ 6. 解码器预测头 ============
        self.dec_score_head = nn.ModuleList([
            nn.Linear(hidden_dim, num_classes)
            for _ in range(num_decoder_layers)
        ])
        self.dec_bbox_head = nn.ModuleList([
            MLP(hidden_dim, hidden_dim, 4, num_layers=3)
            for _ in range(num_decoder_layers)
        ])

        # ============ 7. 推理模式预计算 ============
        if self.eval_spatial_size:
            self.anchors, self.valid_mask = self._generate_anchors()

        self._reset_parameters()


    def _reset_parameters(self):
        """
        初始化预测头的偏置

        使用高正样本概率初始化偏置，使模型开始时倾向于预测正样本
        """
        bias = bias_init_with_prob(0.01)

        # 编码器输出头初始化
        init.constant_(self.enc_score_head.bias, bias)
        init.constant_(self.enc_bbox_head.layers[-1].weight, 0)
        init.constant_(self.enc_bbox_head.layers[-1].bias, 0)

        # 解码器输出头初始化
        for cls_, reg_ in zip(self.dec_score_head, self.dec_bbox_head):
            init.constant_(cls_.bias, bias)
            init.constant_(reg_.layers[-1].weight, 0)
            init.constant_(reg_.layers[-1].bias, 0)

        # 其他层初始化
        init.xavier_uniform_(self.enc_output[0].weight)
        if self.learnt_init_query:
            init.xavier_uniform_(self.tgt_embed.weight)
        init.xavier_uniform_(self.query_pos_head.layers[0].weight)
        init.xavier_uniform_(self.query_pos_head.layers[1].weight)


    def _build_input_proj_layer(self, feat_channels):
        """
        构建输入投影层

        将骨干网络输出的不同通道数统一到hidden_dim
        """
        self.input_proj = nn.ModuleList()
        for in_channels in feat_channels:
            self.input_proj.append(
                nn.Sequential(OrderedDict([
                    ('conv', nn.Conv2d(in_channels, self.hidden_dim, 1, bias=False)),
                    ('norm', nn.BatchNorm2d(self.hidden_dim,))])
                )
            )

        # 如果特征层级多于骨干网络输出，补齐额外的投影层（使用3x3卷积下采样）
        in_channels = feat_channels[-1]
        for _ in range(self.num_levels - len(feat_channels)):
            self.input_proj.append(
                nn.Sequential(OrderedDict([
                    ('conv', nn.Conv2d(in_channels, self.hidden_dim, 3, 2, padding=1, bias=False)),
                    ('norm', nn.BatchNorm2d(self.hidden_dim))])
                )
            )
            in_channels = self.hidden_dim


    def _get_encoder_input(self, feats):
        """
        准备编码器输入

        将多尺度特征图展平并拼接为序列格式

        Args:
            feats: 多尺度特征列表

        Returns:
            feat_flatten: 展平拼接后的特征 [b, total_len, c]
            spatial_shapes: 各特征层的空间形状 [[h, w], ...]
            level_start_index: 各特征层在序列中的起始索引
        """
        # 投影所有特征到统一通道维度
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]

        # 如果特征层级不够，补齐
        if self.num_levels > len(proj_feats):
            len_srcs = len(proj_feats)
            for i in range(len_srcs, self.num_levels):
                if i == len_srcs:
                    proj_feats.append(self.input_proj[i](feats[-1]))
                else:
                    proj_feats.append(self.input_proj[i](proj_feats[-1]))

        # ============ 展平为序列 ============
        feat_flatten = []
        spatial_shapes = []
        level_start_index = [0, ]
        for i, feat in enumerate(proj_feats):
            _, _, h, w = feat.shape
            # [b, c, h, w] -> [b, h*w, c]
            feat_flatten.append(feat.flatten(2).permute(0, 2, 1))
            spatial_shapes.append([h, w])
            # 累计索引
            level_start_index.append(h * w + level_start_index[-1])

        # 拼接所有层的特征
        feat_flatten = torch.concat(feat_flatten, 1)
        level_start_index.pop()  # 移除最后一个（哨兵值）
        return (feat_flatten, spatial_shapes, level_start_index)


    def _generate_anchors(self,
                          spatial_shapes=None,
                          grid_size=0.05,
                          dtype=torch.float32,
                          device='cpu'):
        """
        生成锚框（用于初始化参考点）

        Args:
            spatial_shapes: 各特征层的空间形状
            grid_size: 锚框相对尺寸
            dtype: 数据类型
            device: 设备

        Returns:
            anchors: 锚框坐标（log空间，用于未激活的参考点）
            valid_mask: 有效掩码
        """
        if spatial_shapes is None:
            spatial_shapes = [[int(self.eval_spatial_size[0] / s), int(self.eval_spatial_size[1] / s)]
                for s in self.feat_strides
            ]

        anchors = []
        for lvl, (h, w) in enumerate(spatial_shapes):
            # 生成网格坐标
            grid_y, grid_x = torch.meshgrid(
                torch.arange(end=h, dtype=dtype),
                torch.arange(end=w, dtype=dtype), indexing='ij')
            grid_xy = torch.stack([grid_x, grid_y], -1)  # [h, w, 2]

            # 归一化到[0, 1]
            valid_WH = torch.tensor([w, h]).to(dtype)
            grid_xy = (grid_xy.unsqueeze(0) + 0.5) / valid_WH

            # 生成锚框尺寸（多层不同尺度）
            wh = torch.ones_like(grid_xy) * grid_size * (2.0 ** lvl)
            anchors.append(torch.concat([grid_xy, wh], -1).reshape(-1, h * w, 4))

        anchors = torch.concat(anchors, 1).to(device)
        # 生成有效掩码：所有坐标在(eps, 1-eps)范围内为有效
        valid_mask = ((anchors > self.eps) * (anchors < 1 - self.eps)).all(-1, keepdim=True)
        # 转换到log空间用于存储
        anchors = torch.log(anchors / (1 - anchors))
        # 无效位置填充-inf
        anchors = torch.where(valid_mask, anchors, torch.inf)

        return anchors, valid_mask


    def _get_decoder_input(self,
                           memory,
                           spatial_shapes,
                           denoising_class=None,
                           denoising_bbox_unact=None):
        """
        准备解码器输入

        包含两阶段查询选择机制：
        1. 从编码器输出中选择top-k个高质量查询
        2. 结合去噪查询（如启用）

        Args:
            memory: 编码器输出 [bs, memory_len, hidden_dim]
            spatial_shapes: 空间形状
            denoising_class: 去噪类别嵌入
            denoising_bbox_unact: 去噪边界框

        Returns:
            target: 解码器输入查询
            init_ref_points: 初始参考点
            enc_topk_bboxes: 编码器选中的边界框预测
            enc_topk_logits: 编码器选中的类别预测
        """
        bs, _, _ = memory.shape

        # ============ 1. 生成/获取锚框 ============
        if self.training or self.eval_spatial_size is None:
            anchors, valid_mask = self._generate_anchors(spatial_shapes, device=memory.device)
        else:
            anchors, valid_mask = self.anchors.to(memory.device), self.valid_mask.to(memory.device)

        # 使用valid_mask遮盖无效位置
        memory = valid_mask.to(memory.dtype) * memory

        # ============ 2. 编码器输出处理 ============
        output_memory = self.enc_output(memory)
        # 编码器类别预测
        enc_outputs_class = self.enc_score_head(output_memory)
        # 编码器边界框预测 + 锚框
        enc_outputs_coord_unact = self.enc_bbox_head(output_memory) + anchors

        # ============ 3. 选择Top-k查询 ============
        # 根据类别分数选择top-k个查询
        _, topk_ind = torch.topk(enc_outputs_class.max(-1).values, self.num_queries, dim=1)

        # 获取选中查询的参考点
        reference_points_unact = enc_outputs_coord_unact.gather(
            dim=1, index=topk_ind.unsqueeze(-1).repeat(1, 1, enc_outputs_coord_unact.shape[-1]))

        # 获取选中查询的边界框预测
        enc_topk_bboxes = F.sigmoid(reference_points_unact)

        # 如果有去噪查询，拼接在前面
        if denoising_bbox_unact is not None:
            reference_points_unact = torch.concat(
                [denoising_bbox_unact, reference_points_unact], 1)

        # 获取选中查询的类别预测
        enc_topk_logits = enc_outputs_class.gather(
            dim=1, index=topk_ind.unsqueeze(-1).repeat(1, 1, enc_outputs_class.shape[-1]))

        # ============ 4. 准备解码器查询特征 ============
        if self.learnt_init_query:
            # 可学习查询：直接使用可学习的嵌入
            target = self.tgt_embed.weight.unsqueeze(0).tile([bs, 1, 1])
        else:
            # 从编码器输出收集查询特征
            target = output_memory.gather(
                dim=1, index=topk_ind.unsqueeze(-1).repeat(1, 1, output_memory.shape[-1]))
            target = target.detach()  # 分离梯度

        # 如果有去噪查询，拼接在前面
        if denoising_class is not None:
            target = torch.concat([denoising_class, target], 1)

        return target, reference_points_unact.detach(), enc_topk_bboxes, enc_topk_logits


    def forward(self, feats, targets=None):
        """
        完整的前向传播

        Args:
            feats: 骨干网络输出的多尺度特征列表
            targets: 真实标签（训练时使用）

        Returns:
            out: 包含预测结果的字典
        """
        # ============ 1. 编码器输入准备 ============
        (memory, spatial_shapes, level_start_index) = self._get_encoder_input(feats)

        # ============ 2. 对比去噪（如启用） ============
        if self.training and self.num_denoising > 0:
            denoising_class, denoising_bbox_unact, attn_mask, dn_meta = \
                get_contrastive_denoising_training_group(targets,
                    self.num_classes,
                    self.num_queries,
                    self.denoising_class_embed,
                    num_denoising=self.num_denoising,
                    label_noise_ratio=self.label_noise_ratio,
                    box_noise_scale=self.box_noise_scale)
        else:
            denoising_class, denoising_bbox_unact, attn_mask, dn_meta = None, None, None, None

        # ============ 3. 解码器输入准备 ============
        target, init_ref_points_unact, enc_topk_bboxes, enc_topk_logits = \
            self._get_decoder_input(memory, spatial_shapes, denoising_class, denoising_bbox_unact)

        # ============ 4. 解码器前向 ============
        out_bboxes, out_logits = self.decoder(
            target,
            init_ref_points_unact,
            memory,
            spatial_shapes,
            level_start_index,
            self.dec_bbox_head,
            self.dec_score_head,
            self.query_pos_head,
            attn_mask=attn_mask)

        # ============ 5. 分割去噪输出 ============
        if self.training and dn_meta is not None:
            dn_out_bboxes, out_bboxes = torch.split(out_bboxes, dn_meta['dn_num_split'], dim=2)
            dn_out_logits, out_logits = torch.split(out_logits, dn_meta['dn_num_split'], dim=2)

        # ============ 6. 组织输出 ============
        out = {'pred_logits': out_logits[-1], 'pred_boxes': out_bboxes[-1]}

        # ============ 7. 辅助损失 ============
        if self.training and self.aux_loss:
            # 解码器中间层的辅助损失
            out['aux_outputs'] = self._set_aux_loss(out_logits[:-1], out_bboxes[:-1])
            # 编码器输出的辅助损失
            out['aux_outputs'].extend(self._set_aux_loss([enc_topk_logits], [enc_topk_bboxes]))

            # 去噪辅助损失
            if self.training and dn_meta is not None:
                out['dn_aux_outputs'] = self._set_aux_loss(dn_out_logits, dn_out_bboxes)
                out['dn_meta'] = dn_meta

        return out


    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord):
        """
        生成辅助损失格式

        这是为了处理torchscript无法处理异构字典的问题
        """
        return [{'pred_logits': a, 'pred_boxes': b}
                for a, b in zip(outputs_class, outputs_coord)]
