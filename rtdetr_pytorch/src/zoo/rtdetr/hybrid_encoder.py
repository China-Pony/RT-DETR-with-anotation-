"""
混合编码器模块 (Hybrid Encoder)

混合编码器是RT-DETR的核心创新之一，结合了CNN的局部特征提取能力和Transformer的全局建模能力。

核心架构：
    1. 输入投影层：将骨干网络输出的多尺度特征统一通道维度
    2. Transformer编码器：对高层语义特征进行全局建模
    3. FPN (Feature Pyramid Network)：自顶向下融合多尺度特征
    4. PAN (Path Aggregation Network)：自底向上进一步增强特征

设计思想：
    - CNN负责高效的局部特征提取
    - Transformer负责捕获全局依赖关系
    - FPN+PAN提供多尺度特征融合

作者: lyuwenyu
"""

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import get_activation

from src.core import register


__all__ = ['HybridEncoder']


class ConvNormLayer(nn.Module):
    """
    基础卷积归一化层

    标准的 Conv2d + BatchNorm2d + Activation 组合，
    提供卷积、归一化和激活函数的完整处理流程。

    Attributes:
        conv: 卷积层
        norm: 批归一化层
        act: 激活函数
    """

    def __init__(self, ch_in, ch_out, kernel_size, stride, padding=None, bias=False, act=None):
        """
        Args:
            ch_in: 输入通道数
            ch_out: 输出通道数
            kernel_size: 卷积核大小
            stride: 卷积步长
            padding: 填充大小，默认为(kernel_size-1)//2
            bias: 是否使用偏置
            act: 激活函数类型，如'relu', 'silu', 'gelu'等
        """
        super().__init__()
        # 卷积层：bias=False因为后面有BatchNorm
        self.conv = nn.Conv2d(
            ch_in,
            ch_out,
            kernel_size,
            stride,
            padding=(kernel_size-1)//2 if padding is None else padding,
            bias=bias)
        # 批归一化：加速训练、提高稳定性
        self.norm = nn.BatchNorm2d(ch_out)
        # 激活函数：如果未指定则使用恒等映射
        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(self, x):
        """前向传播：卷积 -> 归一化 -> 激活"""
        return self.act(self.norm(self.conv(x)))


class RepVggBlock(nn.Module):
    """
    RepVGG可重参数化块

    RepVGG是一种推理时可以将多条分支合并为单条卷积的技术。
    训练时使用两条分支（3x3和1x1卷积），推理时融合为单条3x3卷积。
    这种设计兼顾了训练时的性能和推理时的速度。

    训练模式：
        output = act(conv3x3(x) + conv1x1(x) + bias)
    推理模式：
        output = act(conv3x3_fused(x))

    参考: RepVGG: Making VGG-style ConvNets Great Again
    """

    def __init__(self, ch_in, ch_out, act='relu'):
        """
        Args:
            ch_in: 输入通道数
            ch_out: 输出通道数
            act: 激活函数类型
        """
        super().__init__()
        self.ch_in = ch_in
        self.ch_out = ch_out
        # 分支1: 3x3卷积 + 归一化
        self.conv1 = ConvNormLayer(ch_in, ch_out, 3, 1, padding=1, act=None)
        # 分支2: 1x1卷积 + 归一化
        self.conv2 = ConvNormLayer(ch_in, ch_out, 1, 1, padding=0, act=None)
        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(self, x):
        """
        前向传播

        训练模式：使用两条分支的输出相加
        推理模式：使用融合后的单一卷积
        """
        if hasattr(self, 'conv'):
            # 推理模式：使用已融合的卷积
            y = self.conv(x)
        else:
            # 训练模式：两条分支相加
            y = self.conv1(x) + self.conv2(x)

        return self.act(y)

    def convert_to_deploy(self):
        """
        将训练模式转换为部署模式

        核心思想：将BatchNorm融入卷积，得到等效的单个卷积层
        数学推导：
            conv(x) = W * x + b
            bn(conv(x)) = (W*x + b - mean) / std * gamma + beta
                      = (W / std*gamma) * x + (b - mean) / std * gamma + beta
        融合后只需一次卷积操作，大幅提升推理速度
        """
        if not hasattr(self, 'conv'):
            self.conv = nn.Conv2d(self.ch_in, self.ch_out, 3, 1, padding=1)

        # 获取等效的卷积核和偏置
        kernel, bias = self.get_equivalent_kernel_bias()
        self.conv.weight.data = kernel
        self.conv.bias.data = bias

    def get_equivalent_kernel_bias(self):
        """
        计算融合BatchNorm后的等效卷积核和偏置

        Returns:
            kernel: 融合后的3x3卷积核
            bias: 融合后的偏置
        """
        # 提取分支1的等效卷积核和偏置（3x3分支）
        kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
        # 提取分支2的等效卷积核和偏置（1x1分支）
        kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)

        # 将1x1卷积填充为3x3（等价变换）
        kernel3x3 = kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1)

        return kernel3x3, bias3x3 + bias1x1

    def _pad_1x1_to_3x3_tensor(self, kernel1x1):
        """
        将1x1卷积核填充为3x3（等价变换）

        1x1卷积核只能影响单个像素，填充后可以影响邻近像素，
        使得两条分支的感知域相同。
        """
        if kernel1x1 is None:
            return 0
        else:
            # 在四周各填充1像素：1x1 -> 3x3
            return F.pad(kernel1x1, [1, 1, 1, 1])

    def _fuse_bn_tensor(self, branch: ConvNormLayer):
        """
        将BatchNorm融入卷积层，计算等效的卷积核和偏置

        数学推导：
            y = bn(x) = (x - mean) / sqrt(var + eps) * gamma + beta
            设 std = sqrt(var + eps)
            则 y = (1/std) * gamma * x + (beta - mean * gamma / std)
            因此等效卷积核 = gamma / std，等效偏置 = beta - mean * gamma / std
        """
        if branch is None:
            return 0, 0

        # 提取卷积核权重
        kernel = branch.conv.weight
        # 提取BatchNorm的统计量
        running_mean = branch.norm.running_mean
        running_var = branch.norm.running_var
        gamma = branch.norm.weight
        beta = branch.norm.bias
        eps = branch.norm.eps

        # 计算标准差
        std = (running_var + eps).sqrt()
        # 计算缩放因子 t = gamma / std
        t = (gamma / std).reshape(-1, 1, 1, 1)

        # 等效卷积核 = 原始卷积核 * 缩放因子
        # 等效偏置 = beta - mean * gamma / std
        return kernel * t, beta - running_mean * gamma / std


class CSPRepLayer(nn.Module):
    """
    CSP (Cross Stage Partial) RepLayer

    结合了CSPNet和RepVGG的思想：
    1. 将特征分为两部分：一部分通过多个RepVGG块，另一部分直接传递
    2. 最后在通道维度拼接两部分特征

    这种设计可以：
    - 减少计算量（CSPNet的优势）
    - 增强特征表示能力（RepVGG的优势）

    参考: CSPNet: A New Backbone that can Enhance Learning Capability of CNN
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 num_blocks=3,
                 expansion=1.0,
                 bias=None,
                 act="silu"):
        """
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            num_blocks: RepVGG块的数量
            expansion: 中间层通道数的扩张比例
            bias: 是否使用偏置
            act: 激活函数类型
        """
        super(CSPRepLayer, self).__init__()
        # 中间层通道数 = 输出通道数 * 扩张比例
        hidden_channels = int(out_channels * expansion)

        # 分支1: 1x1卷积压缩通道 -> 多个RepVGG块 -> 特征提取
        self.conv1 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
        self.bottlenecks = nn.Sequential(*[
            RepVggBlock(hidden_channels, hidden_channels, act=act) for _ in range(num_blocks)
        ])

        # 分支2: 1x1卷积直接传递（残差路径）
        self.conv2 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)

        # 如果中间通道数不等于输出通道数，用1x1卷积调整
        if hidden_channels != out_channels:
            self.conv3 = ConvNormLayer(hidden_channels, out_channels, 1, 1, bias=bias, act=act)
        else:
            self.conv3 = nn.Identity()

    def forward(self, x):
        """
        前向传播

        特征流：
        x -> conv1 -> bottlenecks -> (特征1)
        x -> conv2 -> (特征2)
        特征1 + 特征2 -> conv3 -> 输出
        """
        x_1 = self.conv1(x)           # 分支1处理
        x_1 = self.bottlenecks(x_1)   # 多个RepVGG块
        x_2 = self.conv2(x)           # 分支2直接传递
        # 通道维度拼接 + 通道调整
        return self.conv3(x_1 + x_2)


class TransformerEncoderLayer(nn.Module):
    """
    Transformer编码器层

    标准Transformer编码器层，包含：
    1. 多头自注意力机制 (Multi-Head Self-Attention)
    2. 前馈神经网络 (Feed-Forward Network)

    支持Pre-LN和Post-LN两种归一化方式。
    """

    def __init__(self,
                 d_model,
                 nhead,
                 dim_feedforward=2048,
                 dropout=0.1,
                 activation="relu",
                 normalize_before=False):
        """
        Args:
            d_model: 模型维度（特征通道数）
            nhead: 注意力头数量
            dim_feedforward: 前馈网络中间层维度
            dropout: Dropout比例
            activation: 前馈网络激活函数
            normalize_before: 是否使用Pre-LN（True=Pre-LN, False=Post-LN）
        """
        super().__init__()
        self.normalize_before = normalize_before

        # 多头自注意力机制
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout, batch_first=True)

        # 前馈网络（FFN）
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        # 归一化层
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = get_activation(activation)

    @staticmethod
    def with_pos_embed(tensor, pos_embed):
        """
        添加位置编码

        Args:
            tensor: 输入张量
            pos_embed: 位置编码

        Returns:
            添加位置编码后的张量
        """
        return tensor if pos_embed is None else tensor + pos_embed

    def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
        """
        前向传播

        Pre-LN vs Post-LN:
            Pre-LN: LayerNorm在残差之前，更稳定
            Post-LN: LayerNorm在残差之后，效果可能更好但训练不稳定
        """
        residual = src

        if self.normalize_before:
            # Pre-LN: 先归一化
            src = self.norm1(src)

        # 多头自注意力
        q = k = self.with_pos_embed(src, pos_embed)
        src, _ = self.self_attn(q, k, value=src, attn_mask=src_mask)

        # 残差连接
        src = residual + self.dropout1(src)
        if not self.normalize_before:
            # Post-LN: 后归一化
            src = self.norm1(src)

        # 前馈网络
        residual = src
        if self.normalize_before:
            src = self.norm2(src)
        src = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = residual + self.dropout2(src)
        if not self.normalize_before:
            src = self.norm2(src)

        return src


class TransformerEncoder(nn.Module):
    """
    Transformer编码器

    由多个TransformerEncoderLayer组成，对输入序列进行深层变换。
    """

    def __init__(self, encoder_layer, num_layers, norm=None):
        """
        Args:
            encoder_layer: 编码器层实例
            num_layers: 编码器层数量
            norm: 最后的归一化层
        """
        super(TransformerEncoder, self).__init__()
        # 深拷贝多个编码器层
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.norm = norm

    def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
        """
        逐层处理输入序列

        Args:
            src: 输入张量 [B, L, C]，B=batch, L=序列长度, C=维度
            src_mask: 注意力掩码
            pos_embed: 位置编码

        Returns:
            编码后的张量
        """
        output = src
        for layer in self.layers:
            output = layer(output, src_mask=src_mask, pos_embed=pos_embed)

        if self.norm is not None:
            output = self.norm(output)

        return output


@register
class HybridEncoder(nn.Module):
    """
    混合编码器 (Hybrid Encoder)

    RT-DETR的核心组件，结合CNN和Transformer的优势：

    架构流程：
    1. 输入投影：将不同尺度的骨干网络特征统一到hidden_dim维度
    2. Transformer编码器：对最深层的特征进行全局建模
    3. FPN：自顶向下融合多尺度特征
    4. PAN：自底向上进一步增强特征

    这种设计使得编码器能够：
    - 捕获局部细节特征（CNN）
    - 建模全局依赖关系（Transformer）
    - 融合多尺度信息（FPN+PAN）
    """

    def __init__(self,
                 in_channels=[512, 1024, 2048],
                 feat_strides=[8, 16, 32],
                 hidden_dim=256,
                 nhead=8,
                 dim_feedforward=1024,
                 dropout=0.0,
                 enc_act='gelu',
                 use_encoder_idx=[2],
                 num_encoder_layers=1,
                 pe_temperature=10000,
                 expansion=1.0,
                 depth_mult=1.0,
                 act='silu',
                 eval_spatial_size=None):
        """
        Args:
            in_channels: 骨干网络各输出层的通道数，如ResNet的[C3, C4, C5]
            feat_strides: 各输出层的下采样倍数，如[8, 16, 32]
            hidden_dim: 编码器内部统一通道维度
            nhead: 注意力头数量
            dim_feedforward: Transformer前馈网络维度
            dropout: Dropout比例
            enc_act: Transformer激活函数
            use_encoder_idx: 在哪些特征层级应用Transformer编码器
            num_encoder_layers: Transformer编码器层数
            pe_temperature: 位置编码的温度参数
            expansion: CSPRepLayer中间层扩张比例
            depth_mult: 深度乘子，用于调整模型规模
            act: 激活函数类型
            eval_spatial_size: 推理时的图像尺寸，用于预计算位置编码
        """
        super().__init__()
        self.in_channels = in_channels
        self.feat_strides = feat_strides
        self.hidden_dim = hidden_dim
        self.use_encoder_idx = use_encoder_idx
        self.num_encoder_layers = num_encoder_layers
        self.pe_temperature = pe_temperature
        self.eval_spatial_size = eval_spatial_size

        # 输出通道数和步长
        self.out_channels = [hidden_dim for _ in range(len(in_channels))]
        self.out_strides = feat_strides

        # ============ 1. 输入投影层 ============
        # 将骨干网络输出的不同通道数统一到hidden_dim
        self.input_proj = nn.ModuleList()
        for in_channel in in_channels:
            self.input_proj.append(
                nn.Sequential(
                    # 1x1卷积改变通道数
                    nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False),
                    # 批归一化
                    nn.BatchNorm2d(hidden_dim)
                )
            )

        # ============ 2. Transformer编码器 ============
        encoder_layer = TransformerEncoderLayer(
            hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=enc_act)

        # 为每个需要编码的层级创建一个编码器
        self.encoder = nn.ModuleList([
            TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers)
            for _ in range(len(use_encoder_idx))
        ])

        # ============ 3. FPN (自顶向下特征融合) ============
        self.lateral_convs = nn.ModuleList()  # 横向连接
        self.fpn_blocks = nn.ModuleList()      # 特征融合块
        for _ in range(len(in_channels) - 1, 0, -1):  # 从高层向低层
            # 1x1卷积调整高层特征通道
            self.lateral_convs.append(ConvNormLayer(hidden_dim, hidden_dim, 1, 1, act=act))
            # CSPRepLayer融合高层和低层特征
            self.fpn_blocks.append(
                CSPRepLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
            )

        # ============ 4. PAN (自底向上特征增强) ============
        self.downsample_convs = nn.ModuleList()  # 下采样
        self.pan_blocks = nn.ModuleList()         # 特征增强块
        for _ in range(len(in_channels) - 1):
            # 3x3卷积下采样（步长2）
            self.downsample_convs.append(
                ConvNormLayer(hidden_dim, hidden_dim, 3, 2, act=act)
            )
            # CSPRepLayer融合下采样后的低层特征和高层特征
            self.pan_blocks.append(
                CSPRepLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
            )

        self._reset_parameters()

    def _reset_parameters(self):
        """
        初始化参数

        如果是推理模式，预计算位置编码以加速推理
        """
        if self.eval_spatial_size:
            for idx in self.use_encoder_idx:
                stride = self.feat_strides[idx]
                # 生成2D正弦余弦位置编码
                pos_embed = self.build_2d_sincos_position_embedding(
                    self.eval_spatial_size[1] // stride, self.eval_spatial_size[0] // stride,
                    self.hidden_dim, self.pe_temperature)
                setattr(self, f'pos_embed{idx}', pos_embed)

    @staticmethod
    def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.):
        """
        生成2D正弦余弦位置编码

        2D位置编码分别对x和y坐标进行编码：
        PE(x, y) = [sin(x/10000^(0/d)), cos(x/10000^(0/d)), ..., sin(y/10000^(0/d)), cos(y/10000^(0/d))]

        这种位置编码：
        1. 可以表达任意位置的相对距离
        2. 对于平移和缩放具有一定的不变性

        Args:
            w: 宽度方向的网格数
            h: 高度方向的网格数
            embed_dim: 编码维度
            temperature: 温度参数，控制波长

        Returns:
            位置编码张量 [1, (w*h), embed_dim]
        """
        # 创建网格坐标
        grid_w = torch.arange(int(w), dtype=torch.float32)
        grid_h = torch.arange(int(h), dtype=torch.float32)
        grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')

        assert embed_dim % 4 == 0, \
            'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'

        # 位置编码的维度分配：x方向embed_dim/4，y方向embed_dim/4
        pos_dim = embed_dim // 4

        # 计算频率：1/temperature^(2i/d)
        omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
        omega = 1. / (temperature ** omega)

        # x方向的位置编码
        out_w = grid_w.flatten()[..., None] @ omega[None]
        # y方向的位置编码
        out_h = grid_h.flatten()[..., None] @ omega[None]

        # 拼接sin和cos：[sin, cos, sin, cos]
        return torch.concat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

    def forward(self, feats):
        """
        混合编码器前向传播

        Args:
            feats: 骨干网络输出的多尺度特征列表
                   [C3_feat, C4_feat, C5_feat]，分别对应stride [8, 16, 32]

        Returns:
            融合增强后的多尺度特征列表
        """
        assert len(feats) == len(self.in_channels)

        # ============ Step 1: 输入投影 ============
        # 将不同通道数的特征统一到hidden_dim
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]

        # ============ Step 2: Transformer编码器 ============
        if self.num_encoder_layers > 0:
            for i, enc_ind in enumerate(self.use_encoder_idx):
                h, w = proj_feats[enc_ind].shape[2:]

                # 将特征图展平为序列：[B, C, H, W] -> [B, H*W, C]
                src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)

                # 生成位置编码
                if self.training or self.eval_spatial_size is None:
                    # 训练模式：动态生成位置编码
                    pos_embed = self.build_2d_sincos_position_embedding(
                        w, h, self.hidden_dim, self.pe_temperature).to(src_flatten.device)
                else:
                    # 推理模式：使用预计算的位置编码
                    pos_embed = getattr(self, f'pos_embed{enc_ind}', None).to(src_flatten.device)

                # Transformer编码
                memory = self.encoder[i](src_flatten, pos_embed=pos_embed)

                # 将序列恢复为特征图形式：[B, H*W, C] -> [B, C, H, W]
                proj_feats[enc_ind] = memory.permute(0, 2, 1).reshape(
                    -1, self.hidden_dim, h, w).contiguous()

        # ============ Step 3: FPN自顶向下融合 ============
        # inner_outs存储融合过程中的中间结果
        inner_outs = [proj_feats[-1]]  # 从最高层特征开始

        # 从高层向低层融合
        for idx in range(len(self.in_channels) - 1, 0, -1):
            feat_high = inner_outs[0]  # 当前最高层特征
            feat_low = proj_feats[idx - 1]  # 下一层特征

            # 横向连接：调整高层特征通道
            feat_high = self.lateral_convs[len(self.in_channels) - 1 - idx](feat_high)
            inner_outs[0] = feat_high

            # 上采样高层特征（2倍）
            upsample_feat = F.interpolate(feat_high, scale_factor=2., mode='nearest')

            # 拼接上采样特征和同层特征，然后通过CSPRepLayer融合
            inner_out = self.fpn_blocks[len(self.in_channels)-1-idx](
                torch.concat([upsample_feat, feat_low], dim=1))

            # 插入到列表前端
            inner_outs.insert(0, inner_out)

        # ============ Step 4: PAN自底向上增强 ============
        outs = [inner_outs[0]]  # 从最底层输出开始

        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]   # 当前最底层特征
            feat_high = inner_outs[idx + 1]  # 上一层特征

            # 下采样当前特征（步长2）
            downsample_feat = self.downsample_convs[idx](feat_low)

            # 拼接下采样特征和高层特征，然后通过CSPRepLayer融合
            out = self.pan_blocks[idx](torch.concat([downsample_feat, feat_high], dim=1))
            outs.append(out)

        return outs
