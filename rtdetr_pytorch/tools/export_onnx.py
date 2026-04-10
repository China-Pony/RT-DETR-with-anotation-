"""
RT-DETR ONNX导出脚本

将训练好的RT-DETR模型导出为ONNX格式，用于跨平台部署。

ONNX (Open Neural Network Exchange) 是一种开放的模型交换格式：
    - 支持多种深度学习框架（PyTorch, TensorFlow, MXNet等）
    - 支持多种部署平台（CPU, GPU, 移动端, 嵌入式等）
    - 支持推理引擎：ONNX Runtime, TensorRT, OpenVINO等

导出流程：
    1. 加载PyTorch模型权重
    2. 转换为部署模式
    3. 定义推理模型（包含后处理）
    4. 执行ONNX导出
    5. 可选：模型检查和简化

使用方式：
    # 基础导出
    python tools/export_onnx.py -c configs/rtdetr_r50vd.yml -r checkpoint.pth -f model.onnx

    # 导出并检查模型
    python tools/export_onnx.py -c configs/rtdetr_r50vd.yml -r checkpoint.pth -f model.onnx --check

    # 导出并简化模型
    python tools/export_onnx.py -c configs/rtdetr_r50vd.yml -r checkpoint.pth -f model.onnx --simplify

作者: lyuwenyu
"""

import os
import sys

# 将项目根目录添加到Python路径
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import argparse
import numpy as np

from src.core import YAMLConfig

import torch
import torch.nn as nn


def main(args):
    """
    主导出函数

    ONNX导出流程：
        1. 加载配置和模型权重
        2. 转换为部署模式
        3. 包装为可直接导出的模型
        4. 执行ONNX导出
        5. 可选：模型检查和简化
    """
    # ============ 1. 加载配置和模型 ============
    cfg = YAMLConfig(args.config, resume=args.resume)

    if args.resume:
        # 加载checkpoint
        checkpoint = torch.load(args.resume, map_location='cpu')

        # 优先使用EMA权重（EMA通常有更好的性能）
        if 'ema' in checkpoint:
            state = checkpoint['ema']['module']
        else:
            state = checkpoint['model']
    else:
        raise AttributeError('only support resume to load model.state_dict by now.')

    # 加载模型权重到配置中的模型
    cfg.model.load_state_dict(state)

    # ============ 2. 定义可导出的推理模型 ============
    class Model(nn.Module):
        """
        推理模型封装

        将模型和后处理器封装在一起，便于导出为单个ONNX模型。
        模型和后处理器都切换到部署模式。

        输入：
            - images: 预处理后的图像张量 [N, 3, 640, 640]
            - orig_target_sizes: 原始图像尺寸 [N, 2]

        输出：
            - labels: 检测类别 [N, num_queries]
            - boxes: 边界框坐标 [N, num_queries, 4]
            - scores: 置信度分数 [N, num_queries]
        """

        def __init__(self):
            super().__init__()
            # 转换为部署模式（融合算子、移除训练相关操作）
            self.model = cfg.model.deploy()
            self.postprocessor = cfg.postprocessor.deploy()
            print(self.postprocessor.deploy_mode)

        def forward(self, images, orig_target_sizes):
            """
            前向传播

            Args:
                images: 输入图像张量 [N, 3, H, W]
                orig_target_sizes: 原始图像尺寸 [N, 2]，每行为[height, width]

            Returns:
                labels: 检测类别
                boxes: 边界框坐标 (xyxy格式)
                scores: 置信度分数
            """
            # 模型推理
            outputs = self.model(images)
            # 后处理（Top-k筛选、格式转换等）
            return self.postprocessor(outputs, orig_target_sizes)

    model = Model()

    # ============ 3. 配置ONNX导出参数 ============
    # 动态轴：支持可变batch大小
    dynamic_axes = {
        'images': {0: 'N', },                    # batch维度可变
        'orig_target_sizes': {0: 'N'}            # batch维度可变
    }

    # 准备示例输入数据
    data = torch.rand(1, 3, 640, 640)           # 示例图像 [batch=1, 3通道, 640x640]
    size = torch.tensor([[640, 640]])            # 示例尺寸

    # ============ 4. 执行ONNX导出 ============
    torch.onnx.export(
        model,                                     # 要导出的模型
        (data, size),                             # 示例输入
        args.file_name,                           # 输出文件路径
        input_names=['images', 'orig_target_sizes'],  # 输入名称
        output_names=['labels', 'boxes', 'scores'],   # 输出名称
        dynamic_axes=dynamic_axes,                 # 动态轴配置
        opset_version=16,                         # ONNX算子集版本
        verbose=False                              # 是否打印详细信息
    )

    # ============ 5. 可选：模型检查 ============
    # 验证导出的ONNX模型是否有效
    if args.check:
        import onnx
        onnx_model = onnx.load(args.file_name)
        onnx.checker.check_model(onnx_model)
        print('Check export onnx model done...')

    # ============ 6. 可选：模型简化 ============
    # 使用onnxsim简化模型（移除冗余操作、融合算子等）
    if args.simplify:
        import onnxsim

        # 配置动态输入形状
        dynamic = True
        input_shapes = {'images': data.shape, 'orig_target_sizes': size.shape} if dynamic else None

        # 执行简化
        onnx_model_simplify, check = onnxsim.simplify(
            args.file_name,
            input_shapes=input_shapes,
            dynamic_input_shape=dynamic
        )

        # 保存简化后的模型
        onnx.save(onnx_model_simplify, args.file_name)
        print(f'Simplify onnx model {check}...')

    # ============ 7. ONNX Runtime推理示例（已注释） ============
    # 以下代码展示如何使用ONNX Runtime进行推理
    # 取消注释即可使用
    #
    # import onnxruntime as ort
    # from PIL import Image, ImageDraw, ImageFont
    # from torchvision.transforms import ToTensor
    # from src.data.coco.coco_dataset import mscoco_category2name, mscoco_category2label, mscoco_label2category
    #
    # # 加载原始图像
    # original_im = Image.open('./hongkong.jpg').convert('RGB')
    # original_size = original_im.size
    #
    # # 图像预处理
    # im = original_im.resize((640, 640))
    # im_data = ToTensor()(im)[None]
    #
    # # ONNX Runtime推理
    # sess = ort.InferenceSession(args.file_name)
    # output = sess.run(
    #     output_names=None,
    #     input_feed={'images': im_data.data.numpy(), "orig_target_sizes": size.data.numpy()}
    # )
    #
    # labels, boxes, scores = output
    #
    # # 绘制结果
    # draw = ImageDraw.Draw(original_im)
    # thrh = 0.6
    #
    # for i in range(im_data.shape[0]):
    #     scr = scores[i]
    #     lab = labels[i][scr > thrh]
    #     box = boxes[i][scr > thrh]
    #
    #     for b, l in zip(box, lab):
    #         # 将框坐标映射回原始图像尺寸
    #         b = [coord * original_size[j % 2] / 640 for j, coord in enumerate(b)]
    #         # 获取类别名称
    #         category_name = mscoco_category2name[mscoco_label2category[l]]
    #         draw.rectangle(list(b), outline='red', width=2)
    #         font = ImageFont.truetype("Arial.ttf", 15)
    #         draw.text((b[0], b[1]), text=category_name, fill='yellow', font=font)
    #
    # original_im.save('test.jpg')


if __name__ == '__main__':
    # ============ 命令行参数 ============
    parser = argparse.ArgumentParser(description='RT-DETR ONNX导出参数')

    # 配置文件路径
    parser.add_argument('--config', '-c', type=str, help='配置文件路径')

    # 模型权重路径
    parser.add_argument('--resume', '-r', type=str, help='模型权重路径')

    # 输出ONNX文件路径
    parser.add_argument('--file-name', '-f', type=str, default='model.onnx',
                       help='输出ONNX文件路径')

    # 是否检查模型
    parser.add_argument('--check', action='store_true', default=False,
                       help='导出后检查ONNX模型是否有效')

    # 是否简化模型
    parser.add_argument('--simplify', action='store_true', default=False,
                       help='导出后简化ONNX模型')

    args = parser.parse_args()

    main(args)
