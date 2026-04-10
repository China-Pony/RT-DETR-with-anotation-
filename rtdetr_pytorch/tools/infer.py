"""
RT-DETR推理脚本

提供RT-DETR模型的推理功能，支持图像和视频中的目标检测。

主要功能：
    1. 单图像推理
    2. 滑动窗口切片推理（用于大图像）
    3. 检测结果可视化
    4. 模型部署模式转换

核心流程：
    图像输入 -> 预处理 -> 模型推理 -> 后处理 -> 结果输出

使用方式：
    # 基础推理
    python tools/infer.py -c configs/rtdetr_r50vd.yml -r checkpoint.pth -f image.jpg

    # 切片推理（用于大图像）
    python tools/infer.py -c configs/rtdetr_r50vd.yml -r checkpoint.pth -f large_image.jpg -s True -nc 25

作者: lyuwenyu
"""

import torch
import torch.nn as nn
import torchvision.transforms as T
from torch.cuda.amp import autocast
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import argparse
import src.misc.dist as dist
from src.core import YAMLConfig
from src.solver import TASKS
import numpy as np


def postprocess(labels, boxes, scores, iou_threshold=0.55):
    """
    检测结果后处理：合并重叠框

    使用NMS-like策略合并同类别的高重叠度检测框：
    1. 按类别分组
    2. 对同类别的重叠框进行合并
    3. 合并方式：取所有框的外接矩形框

    Args:
        labels: 检测类别列表
        boxes: 边界框列表，每框格式为[x1, y1, x2, y2]
        scores: 置信度分数列表
        iou_threshold: IoU阈值，超过该阈值则合并

    Returns:
        合并后的(labels, boxes, scores)
    """
    def calculate_iou(box1, box2):
        """
        计算两个边界框的IoU

        Args:
            box1, box2: 两个边界框，格式为[x1, y1, x2, y2]

        Returns:
            IoU值
        """
        x1, y1, x2, y2 = box1
        x3, y3, x4, y4 = box2

        # 计算交集左上角和右下角
        xi1 = max(x1, x3)
        yi1 = max(y1, y3)
        xi2 = min(x2, x4)
        yi2 = min(y2, y4)

        # 计算交集面积
        inter_width = max(0, xi2 - xi1)
        inter_height = max(0, yi2 - yi1)
        inter_area = inter_width * inter_height

        # 计算各自面积
        box1_area = (x2 - x1) * (y2 - y1)
        box2_area = (x4 - x3) * (y4 - y3)

        # 计算并集面积和IoU
        union_area = box1_area + box2_area - inter_area
        iou = inter_area / union_area if union_area != 0 else 0
        return iou

    merged_labels = []
    merged_boxes = []
    merged_scores = []
    used_indices = set()

    # 遍历所有检测结果
    for i in range(len(boxes)):
        if i in used_indices:
            continue

        current_box = boxes[i]
        current_label = labels[i]
        current_score = scores[i]

        # 收集与当前框同类别且重叠的框
        boxes_to_merge = [current_box]
        scores_to_merge = [current_score]
        used_indices.add(i)

        for j in range(i + 1, len(boxes)):
            if j in used_indices:
                continue
            if labels[j] != current_label:
                continue

            other_box = boxes[j]
            iou = calculate_iou(current_box, other_box)
            if iou >= iou_threshold:
                boxes_to_merge.append(other_box.tolist())
                scores_to_merge.append(scores[j])
                used_indices.add(j)

        # 合并框：取所有框的最小外接矩形
        xs = np.concatenate([[box[0], box[2]] for box in boxes_to_merge])
        ys = np.concatenate([[box[1], box[3]] for box in boxes_to_merge])
        merged_box = [np.min(xs), np.min(ys), np.max(xs), np.max(ys)]
        merged_score = max(scores_to_merge)

        merged_boxes.append(merged_box)
        merged_labels.append(current_label)
        merged_scores.append(merged_score)

    return [np.array(merged_labels)], [np.array(merged_boxes)], [np.array(merged_scores)]


def slice_image(image, slice_height, slice_width, overlap_ratio):
    """
    图像切片：将大图像分割为多个小图块

    采用滑动窗口策略，带有重叠区域以避免边界检测问题：
    - 从左到右、从上到下依次切分
    - 相邻图块之间有重叠区域
    - 不足一个图块大小的区域单独处理

    Args:
        image: PIL图像对象
        slice_height: 每个切片的，高度
        slice_width: 每个切片的宽度
        overlap_ratio: 相邻切片之间的重叠比例

    Returns:
        slices: 切片图像列表
        coordinates: 每个切片的左上角坐标列表
    """
    img_width, img_height = image.size

    slices = []
    coordinates = []

    # 计算步长：考虑重叠率
    step_x = int(slice_width * (1 - overlap_ratio))
    step_y = int(slice_height * (1 - overlap_ratio))

    # 滑动窗口切分
    for y in range(0, img_height, step_y):
        for x in range(0, img_width, step_x):
            # 确保切片不超出图像边界
            box = (x, y, min(x + slice_width, img_width), min(y + slice_height, img_height))
            slice_img = image.crop(box)
            slices.append(slice_img)
            coordinates.append((x, y))

    return slices, coordinates


def merge_predictions(predictions, slice_coordinates, orig_image_size, slice_width, slice_height, threshold=0.30):
    """
    合并切片预测结果

    将各切片的检测结果映射回原始图像坐标系：
    1. 将切片中的框坐标加上该切片的左上角偏移
    2. 裁剪超出原始图像边界的框
    3. 过滤低置信度结果

    Args:
        predictions: 各切片的预测结果列表
        slice_coordinates: 各切片的左上角坐标
        orig_image_size: 原始图像尺寸 (height, width)
        slice_width, slice_height: 切片尺寸
        threshold: 置信度阈值

    Returns:
        合并后的 labels, boxes, scores
    """
    merged_labels = []
    merged_boxes = []
    merged_scores = []
    orig_height, orig_width = orig_image_size

    for i, (label, boxes, scores) in enumerate(predictions):
        x_shift, y_shift = slice_coordinates[i]

        # 转换为numpy并展平
        scores = np.array(scores).reshape(-1)

        # 过滤低置信度结果
        valid_indices = scores > threshold
        valid_labels = np.array(label).reshape(-1)[valid_indices]
        valid_boxes = np.array(boxes).reshape(-1, 4)[valid_indices]
        valid_scores = scores[valid_indices]

        # 坐标映射和裁剪
        for j, box in enumerate(valid_boxes):
            # 添加偏移量
            box[0] = np.clip(box[0] + x_shift, 0, orig_width)
            box[1] = np.clip(box[1] + y_shift, 0, orig_height)
            box[2] = np.clip(box[2] + x_shift, 0, orig_width)
            box[3] = np.clip(box[3] + y_shift, 0, orig_height)
            valid_boxes[j] = box

        merged_labels.extend(valid_labels)
        merged_boxes.extend(valid_boxes)
        merged_scores.extend(valid_scores)

    return np.array(merged_labels), np.array(merged_boxes), np.array(merged_scores)


def draw(images, labels, boxes, scores, thrh=0.6, path=""):
    """
    绘制检测结果

    在图像上绘制检测框和类别标签：
    - 红色矩形框表示检测到的目标
    - 蓝色文字显示类别ID和置信度

    Args:
        images: PIL图像列表
        labels: 类别列表
        boxes: 边界框列表
        scores: 置信度列表
        thrh: 置信度阈值，低于此值的检测不显示
        path: 保存路径，为空则保存到当前目录
    """
    for i, im in enumerate(images):
        draw = ImageDraw.Draw(im)
        scr = scores[i]

        # 根据阈值过滤
        lab = labels[i][scr > thrh]
        box = boxes[i][scr > thrh]
        scrs = scores[i][scr > thrh]

        # 绘制每个检测结果
        for j, b in enumerate(box):
            # 绘制矩形框
            draw.rectangle(list(b), outline='red')
            # 绘制文字标签
            draw.text((b[0], b[1]),
                     text=f"label: {lab[j].item()} {round(scrs[j].item(), 2)}",
                     font=ImageFont.load_default(),
                     fill='blue')

        # 保存结果
        if path == "":
            im.save(f'results_{i}.jpg')
        else:
            im.save(path)


def main(args):
    """
    主推理函数

    推理流程：
        1. 加载配置和模型权重
        2. 图像预处理
        3. 模型推理
        4. 后处理和结果合并
        5. 可视化输出
    """
    # ============ 1. 加载配置和模型 ============
    cfg = YAMLConfig(args.config, resume=args.resume)

    if args.resume:
        # 加载checkpoint
        checkpoint = torch.load(args.resume, map_location='cpu')

        # 优先使用EMA权重
        if 'ema' in checkpoint:
            state = checkpoint['ema']['module']
        else:
            state = checkpoint['model']
    else:
        raise AttributeError('Only support resume to load model.state_dict by now.')

    # 加载模型权重
    cfg.model.load_state_dict(state)

    # ============ 2. 定义推理模型 ============
    class Model(nn.Module):
        """
        推理模型封装

        包含模型和后处理器，自动处理推理和后处理流程
        """

        def __init__(self):
            super().__init__()
            # 转换为部署模式
            self.model = cfg.model.deploy()
            self.postprocessor = cfg.postprocessor.deploy()

        def forward(self, images, orig_target_sizes):
            """
            前向传播

            Args:
                images: 输入图像张量
                orig_target_sizes: 原始图像尺寸

            Returns:
                后处理后的检测结果
            """
            outputs = self.model(images)
            outputs = self.postprocessor(outputs, orig_target_sizes)
            return outputs

    model = Model().to(args.device)

    # ============ 3. 图像预处理 ============
    im_pil = Image.open(args.im_file).convert('RGB')
    w, h = im_pil.size

    # 原始尺寸用于后处理映射
    orig_size = torch.tensor([w, h])[None].to(args.device)

    # 图像变换：resize到640x640 + 转换为张量
    transforms = T.Compose([
        T.Resize((640, 640)),
        T.ToTensor(),
    ])
    im_data = transforms(im_pil)[None].to(args.device)

    # ============ 4. 推理 ============
    if args.sliced:
        # 切片推理模式：用于处理大图像
        num_boxes = args.numberofboxes

        # 计算切片数量（根据目标检测框数量）
        aspect_ratio = w / h
        num_cols = int(np.sqrt(num_boxes * aspect_ratio))
        num_rows = int(num_boxes / num_cols)
        slice_height = h // num_rows
        slice_width = w // num_cols
        overlap_ratio = 0.2

        # 切片
        slices, coordinates = slice_image(im_pil, slice_height, slice_width, overlap_ratio)

        predictions = []

        # 对每个切片进行推理
        for i, slice_img in enumerate(slices):
            slice_tensor = transforms(slice_img)[None].to(args.device)

            with autocast():
                output = model(slice_tensor, torch.tensor([[slice_img.size[0], slice_img.size[1]]]).to(args.device))

            torch.cuda.empty_cache()

            # 收集预测结果
            labels, boxes, scores = output
            labels = labels.cpu().detach().numpy()
            boxes = boxes.cpu().detach().numpy()
            scores = scores.cpu().detach().numpy()
            predictions.append((labels, boxes, scores))

        # 合并切片预测
        merged_labels, merged_boxes, merged_scores = merge_predictions(
            predictions, coordinates, (h, w), slice_width, slice_height)

        # 后处理（合并重叠框）
        labels, boxes, scores = postprocess(merged_labels, merged_boxes, merged_scores)
    else:
        # 普通推理模式
        output = model(im_data, orig_size)
        labels, boxes, scores = output

    # ============ 5. 可视化 ============
    draw([im_pil], labels, boxes, scores, 0.6)


if __name__ == '__main__':
    # ============ 命令行参数 ============
    parser = argparse.ArgumentParser(description='RT-DETR推理参数')

    # 配置文件路径
    parser.add_argument('-c', '--config', type=str, help='配置文件路径')

    # checkpoint路径
    parser.add_argument('-r', '--resume', type=str, help='模型权重路径')

    # 输入图像路径
    parser.add_argument('-f', '--im-file', type=str, help='输入图像路径')

    # 是否使用切片推理
    parser.add_argument('-s', '--sliced', type=bool, default=False,
                       help='是否使用切片推理模式')

    # 设备
    parser.add_argument('-d', '--device', type=str, default='cpu',
                       help='推理设备')

    # 切片数量（用于切片推理）
    parser.add_argument('-nc', '--numberofboxes', type=int, default=25,
                       help='目标检测框数量（用于计算切片数量）')

    args = parser.parse_args()
    main(args)
