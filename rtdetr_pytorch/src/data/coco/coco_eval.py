"""
COCO评估器模块

提供COCO格式目标检测评估功能，支持分布式评估。

主要功能：
    1. 批量评估预测结果
    2. 支持多种IoU类型：边界框、分割、关键点
    3. 分布式评估支持
    4. 评估指标汇总和输出

评估指标：
    - AP (Average Precision)：平均精度
    - AR (Average Recall)：平均召回率
    - 各类别的AP/AR

使用方法：
    evaluator = CocoEvaluator(coco_gt, iou_types=['bbox'])
    for batch in dataloader:
        predictions = model(batch)
        evaluator.update(predictions)
    evaluator.synchronize_between_processes()
    evaluator.accumulate()
    evaluator.summarize()

作者: lyuwenyu
参考: PyTorch Vision, COCO API
"""

import os
import contextlib
import copy
import numpy as np
import torch

from pycocotools.cocoeval import COCOeval
from pycocotools.coco import COCO
import pycocotools.mask as mask_util

from src.misc import dist


__all__ = ['CocoEvaluator', ]


class CocoEvaluator(object):
    """
    COCO评估器

    用于评估目标检测模型的性能，支持：
    1. 边界框检测 (bbox)
    2. 实例分割 (segm)
    3. 关键点检测 (keypoints)

    工作流程：
        1. 创建评估器：传入COCO格式的ground truth
        2. 更新评估器：传入模型预测结果
        3. 同步结果：分布式训练时同步各进程结果
        4. 汇总评估：计算AP、AR等指标

    Attributes:
        coco_gt: COCO格式的ground truth
        iou_types: 评估的IoU类型列表
        coco_eval: 各IoU类型的评估器字典
        img_ids: 已评估的图像ID列表
        eval_imgs: 各图像的评估结果
    """

    def __init__(self, coco_gt, iou_types):
        """
        初始化COCO评估器

        Args:
            coco_gt: COCO格式的ground truth对象
            iou_types: 评估类型列表，如 ['bbox', 'segm', 'keypoints']
        """
        assert isinstance(iou_types, (list, tuple))
        coco_gt = copy.deepcopy(coco_gt)
        self.coco_gt = coco_gt

        self.iou_types = iou_types
        # 为每种IoU类型创建评估器
        self.coco_eval = {}
        for iou_type in iou_types:
            self.coco_eval[iou_type] = COCOeval(coco_gt, iouType=iou_type)

        self.img_ids = []
        self.eval_imgs = {k: [] for k in iou_types}

    def update(self, predictions):
        """
        更新评估器：添加预测结果

        Args:
            predictions: 预测结果字典，格式为 {image_id: {'boxes': ..., 'labels': ..., 'scores': ...}}
        """
        # 获取当前批次涉及的图像ID
        img_ids = list(np.unique(list(predictions.keys())))
        self.img_ids.extend(img_ids)

        for iou_type in self.iou_types:
            # 准备COCO格式的预测结果
            results = self.prepare(predictions, iou_type)

            # 抑制pycocotools的打印输出
            with open(os.devnull, 'w') as devnull:
                with contextlib.redirect_stdout(devnull):
                    # 加载预测结果到COCO对象
                    coco_dt = COCO.loadRes(self.coco_gt, results) if results else COCO()

            coco_eval = self.coco_eval[iou_type]
            coco_eval.cocoDt = coco_dt
            coco_eval.params.imgIds = list(img_ids)

            # 执行评估
            img_ids, eval_imgs = evaluate(coco_eval)
            self.eval_imgs[iou_type].append(eval_imgs)

    def synchronize_between_processes(self):
        """
        分布式训练时同步各进程的评估结果

        将各进程的结果合并，确保所有进程使用相同的评估基准
        """
        for iou_type in self.iou_types:
            # 拼接各进程的评估图像结果
            self.eval_imgs[iou_type] = np.concatenate(self.eval_imgs[iou_type], 2)
            create_common_coco_eval(self.coco_eval[iou_type], self.img_ids, self.eval_imgs[iou_type])

    def accumulate(self):
        """
        累积评估结果

        在所有图像评估完成后调用，计算最终的AP、AR等指标
        """
        for coco_eval in self.coco_eval.values():
            coco_eval.accumulate()

    def summarize(self):
        """
        输出评估结果摘要

        打印各类别的AP、AR等指标
        """
        for iou_type, coco_eval in self.coco_eval.items():
            print("IoU metric: {}".format(iou_type))
            coco_eval.summarize()

    def prepare(self, predictions, iou_type):
        """
        根据IoU类型准备预测结果

        Args:
            predictions: 原始预测结果
            iou_type: IoU类型

        Returns:
            COCO格式的预测结果列表
        """
        if iou_type == "bbox":
            return self.prepare_for_coco_detection(predictions)
        elif iou_type == "segm":
            return self.prepare_for_coco_segmentation(predictions)
        elif iou_type == "keypoints":
            return self.prepare_for_coco_keypoint(predictions)
        else:
            raise ValueError("Unknown iou type {}".format(iou_type))

    def prepare_for_coco_detection(self, predictions):
        """
        准备COCO边界框检测格式

        转换模型预测为COCO API要求的格式

        Args:
            predictions: 预测结果字典

        Returns:
            COCO格式的检测结果列表
        """
        coco_results = []
        for original_id, prediction in predictions.items():
            if len(prediction) == 0:
                continue

            boxes = prediction["boxes"]
            # 转换为COCO格式：[x, y, w, h]
            boxes = convert_to_xywh(boxes).tolist()
            scores = prediction["scores"].tolist()
            labels = prediction["labels"].tolist()

            coco_results.extend([
                {
                    "image_id": original_id,
                    "category_id": labels[k],
                    "bbox": box,
                    "score": scores[k],
                }
                for k, box in enumerate(boxes)
            ])
        return coco_results

    def prepare_for_coco_segmentation(self, predictions):
        """
        准备COCO实例分割格式

        Args:
            predictions: 预测结果字典

        Returns:
            COCO格式的分割结果列表
        """
        coco_results = []
        for original_id, prediction in predictions.items():
            if len(prediction) == 0:
                continue

            scores = prediction["scores"]
            labels = prediction["labels"]
            masks = prediction["masks"]

            # 二值化掩码
            masks = masks > 0.5

            scores = prediction["scores"].tolist()
            labels = prediction["labels"].tolist()

            # 将掩码编码为RLE格式
            rles = [
                mask_util.encode(np.array(mask[0, :, :, np.newaxis], dtype=np.uint8, order="F"))[0]
                for mask in masks
            ]
            for rle in rles:
                rle["counts"] = rle["counts"].decode("utf-8")

            coco_results.extend([
                {
                    "image_id": original_id,
                    "category_id": labels[k],
                    "segmentation": rle,
                    "score": scores[k],
                }
                for k, rle in enumerate(rles)
            ])
        return coco_results

    def prepare_for_coco_keypoint(self, predictions):
        """
        准备COCO关键点检测格式

        Args:
            predictions: 预测结果字典

        Returns:
            COCO格式的关键点结果列表
        """
        coco_results = []
        for original_id, prediction in predictions.items():
            if len(prediction) == 0:
                continue

            boxes = prediction["boxes"]
            boxes = convert_to_xywh(boxes).tolist()
            scores = prediction["scores"].tolist()
            labels = prediction["labels"].tolist()
            keypoints = prediction["keypoints"]
            keypoints = keypoints.flatten(start_dim=1).tolist()

            coco_results.extend([
                {
                    "image_id": original_id,
                    "category_id": labels[k],
                    'keypoints': keypoint,
                    "score": scores[k],
                }
                for k, keypoint in enumerate(keypoints)
            ])
        return coco_results


def convert_to_xywh(boxes):
    """
    将边界框从XYXY格式转换为XYWH格式

    Args:
        boxes: XYXY格式的边界框 [N, 4]，格式为 [xmin, ymin, xmax, ymax]

    Returns:
        XYWH格式的边界框 [N, 4]，格式为 [x, y, width, height]
    """
    xmin, ymin, xmax, ymax = boxes.unbind(1)
    return torch.stack((xmin, ymin, xmax - xmin, ymax - ymin), dim=1)


def merge(img_ids, eval_imgs):
    """
    合并多进程的评估结果

    Args:
        img_ids: 图像ID列表
        eval_imgs: 评估图像结果

    Returns:
        合并后的图像ID和评估结果
    """
    # 收集所有进程的图像ID
    all_img_ids = dist.all_gather(img_ids)
    all_eval_imgs = dist.all_gather(eval_imgs)

    merged_img_ids = []
    for p in all_img_ids:
        merged_img_ids.extend(p)

    merged_eval_imgs = []
    for p in all_eval_imgs:
        merged_eval_imgs.append(p)

    merged_img_ids = np.array(merged_img_ids)
    merged_eval_imgs = np.concatenate(merged_eval_imgs, 2)

    # 去重并保持排序顺序
    merged_img_ids, idx = np.unique(merged_img_ids, return_index=True)
    merged_eval_imgs = merged_eval_imgs[..., idx]

    return merged_img_ids, merged_eval_imgs


def create_common_coco_eval(coco_eval, img_ids, eval_imgs):
    """
    创建通用的COCO评估上下文

    Args:
        coco_eval: COCO评估器
        img_ids: 图像ID列表
        eval_imgs: 评估图像结果
    """
    img_ids, eval_imgs = merge(img_ids, eval_imgs)
    img_ids = list(img_ids)
    eval_imgs = list(eval_imgs.flatten())

    coco_eval.evalImgs = eval_imgs
    coco_eval.params.imgIds = img_ids
    coco_eval._paramsEval = copy.deepcopy(coco_eval.params)


def evaluate(self):
    """
    在给定图像上执行逐图像评估

    这是从pycocotools直接复制过来的函数，移除了打印语句
    并修复了Python3中unicode未定义的bug

    Returns:
        评估的图像ID和评估结果
    """
    p = self.params
    # 向后兼容：如果useSegm指定了
    if p.useSegm is not None:
        p.iouType = 'segm' if p.useSegm == 1 else 'bbox'

    p.imgIds = list(np.unique(p.imgIds))
    if p.useCats:
        p.catIds = list(np.unique(p.catIds))
    p.maxDets = sorted(p.maxDets)
    self.params = p

    self._prepare()
    # 遍历图像、面积范围、最大检测数
    catIds = p.catIds if p.useCats else [-1]

    if p.iouType == 'segm' or p.iouType == 'bbox':
        computeIoU = self.computeIoU
    elif p.iouType == 'keypoints':
        computeIoU = self.computeOks

    self.ious = {
        (imgId, catId): computeIoU(imgId, catId)
        for imgId in p.imgIds
        for catId in catIds}

    evaluateImg = self.evaluateImg
    maxDet = p.maxDets[-1]
    evalImgs = [
        evaluateImg(imgId, catId, areaRng, maxDet)
        for catId in catIds
        for areaRng in p.areaRng
        for imgId in p.imgIds
    ]
    evalImgs = np.asarray(evalImgs).reshape(len(catIds), len(p.areaRng), len(p.imgIds))
    self._paramsEval = copy.deepcopy(self.params)

    return p.imgIds, evalImgs
