"""
COCO 数据集工具模块

提供与 COCO 数据集相关的实用工具函数，用于：
- 将多边形分割转换为二值掩码
- 过滤无有效标注的图像
- 数据集格式转换
- COCO API 集成

COCO 数据集格式说明：
- bbox 格式：[x_min, y_min, width, height]（左上角坐标 + 宽高）
- 分割格式：多边形顶点列表，每个多边形是一个 [x1, y1, x2, y2, ...] 列表
- 关键点格式：[x1, y1, v1, x2, y2, v2, ...]，v 表示可见性 (0=不可见, 1=遮挡, 2=可见)
"""

import os

import torch
import torch.utils.data
import torchvision
from pycocotools import mask as coco_mask
from pycocotools.coco import COCO


def convert_coco_poly_to_mask(segmentations, height, width):
    """
    将 COCO 多边形分割列表转换为二值掩码张量

    COCO 的分割数据采用多边形格式（Polygon Segmentation），每个目标可能有一个或多个多边形。
    此函数将多边形转换为与图像尺寸相同的二值掩码，其中目标区域为 1，背景为 0。

    处理流程：
    1. 使用 pycocotools 将多边形转为 RLE（行程编码）格式
    2. 解码 RLE 为二值掩码数组
    3. 将多个多边形合并为统一的实例掩码

    参数:
        segmentations: 列表，每个元素是一个多边形顶点列表的列表
                       例如: [[[x1,y1,x2,y2,...], [x1,y1,...]], ...]
        height: 图像高度（像素）
        width: 图像宽度（像素）

    返回:
        torch.Tensor: 形状为 (N, height, width) 的二值掩码，N 是实例数量
    """
    masks = []
    for polygons in segmentations:
        # frPyObjects: 将多边形顶点转换为 RLE 行程编码格式
        # COCO 使用 RLE 格式存储掩码以节省空间
        rles = coco_mask.frPyObjects(polygons, height, width)
        # decode: 解码 RLE 为二值掩码数组（0/1）
        mask = coco_mask.decode(rles)
        # 确保掩码是 3D 数组 [height, width, 多边形数量]
        if len(mask.shape) < 3:
            mask = mask[..., None]
        # 转换为 PyTorch 张量
        mask = torch.as_tensor(mask, dtype=torch.uint8)
        # any(dim=2): 合并多个多边形，任何一个多边形覆盖的像素都标记为 1
        mask = mask.any(dim=2)
        masks.append(mask)

    if masks:
        # 堆叠所有实例掩码
        masks = torch.stack(masks, dim=0)
    else:
        # 如果没有有效分割，返回空掩码
        masks = torch.zeros((0, height, width), dtype=torch.uint8)
    return masks


class ConvertCocoPolysToMask:
    """
    COCO 多边形到掩码的转换器

    将 COCO 格式的标注（边界框、多边形分割、关键点）转换为模型训练所需的格式。

    COCO bbox 格式（[x, y, w, h]）会被转换为两种格式：
    - 模型内部使用：[x1, y1, x2, y2]（左上角、右下角）
    - COCO API 使用：[x, y, w, h]（左上角坐标 + 宽高）

    使用方式:
        converter = ConvertCocoPolysToMask()
        image, target = converter(image, target)
    """

    def __call__(self, image, target):
        """
        执行标注格式转换

        参数:
            image: PIL.Image 或 torch.Tensor，原始图像
            target: dict，COCO 格式的标注字典，包含：
                - image_id: 图像 ID
                - annotations: 标注列表，每个元素包含 bbox, category_id, segmentation 等

        返回:
            image: 原始图像（不变）
            target: 转换后的标注字典，包含：
                - boxes: [x1, y1, x2, y2] 格式的边界框
                - labels: 类别 ID
                - masks: 实例分割掩码
                - image_id: 图像 ID
                - area: 目标面积
                - iscrowd: 是否为人群（用于区分单个目标和人群）
                - keypoints: 关键点坐标（如有）
        """
        w, h = image.size

        # 提取图像 ID
        image_id = target["image_id"]

        # 获取该图像的所有标注
        anno = target["annotations"]

        # 过滤掉 crowd（人群）标注，这些不用于训练
        # iscrowd=1 表示这是一个人群区域，不需要逐个检测
        anno = [obj for obj in anno if obj["iscrowd"] == 0]

        # 提取边界框并转换为 [x1, y1, x2, y2] 格式
        boxes = [obj["bbox"] for obj in anno]
        # 转换为 PyTorch 张量，形状为 (-1, 4)
        boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        # COCO bbox 格式 [x, y, w, h] -> [x1, y1, x2, y2]
        boxes[:, 2:] += boxes[:, :2]
        # 限制边界框在图像范围内，防止越界
        boxes[:, 0::2].clamp_(min=0, max=w)  # x 坐标限制在 [0, width]
        boxes[:, 1::2].clamp_(min=0, max=h)  # y 坐标限制在 [0, height]

        # 提取类别 ID
        classes = [obj["category_id"] for obj in anno]
        classes = torch.tensor(classes, dtype=torch.int64)

        # 提取分割多边形并转换为掩码
        segmentations = [obj["segmentation"] for obj in anno]
        masks = convert_coco_poly_to_mask(segmentations, h, w)

        # 提取关键点（用于关键点检测任务）
        keypoints = None
        if anno and "keypoints" in anno[0]:
            # COCO 关键点格式：[x1, y1, v1, x2, y2, v2, ...]
            # v: 可见性标志 (0=未标记, 1=不可见, 2=可见)
            keypoints = [obj["keypoints"] for obj in anno]
            keypoints = torch.as_tensor(keypoints, dtype=torch.float32)
            num_keypoints = keypoints.shape[0]
            if num_keypoints:
                # 重塑为 (num_persons, num_keypoints, 3) 便于处理
                keypoints = keypoints.view(num_keypoints, -1, 3)

        # 过滤无效边界框：宽度或高度小于等于 0 的框
        # 这些框可能是标注错误产生的
        keep = (boxes[:, 3] > boxes[:, 1]) & (boxes[:, 2] > boxes[:, 0])
        boxes = boxes[keep]
        classes = classes[keep]
        masks = masks[keep]
        if keypoints is not None:
            keypoints = keypoints[keep]

        # 构建转换后的目标字典
        target = {}
        target["boxes"] = boxes
        target["labels"] = classes
        target["masks"] = masks
        target["image_id"] = image_id
        if keypoints is not None:
            target["keypoints"] = keypoints

        # 保留面积和 crowd 标志，用于 COCO API 评估
        area = torch.tensor([obj["area"] for obj in anno])
        iscrowd = torch.tensor([obj["iscrowd"] for obj in anno])
        target["area"] = area
        target["iscrowd"] = iscrowd

        return image, target


def _coco_remove_images_without_annotations(dataset, cat_list=None):
    """
    过滤掉没有有效标注的图像

    在目标检测训练中，需要过滤掉：
    - 完全没有标注的图像
    - 所有标注都是无效（小到无法使用）的图像
    - 关键点任务中关键点数量不足的图像

    参数:
        dataset: 数据集对象，需要具有 ids 和 coco 属性
        cat_list: 可选的类别 ID 列表，用于只保留特定类别的图像

    返回:
        torch.utils.data.Subset: 过滤后的数据集子集
    """

    def _has_only_empty_bbox(anno):
        """检查所有边界框是否都面积很小（<=1像素）"""
        return all(any(o <= 1 for o in obj["bbox"][2:]) for obj in anno)

    def _count_visible_keypoints(anno):
        """统计可见关键点的数量"""
        # 关键点格式 [x, y, v]，每三个元素取一个 v 值
        return sum(sum(1 for v in ann["keypoints"][2::3] if v > 0) for ann in anno)

    min_keypoints_per_image = 10

    def _has_valid_annotation(anno):
        """
        判断图像是否有有效标注

        有效标注的定义：
        1. 非空（至少有一个标注）
        2. 至少有一个边界框有实际面积
        3. 对于关键点任务，至少有 min_keypoints_per_image 个可见关键点
        """
        # 空标注无效
        if len(anno) == 0:
            return False
        # 所有框都很小无效
        if _has_only_empty_bbox(anno):
            return False
        # 如果不是关键点任务，直接有效
        if "keypoints" not in anno[0]:
            return True
        # 关键点任务：必须有足够多的可见关键点
        if _count_visible_keypoints(anno) >= min_keypoints_per_image:
            return True
        return False

    ids = []
    for ds_idx, img_id in enumerate(dataset.ids):
        # 获取该图像的所有标注 ID
        ann_ids = dataset.coco.getAnnIds(imgIds=img_id, iscrowd=None)
        # 加载标注详情
        anno = dataset.coco.loadAnns(ann_ids)
        # 如果指定了类别列表，只保留这些类别的标注
        if cat_list:
            anno = [obj for obj in anno if obj["category_id"] in cat_list]
        # 检查是否有效
        if _has_valid_annotation(anno):
            ids.append(ds_idx)

    # 创建子集数据集
    dataset = torch.utils.data.Subset(dataset, ids)
    return dataset


def convert_to_coco_api(ds):
    """
    将自定义数据集转换为 COCO API 格式

    用于评估流程：将模型输出或数据加载器结果转换为 COCO 格式，
    以便使用 pycocotools 计算 AP、AR 等指标。

    COCO 格式要求：
    - 图像 ID 从 1 开始（而非 0），参考 torchvision issue #1530
    - 边界框格式：[x, y, width, height]
    - 分割格式：RLE 编码或 Polygon 格式

    参数:
        ds: 数据集对象，支持索引访问，返回 (image, target) 对

    返回:
        COCO: 初始化好的 COCO 对象，包含完整的标注信息
    """
    coco_ds = COCO()
    # COCO 格式要求标注 ID 从 1 开始
    ann_id = 1
    # 构建 COCO 格式的数据字典
    dataset = {"images": [], "categories": [], "annotations": []}
    categories = set()

    for img_idx in range(len(ds)):
        # 获取图像和标注
        img, targets = ds[img_idx]
        image_id = targets["image_id"].item()

        # 构建图像信息
        img_dict = {}
        img_dict["id"] = image_id
        img_dict["height"] = img.shape[-2]  # 图像高度
        img_dict["width"] = img.shape[-1]   # 图像宽度
        dataset["images"].append(img_dict)

        # 提取边界框并转换为 COCO 格式 [x, y, w, h]
        bboxes = targets["boxes"].clone()
        # [x1, y1, x2, y2] -> [x, y, w, h]
        bboxes[:, 2:] -= bboxes[:, :2]
        bboxes = bboxes.tolist()
        labels = targets["labels"].tolist()
        areas = targets["area"].tolist()
        iscrowd = targets["iscrowd"].tolist()

        # 处理实例分割掩码
        if "masks" in targets:
            masks = targets["masks"]
            # pycocotools 要求掩码是 Fortran 连续的
            masks = masks.permute(0, 2, 1).contiguous().permute(0, 2, 1)

        # 处理关键点
        if "keypoints" in targets:
            keypoints = targets["keypoints"]
            # 重塑为 (num_keypoints, -1) 即 (num_keypoints, num_points * 3)
            keypoints = keypoints.reshape(keypoints.shape[0], -1).tolist()

        num_objs = len(bboxes)
        # 为每个目标创建标注
        for i in range(num_objs):
            ann = {}
            ann["image_id"] = image_id
            ann["bbox"] = bboxes[i]
            ann["category_id"] = labels[i]
            categories.add(labels[i])
            ann["area"] = areas[i]
            ann["iscrowd"] = iscrowd[i]
            ann["id"] = ann_id

            # 编码分割掩码为 COCO 格式
            if "masks" in targets:
                # encode 接受 numpy 数组，返回 RLE 格式的分割
                ann["segmentation"] = coco_mask.encode(masks[i].numpy())

            # 添加关键点信息
            if "keypoints" in targets:
                ann["keypoints"] = keypoints[i]
                # 统计可见关键点数量（v > 0）
                ann["num_keypoints"] = sum(k != 0 for k in keypoints[i][2::3])

            dataset["annotations"].append(ann)
            ann_id += 1

    # 构建类别列表
    dataset["categories"] = [{"id": i} for i in sorted(categories)]
    coco_ds.dataset = dataset
    # 初始化 COCO API
    coco_ds.createIndex()
    return coco_ds


def get_coco_api_from_dataset(dataset):
    """
    从数据集获取 COCO API 对象

    自动检测数据集类型：
    - 如果是 torchvision.datasets.CocoDetection，直接使用其自带的 COCO API
    - 如果是 Subset（子集），递归获取原始数据集的 COCO API
    - 其他情况，使用 convert_to_coco_api 转换

    参数:
        dataset: 数据集对象

    返回:
        COCO: COCO API 对象
    """
    # 向上遍历 Subset 获取原始数据集
    for _ in range(10):
        if isinstance(dataset, torchvision.datasets.CocoDetection):
            break
        if isinstance(dataset, torch.utils.data.Subset):
            dataset = dataset.dataset

    if isinstance(dataset, torchvision.datasets.CocoDetection):
        # CocoDetection 数据集自带 coco 属性
        return dataset.coco
    return convert_to_coco_api(dataset)
