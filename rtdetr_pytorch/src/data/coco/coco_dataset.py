"""
COCO数据集模块

提供COCO目标检测数据集的实现，基于PyTorch的CocoDetection。

主要功能：
    1. 加载COCO格式的图像和标注
    2. 支持实例分割掩码
    3. 数据增强变换
    4. 类别ID映射

COCO数据集格式：
    - img_folder: 图像文件夹路径
    - ann_file: COCO格式的标注JSON文件

返回格式：
    - image: 预处理后的图像张量
    - target: 目标字典，包含:
        - boxes: 边界框 [N, 4]，XYXY格式
        - labels: 类别标签 [N]
        - masks: 分割掩码 [N, H, W]（可选）
        - image_id: 图像ID
        - area: 框面积 [N]
        - iscrowd: 拥挤标志 [N]

作者: lyuwenyu
参考: PyTorch Vision, COCO API
"""

import torch
import torch.utils.data

import torchvision
torchvision.disable_beta_transforms_warning()

from torchvision import datapoints

from pycocotools import mask as coco_mask

from src.core import register


__all__ = ['CocoDetection']


@register
class CocoDetection(torchvision.datasets.CocoDetection):
    """
    COCO检测数据集

    继承自PyTorch的CocoDetection，添加了：
    1. 依赖注入支持：通过配置创建transforms
    2. 目标框格式转换：XYXY格式
    3. 分割掩码支持
    4. MSCOCO类别映射

    Attributes:
        _transforms: 数据增强变换
        prepare: 标注格式转换器
        img_folder: 图像文件夹路径
        ann_file: 标注文件路径
        return_masks: 是否返回分割掩码
        remap_mscoco_category: 是否将80类映射到11个超类
    """

    __inject__ = ['transforms']  # transforms通过依赖注入获取
    __share__ = ['remap_mscoco_category']  # remap_mscoco_category在所有实例间共享

    def __init__(self, img_folder, ann_file, transforms, return_masks, remap_mscoco_category=False):
        """
        初始化COCO数据集

        Args:
            img_folder: 图像文件夹路径，如 'train2017'
            ann_file: COCO标注文件路径，如 'annotations/instances_train2017.json'
            transforms: 数据增强变换（Compose对象）
            return_masks: 是否返回分割掩码
            remap_mscoco_category: 是否将80类映射到11个超类
        """
        # 调用父类初始化：CocoDetection会自动加载标注文件
        super(CocoDetection, self).__init__(img_folder, ann_file)
        self._transforms = transforms
        # 标注格式转换器：处理COCO多边形格式->掩码格式
        self.prepare = ConvertCocoPolysToMask(return_masks, remap_mscoco_category)
        self.img_folder = img_folder
        self.ann_file = ann_file
        self.return_masks = return_masks
        self.remap_mscoco_category = remap_mscoco_category

    def __getitem__(self, idx):
        """
        获取单个样本

        Args:
            idx: 样本索引

        Returns:
            img: 预处理后的图像张量
            target: 目标字典
        """
        # 获取原始图像和标注
        img, target = super(CocoDetection, self).__getitem__(idx)
        image_id = self.ids[idx]
        # 包装为目标字典格式
        target = {'image_id': image_id, 'annotations': target}
        # 转换为标准目标格式
        img, target = self.prepare(img, target)

        # ============ 转换为DataPipes格式 ============
        # 将边界框转换为DataPipes的BoundingBox格式
        if 'boxes' in target:
            target['boxes'] = datapoints.BoundingBox(
                target['boxes'],
                format=datapoints.BoundingBoxFormat.XYXY,
                spatial_size=img.size[::-1])  # PIL使用 (w, h)，但DataPipes需要 (h, w)

        # 将掩码转换为DataPipes的Mask格式
        if 'masks' in target:
            target['masks'] = datapoints.Mask(target['masks'])

        # ============ 应用数据增强 ============
        if self._transforms is not None:
            # transforms需要同时处理图像和目标
            img, target = self._transforms(img, target)

        return img, target

    def extra_repr(self) -> str:
        """
        返回额外的表示信息

        用于print(dataset)时显示数据集配置
        """
        s = f' img_folder: {self.img_folder}\n ann_file: {self.ann_file}\n'
        s += f' return_masks: {self.return_masks}\n'
        if hasattr(self, '_transforms') and self._transforms is not None:
            s += f' transforms:\n   {repr(self._transforms)}'

        return s


def convert_coco_poly_to_mask(segmentations, height, width):
    """
    将COCO多边形格式转换为二值掩码

    COCO数据集的分割标注使用多边形格式：
        polygons = [[[x1,y1,x2,y2,...], [x1,y1,x2,y2,...]], ...]
    每个目标可能有多个多边形（表示复杂形状）

    Args:
        segmentations: 多边形列表，每个元素是一个多边形坐标列表
        height: 图像高度
        width: 图像宽度

    Returns:
        masks: 二值掩码张量 [N, H, W]，N是目标数量
    """
    masks = []
    for polygons in segmentations:
        # 将多边形转换为RLE编码
        rles = coco_mask.frPyObjects(polygons, height, width)
        # 解码RLE为二值掩码
        mask = coco_mask.decode(rles)
        # 确保mask是3D张量 [H, W, 1]
        if len(mask.shape) < 3:
            mask = mask[..., None]
        mask = torch.as_tensor(mask, dtype=torch.uint8)
        # 对多个多边形取OR（任意多边形覆盖的区域为1）
        mask = mask.any(dim=2)
        masks.append(mask)

    if masks:
        masks = torch.stack(masks, dim=0)  # [N, H, W]
    else:
        # 无目标时返回空掩码
        masks = torch.zeros((0, height, width), dtype=torch.uint8)
    return masks


class ConvertCocoPolysToMask(object):
    """
    COCO多边形到掩码的转换器

    将COCO格式的原始标注转换为标准的训练格式：
    1. 过滤crowd目标
    2. 转换边界框格式
    3. 处理多边形和掩码
    4. 处理关键点（可选）
    """

    def __init__(self, return_masks=False, remap_mscoco_category=False):
        """
        Args:
            return_masks: 是否返回分割掩码
            remap_mscoco_category: 是否将80类映射到11个超类
        """
        self.return_masks = return_masks
        self.remap_mscoco_category = remap_mscoco_category

    def __call__(self, image, target):
        """
        执行转换

        Args:
            image: PIL图像
            target: COCO原始标注字典

        Returns:
            image: 原始图像（无变化）
            target: 转换后的标准格式字典
        """
        w, h = image.size

        # 图像ID
        image_id = target["image_id"]
        image_id = torch.tensor([image_id])

        # 获取标注列表
        anno = target["annotations"]

        # ============ 1. 过滤crowd目标 ============
        # crowd目标（如人群照片中的背景人物）通常不用于训练
        anno = [obj for obj in anno if 'iscrowd' not in obj or obj['iscrowd'] == 0]

        # ============ 2. 处理边界框 ============
        boxes = [obj["bbox"] for obj in anno]
        boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)

        # COCO格式边界框：[x, y, w, h] -> 转换为XYXY格式
        boxes[:, 2:] += boxes[:, :2]  # [x, y, x+w, y+h]
        # 裁剪到图像边界内
        boxes[:, 0::2].clamp_(min=0, max=w)
        boxes[:, 1::2].clamp_(min=0, max=h)

        # ============ 3. 处理类别 ============
        if self.remap_mscoco_category:
            # 将COCO的80类映射到连续ID [0, 79]
            classes = [mscoco_category2label[obj["category_id"]] for obj in anno]
        else:
            # 保持原始COCO类别ID
            classes = [obj["category_id"] for obj in anno]
        classes = torch.tensor(classes, dtype=torch.int64)

        # ============ 4. 处理分割掩码 ============
        if self.return_masks:
            segmentations = [obj["segmentation"] for obj in anno]
            masks = convert_coco_poly_to_mask(segmentations, h, w)

        # ============ 5. 处理关键点（可选） ============
        keypoints = None
        if anno and "keypoints" in anno[0]:
            keypoints = [obj["keypoints"] for obj in anno]
            keypoints = torch.as_tensor(keypoints, dtype=torch.float32)
            num_keypoints = keypoints.shape[0]
            if num_keypoints:
                # 重新整形为 [N, K, 3]，K是关键点数量，3=(x, y, v)
                keypoints = keypoints.view(num_keypoints, -1, 3)

        # ============ 6. 过滤无效目标 ============
        # 保留宽高都大于0的框
        keep = (boxes[:, 3] > boxes[:, 1]) & (boxes[:, 2] > boxes[:, 0])
        boxes = boxes[keep]
        classes = classes[keep]
        if self.return_masks:
            masks = masks[keep]
        if keypoints is not None:
            keypoints = keypoints[keep]

        # ============ 7. 构建输出字典 ============
        target = {}
        target["boxes"] = boxes
        target["labels"] = classes
        if self.return_masks:
            target["masks"] = masks
        target["image_id"] = image_id
        if keypoints is not None:
            target["keypoints"] = keypoints

        # COCO API需要的额外字段
        area = torch.tensor([obj["area"] for obj in anno])
        iscrowd = torch.tensor([obj["iscrowd"] if "iscrowd" in obj else 0 for obj in anno])
        target["area"] = area[keep]
        target["iscrowd"] = iscrowd[keep]

        # 原始图像尺寸
        target["orig_size"] = torch.as_tensor([int(w), int(h)])
        target["size"] = torch.as_tensor([int(w), int(h)])

        return image, target


# ============ COCO类别映射 ============
# COCO数据集有80个目标类别（不含背景）
# 类别ID不是连续的，需要映射到连续的[0, 79]

mscoco_category2name = {
    1: 'person',        2: 'bicycle',       3: 'car',           4: 'motorcycle',
    5: 'airplane',      6: 'bus',           7: 'train',         8: 'truck',
    9: 'boat',          10: 'traffic light', 11: 'fire hydrant',  13: 'stop sign',
    14: 'parking meter', 15: 'bench',        16: 'bird',         17: 'cat',
    18: 'dog',          19: 'horse',         20: 'sheep',        21: 'cow',
    22: 'elephant',     23: 'bear',          24: 'zebra',        25: 'giraffe',
    27: 'backpack',     28: 'umbrella',     31: 'handbag',     32: 'tie',
    33: 'suitcase',     34: 'frisbee',       35: 'skis',        36: 'snowboard',
    37: 'sports ball',  38: 'kite',          39: 'baseball bat', 40: 'baseball glove',
    41: 'skateboard',   42: 'surfboard',     43: 'tennis racket', 44: 'bottle',
    46: 'wine glass',   47: 'cup',           48: 'fork',         49: 'knife',
    50: 'spoon',        51: 'bowl',          52: 'banana',       53: 'apple',
    54: 'sandwich',     55: 'orange',        56: 'broccoli',     57: 'carrot',
    58: 'hot dog',      59: 'pizza',         60: 'donut',        61: 'cake',
    62: 'chair',        63: 'couch',         64: 'potted plant', 65: 'bed',
    67: 'dining table', 70: 'toilet',        72: 'tv',           73: 'laptop',
    74: 'mouse',        75: 'remote',        76: 'keyboard',     77: 'cell phone',
    78: 'microwave',    79: 'oven',          80: 'toaster',      81: 'sink',
    82: 'refrigerator', 84: 'book',          85: 'clock',        86: 'vase',
    87: 'scissors',     88: 'teddy bear',    89: 'hair drier',   90: 'toothbrush'
}

# COCO类别ID -> 连续标签 [0, 79]
mscoco_category2label = {k: i for i, k in enumerate(mscoco_category2name.keys())}
# 连续标签 [0, 79] -> COCO类别ID
mscoco_label2category = {v: k for k, v in mscoco_category2label.items()}
