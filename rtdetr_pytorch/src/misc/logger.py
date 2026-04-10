"""
日志记录工具模块

提供训练过程中的指标跟踪和日志记录功能。

主要功能：
    1. 滑动窗口平均：SmoothedValue类
    2. 指标日志：MetricLogger类
    3. 分布式同步：多进程间指标同步
    4. 数据收集：all_gather收集各进程数据

参考：
    - DETR: https://github.com/facebookresearch/detr
    - PyTorch Vision: https://github.com/pytorch/vision

作者: lyuwenyu
"""

import time
import pickle
import datetime
from collections import defaultdict, deque
from typing import Dict

import torch
import torch.distributed as tdist

from .dist import is_dist_available_and_initialized, get_world_size


class SmoothedValue(object):
    """
    滑动窗口指标跟踪器

    跟踪一系列值，并提供滑动窗口平均值和全局平均值的访问。

    主要用途：
    - 跟踪训练损失（如每10次迭代的平均损失）
    - 跟踪推理时间
    - 提供平滑后的指标值

    Attributes:
        deque: 双端队列，存储滑动窗口内的值
        total: 累计总和
        count: 累计计数
        fmt: 格式化字符串
    """

    def __init__(self, window_size=20, fmt=None):
        """
        初始化滑动窗口跟踪器

        Args:
            window_size: 滑动窗口大小，默认20
            fmt: 格式化字符串，默认 "{median:.4f} ({global_avg:.4f})"
        """
        if fmt is None:
            fmt = "{median:.4f} ({global_avg:.4f})"
        self.deque = deque(maxlen=window_size)  # 固定大小的双端队列
        self.total = 0.0       # 累计总和
        self.count = 0         # 累计计数
        self.fmt = fmt

    def update(self, value, n=1):
        """
        更新指标值

        Args:
            value: 新值
            n: 权重（默认为1），用于批量更新的计数
        """
        self.deque.append(value)
        self.count += n
        self.total += value * n

    def synchronize_between_processes(self):
        """
        分布式训练时同步各进程的统计量

        Warning: 不同步deque，只同步total和count
        """
        if not is_dist_available_and_initialized():
            return

        # 收集count和total到cuda张量
        t = torch.tensor([self.count, self.total], dtype=torch.float64, device='cuda')
        tdist.barrier()
        tdist.all_reduce(t)
        t = t.tolist()
        self.count = int(t[0])
        self.total = t[1]

    @property
    def median(self):
        """
        滑动窗口内中位数

        Returns:
            窗口内值的中位数
        """
        d = torch.tensor(list(self.deque))
        return d.median().item()

    @property
    def avg(self):
        """
        滑动窗口内平均值

        Returns:
            窗口内值的平均
        """
        d = torch.tensor(list(self.deque), dtype=torch.float32)
        return d.mean().item()

    @property
    def global_avg(self):
        """
        全局平均值（所有更新值的平均）

        Returns:
            全局平均
        """
        return self.total / self.count if self.count > 0 else 0.0

    @property
    def max(self):
        """
        滑动窗口内最大值

        Returns:
            窗口内最大值
        """
        return max(self.deque)

    @property
    def value(self):
        """
        最新值

        Returns:
            最近一次更新的值
        """
        return self.deque[-1]

    def __str__(self):
        """
        格式化输出

        Returns:
            格式化后的字符串
        """
        return self.fmt.format(
            median=self.median,
            avg=self.avg,
            global_avg=self.global_avg,
            max=self.max,
            value=self.value)


def all_gather(data):
    """
    收集所有进程的数据

    将各进程的数据收集到列表中，支持任意可pickle的数据类型。
    与dist.py的区别：这里使用Tensor序列化方式。

    Args:
        data: 任意可序列化数据

    Returns:
        list: 各进程数据的列表
    """
    world_size = get_world_size()
    if world_size == 1:
        return [data]

    # 将数据序列化为Tensor
    buffer = pickle.dumps(data)
    storage = torch.ByteStorage.from_buffer(buffer)
    tensor = torch.ByteTensor(storage).to("cuda")

    # 获取各进程的tensor大小
    local_size = torch.tensor([tensor.numel()], device="cuda")
    size_list = [torch.tensor([0], device="cuda") for _ in range(world_size)]
    tdist.all_gather(size_list, local_size)
    size_list = [int(size.item()) for size in size_list]
    max_size = max(size_list)

    # 填充tensor到相同大小（torch all_gather不支持不同形状）
    tensor_list = []
    for _ in size_list:
        tensor_list.append(torch.empty((max_size,), dtype=torch.uint8, device="cuda"))
    if local_size != max_size:
        padding = torch.empty(size=(max_size - local_size,), dtype=torch.uint8, device="cuda")
        tensor = torch.cat((tensor, padding), dim=0)
    tdist.all_gather(tensor_list, tensor)

    # 反序列化
    data_list = []
    for size, tensor in zip(size_list, tensor_list):
        buffer = tensor.cpu().numpy().tobytes()[:size]
        data_list.append(pickle.loads(buffer))

    return data_list


def reduce_dict(input_dict, average=True) -> Dict[str, torch.Tensor]:
    """
    归并字典中的张量

    分布式训练中，将所有进程的字典按key对齐后，
    对value进行all-reduce操作。

    Args:
        input_dict: 要归并的字典
        average: 是否取平均（True=平均，False=求和）

    Returns:
        归并后的字典
    """
    world_size = get_world_size()
    if world_size < 2:
        return input_dict

    with torch.no_grad():
        names, values = [], []
        # 按key排序保证各进程顺序一致
        for k in sorted(input_dict.keys()):
            names.append(k)
            values.append(input_dict[k])

        values = torch.stack(values, dim=0)
        tdist.all_reduce(values)

        if average:
            values /= world_size

        reduced_dict = {k: v for k, v in zip(names, values)}
    return reduced_dict


class MetricLogger(object):
    """
    指标日志记录器

    管理多个SmoothedValue跟踪器，提供统一的接口：
    - 更新指标：update(loss=0.5, acc=0.9)
    - 打印状态：__str__输出格式化的指标
    - 分布式同步：synchronize_between_processes
    - 迭代日志：log_every

    使用示例：
        logger = MetricLogger(delimiter="\t")
        logger.add_meter('loss', SmoothedValue())
        for data in logger.log_every(dataloader, 10):
            loss = train_step(data)
            logger.update(loss=loss)
            print(logger)
    """

    def __init__(self, delimiter="\t"):
        """
        初始化指标日志记录器

        Args:
            delimiter: 指标分隔符，默认制表符
        """
        self.meters = defaultdict(SmoothedValue)  # 自动创建默认的SmoothedValue
        self.delimiter = delimiter

    def update(self, **kwargs):
        """
        更新指标

        Args:
            **kwargs: 指标名=值对
        """
        for k, v in kwargs.items():
            if isinstance(v, torch.Tensor):
                v = v.item()  # 提取标量值
            assert isinstance(v, (float, int))
            self.meters[k].update(v)

    def __getattr__(self, attr):
        """
        动态属性访问

        支持直接访问meter：logger.loss 相当于 logger.meters['loss']
        """
        if attr in self.meters:
            return self.meters[attr]
        if attr in self.__dict__:
            return self.__dict__[attr]
        raise AttributeError("'{}' object has no attribute '{}'".format(
            type(self).__name__, attr))

    def __str__(self):
        """
        格式化输出所有指标

        Returns:
            如 "loss: 0.1234 (0.2345)\tacc: 0.9876 (0.9890)"
        """
        loss_str = []
        for name, meter in self.meters.items():
            loss_str.append("{}: {}".format(name, str(meter)))
        return self.delimiter.join(loss_str)

    def synchronize_between_processes(self):
        """
        分布式训练时同步所有meter的统计量
        """
        for meter in self.meters.values():
            meter.synchronize_between_processes()

    def add_meter(self, name, meter):
        """
        添加新的meter

        Args:
            name: meter名称
            meter: SmoothedValue实例
        """
        self.meters[name] = meter

    def log_every(self, iterable, print_freq, header=None):
        """
        迭代器包装：每次迭代后打印状态

        Args:
            iterable: 数据迭代器
            print_freq: 打印频率（每print_freq次迭代打印一次）
            header: 日志头部前缀

        Yields:
            iterable的每个元素

        输出格式：
            [0/100]\teta: 0:01:23\tloss: 0.1234 (0.2345)\ttime: 0.5678\tdata: 0.1234\tmax mem: 2048.0
        """
        i = 0
        if not header:
            header = ''

        start_time = time.time()
        end = time.time()
        iter_time = SmoothedValue(fmt='{avg:.4f}')
        data_time = SmoothedValue(fmt='{avg:.4f}')

        # 计算迭代器长度的显示宽度
        space_fmt = ':' + str(len(str(len(iterable)))) + 'd'

        # 构建日志格式字符串
        if torch.cuda.is_available():
            log_msg = self.delimiter.join([
                header,
                '[{0' + space_fmt + '}/{1}]',
                'eta: {eta}',
                '{meters}',
                'time: {time}',
                'data: {data}',
                'max mem: {memory:.0f}'
            ])
        else:
            log_msg = self.delimiter.join([
                header,
                '[{0' + space_fmt + '}/{1}]',
                'eta: {eta}',
                '{meters}',
                'time: {time}',
                'data: {data}'
            ])

        MB = 1024.0 * 1024.0

        for obj in iterable:
            data_time.update(time.time() - end)
            yield obj  # 返回数据
            iter_time.update(time.time() - end)

            # 定期打印或最后打印
            if i % print_freq == 0 or i == len(iterable) - 1:
                eta_seconds = iter_time.global_avg * (len(iterable) - i)
                eta_string = str(datetime.timedelta(seconds=int(eta_seconds)))

                if torch.cuda.is_available():
                    print(log_msg.format(
                        i, len(iterable), eta=eta_string,
                        meters=str(self),
                        time=str(iter_time), data=str(data_time),
                        memory=torch.cuda.max_memory_allocated() / MB))
                else:
                    print(log_msg.format(
                        i, len(iterable), eta=eta_string,
                        meters=str(self),
                        time=str(iter_time), data=str(data_time)))

            i += 1
            end = time.time()

        # 打印总时间
        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print('{} Total time: {} ({:.4f} s / it)'.format(
            header, total_time_str, total_time / len(iterable)))
