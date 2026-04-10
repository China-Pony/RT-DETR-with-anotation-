"""
目标检测训练器模块

DetSolver是目标检测任务的训练器实现，继承自BaseSolver。

主要功能：
    1. 完整训练循环：多epoch训练
    2. 验证评估：在COCO数据集上评估模型
    3. Checkpoint保存：定期保存训练状态
    4. 最佳模型跟踪：记录最佳性能的模型

训练流程：
    1. 初始化训练器（调用BaseSolver.train()）
    2. 多epoch循环：
       - 训练一个epoch
       - 更新学习率
       - 保存checkpoint
       - 在验证集上评估
       - 记录日志

作者: lyuwenyu
"""

import time
import json
import datetime

import torch

from src.misc import dist
from src.data import get_coco_api_from_dataset

from .solver import BaseSolver
from .det_engine import train_one_epoch, evaluate


class DetSolver(BaseSolver):
    """
    目标检测训练器

    继承自BaseSolver，实现目标检测的完整训练和验证流程。

    主要职责：
        1. 多epoch训练循环
        2. EMA支持
        3. 混合精度训练支持
        4. 定期checkpoint保存
        5. COCO格式评估

    使用示例：
        cfg = YAMLConfig('configs/rtdetr_r50vd.yml')
        solver = TASKS['detection'](cfg)
        solver.fit()  # 开始训练
    """

    def fit(self, ):
        """
        执行完整训练流程

        训练流程：
            1. 打印训练开始信息
            2. 初始化训练组件
            3. 计算模型参数量
            4. 获取COCO数据集API（用于评估）
            5. 初始化最佳性能记录
            6. 多epoch训练循环：
                - 设置分布式采样器的epoch（保证数据 shuffle）
                - 训练一个epoch
                - 更新学习率
                - 保存checkpoint
                - 在验证集上评估
                - 记录日志
            7. 输出总训练时间
        """
        print("Start training")
        # 调用父类初始化
        self.train()

        args = self.cfg

        # 统计可训练参数量
        n_parameters = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print('number of params:', n_parameters)

        # 获取COCO数据集API，用于评估
        base_ds = get_coco_api_from_dataset(self.val_dataloader.dataset)

        # 最佳性能记录
        best_stat = {'epoch': -1, }

        # 记录开始时间
        start_time = time.time()

        # ============ 多epoch训练循环 ============
        for epoch in range(self.last_epoch + 1, args.epoches):
            # 分布式训练：设置采样器epoch，保证数据正确shuffle
            if dist.is_dist_available_and_initialized():
                self.train_dataloader.sampler.set_epoch(epoch)

            # 训练一个epoch
            train_stats = train_one_epoch(
                self.model,
                self.criterion,
                self.train_dataloader,
                self.optimizer,
                self.device,
                epoch,
                args.clip_max_norm,
                print_freq=args.log_step,
                ema=self.ema,
                scaler=self.scaler
            )

            # 更新学习率
            self.lr_scheduler.step()

            # ============ 保存Checkpoint ============
            if self.output_dir:
                checkpoint_paths = [self.output_dir / 'checkpoint.pth']

                # 每checkpoint_step个epoch额外保存一份
                if (epoch + 1) % args.checkpoint_step == 0:
                    checkpoint_paths.append(self.output_dir / f'checkpoint{epoch:04}.pth')

                # 主进程保存
                for checkpoint_path in checkpoint_paths:
                    dist.save_on_master(self.state_dict(epoch), checkpoint_path)

            # ============ 模型评估 ============
            # 使用EMA模型（如果有）
            module = self.ema.module if self.ema else self.model
            test_stats, coco_evaluator = evaluate(
                module,
                self.criterion,
                self.postprocessor,
                self.val_dataloader,
                base_ds,
                self.device,
                self.output_dir
            )

            # ============ 跟踪最佳模型 ============
            for k in test_stats.keys():
                if k in best_stat:
                    # 更新最佳epoch和性能
                    best_stat['epoch'] = epoch if test_stats[k][0] > best_stat[k] else best_stat['epoch']
                    best_stat[k] = max(best_stat[k], test_stats[k][0])
                else:
                    best_stat['epoch'] = epoch
                    best_stat[k] = test_stats[k][0]
            print('best_stat: ', best_stat)

            # ============ 记录日志 ============
            log_stats = {
                **{f'train_{k}': v for k, v in train_stats.items()},
                **{f'test_{k}': v for k, v in test_stats.items()},
                'epoch': epoch,
                'n_parameters': n_parameters
            }

            # 主进程写入日志
            if self.output_dir and dist.is_main_process():
                with (self.output_dir / "log.txt").open("a") as f:
                    f.write(json.dumps(log_stats) + "\n")

                # 保存评估结果
                if coco_evaluator is not None:
                    (self.output_dir / 'eval').mkdir(exist_ok=True)
                    if "bbox" in coco_evaluator.coco_eval:
                        filenames = ['latest.pth']
                        if epoch % 50 == 0:
                            filenames.append(f'{epoch:03}.pth')
                        for name in filenames:
                            torch.save(
                                coco_evaluator.coco_eval["bbox"].eval,
                                self.output_dir / "eval" / name
                            )

        # ============ 训练结束 ============
        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print('Training time {}'.format(total_time_str))


    def val(self, ):
        """
        执行验证流程

        在验证集上评估模型性能：
        1. 初始化评估组件
        2. 加载checkpoint（如果有指定）
        3. 在验证集上评估
        4. 保存评估结果
        """
        self.eval()

        # 获取COCO数据集API
        base_ds = get_coco_api_from_dataset(self.val_dataloader.dataset)

        # 使用EMA模型（如果有）
        module = self.ema.module if self.ema else self.model

        # 执行评估
        test_stats, coco_evaluator = evaluate(
            module,
            self.criterion,
            self.postprocessor,
            self.val_dataloader,
            base_ds,
            self.device,
            self.output_dir
        )

        # 保存评估结果
        if self.output_dir:
            dist.save_on_master(
                coco_evaluator.coco_eval["bbox"].eval,
                self.output_dir / "eval.pth"
            )

        return
