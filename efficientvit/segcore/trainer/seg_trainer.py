import sys
from typing import Any, Optional

import torch
import torch.nn as nn
from tqdm import tqdm

from efficientvit.apps.trainer import Trainer
from efficientvit.apps.utils import AverageMeter, is_master
from efficientvit.models.utils import list_join, resize
from efficientvit.segcore.trainer.utils import SegCrossEntropyLoss, SegIOU

__all__ = ["SegTrainer"]


class SegTrainer(Trainer):
    def __init__(
        self,
        path: str,
        model: nn.Module,
        data_provider,
    ) -> None:
        super().__init__(
            path=path,
            model=model,
            data_provider=data_provider,
        )
        self.test_criterion = SegCrossEntropyLoss(ignore_index=data_provider.ignore_index)
        self.iou_metric = SegIOU(data_provider.n_classes, ignore_index=data_provider.ignore_index)

    """ validate: single full-resolution pass computing pixel-accuracy-free mIoU,
    matching applications/efficientvit_seg/eval_efficientvit_seg_model.py.
    Segmentation is normally evaluated at a fixed resolution rather than the
    multi-res protocol used for classification, so we override `validate`
    directly instead of relying on Trainer.multires_validate. """

    def _validate(self, model, data_loader, epoch: int) -> dict[str, Any]:
        val_loss = AverageMeter()
        val_interaction = AverageMeter()
        val_union = AverageMeter()

        with torch.no_grad():
            with tqdm(
                total=len(data_loader),
                desc=f"Validate Epoch #{epoch + 1}",
                disable=not is_master(),
                file=sys.stdout,
            ) as t:
                for feed_dict in data_loader:
                    images = feed_dict["data"].cuda()
                    masks = feed_dict["label"].cuda()

                    output = model(images)
                    if output.shape[-2:] != masks.shape[-2:]:
                        output = resize(output, size=masks.shape[-2:])
                    loss = self.test_criterion(output, masks)

                    pred = torch.argmax(output, dim=1)
                    stats = self.iou_metric(pred, masks)

                    val_loss.update(loss, images.shape[0])
                    val_interaction.update(stats["i"])
                    val_union.update(stats["u"])

                    miou = (val_interaction.sum / val_union.sum).cpu().mean().item() * 100

                    t.set_postfix(
                        {
                            "loss": val_loss.avg,
                            "mIoU": miou,
                            "#samples": val_loss.get_count(),
                            "bs": images.shape[0],
                            "res": images.shape[2:],
                        }
                    )
                    t.update()

        miou = (val_interaction.sum / val_union.sum).cpu().mean().item() * 100
        return {
            "val_miou": miou,
            "val_loss": val_loss.avg,
        }

    def validate(self, model=None, data_loader=None, is_test=True, epoch=0) -> dict[str, Any]:
        model = self.eval_network if model is None else model
        if data_loader is None:
            data_loader = self.data_provider.test if is_test else self.data_provider.valid

        model.eval()
        return self._validate(model, data_loader, epoch)

    """ training """

    def before_step(self, feed_dict: dict[str, Any]) -> dict[str, Any]:
        feed_dict["data"] = feed_dict["data"].cuda()
        feed_dict["label"] = feed_dict["label"].cuda()
        return feed_dict

    def run_step(self, feed_dict: dict[str, Any]) -> dict[str, Any]:
        images = feed_dict["data"]
        masks = feed_dict["label"]

        with torch.autocast(device_type="cuda", dtype=self.amp_dtype, enabled=self.enable_amp):
            output = self.model(images)
            if output.shape[-2:] != masks.shape[-2:]:
                output = resize(output, size=masks.shape[-2:])
            loss = self.train_criterion(output, masks)
        self.scaler.scale(loss).backward()

        return {"loss": loss}

    def _train_one_epoch(self, epoch: int) -> dict[str, Any]:
        train_loss = AverageMeter()

        with tqdm(
            total=len(self.data_provider.train),
            desc=f"Train Epoch #{epoch + 1}",
            disable=not is_master(),
            file=sys.stdout,
        ) as t:
            for feed_dict in self.data_provider.train:
                # preprocessing
                feed_dict = self.before_step(feed_dict)
                # clear gradient
                self.optimizer.zero_grad()
                # forward & backward
                output_dict = self.run_step(feed_dict)
                # update: optimizer, lr_scheduler
                self.after_step()

                # update train metrics
                train_loss.update(output_dict["loss"], feed_dict["data"].shape[0])

                t.set_postfix(
                    {
                        "loss": train_loss.avg,
                        "bs": feed_dict["data"].shape[0],
                        "res": feed_dict["data"].shape[2:],
                        "lr": list_join(
                            sorted(set([group["lr"] for group in self.optimizer.param_groups])),
                            "#",
                            "%.1E",
                        ),
                        "progress": self.run_config.progress,
                    }
                )
                t.update()
        return {"train_loss": train_loss.avg}

    def train(self, save_freq: int = 1) -> None:
        self.train_criterion = SegCrossEntropyLoss(
            ignore_index=self.data_provider.ignore_index,
            label_smoothing=self.run_config.label_smooth,
        )

        for epoch in range(self.start_epoch, self.run_config.n_epochs + self.run_config.warmup_epochs):
            train_info_dict = self.train_one_epoch(epoch)
            # eval
            val_info_dict = self.validate(epoch=epoch)
            val_miou = val_info_dict["val_miou"]
            is_best = val_miou > self.best_val
            self.best_val = max(val_miou, self.best_val)

            # log
            val_log = self.run_config.epoch_format(epoch)
            val_log += f"\tval_miou={val_miou:.2f}({self.best_val:.2f})"
            val_log += f"\tval_loss={val_info_dict['val_loss']:.3f}"
            val_log += "\tTrain("
            for key, val in train_info_dict.items():
                val_log += f"{key}={val:.2E},"
            val_log += (
                f'lr={list_join(sorted(set([group["lr"] for group in self.optimizer.param_groups])), "#", "%.1E")})'
            )
            self.write_log(val_log, prefix="valid", print_log=False)

            # save model
            if (epoch + 1) % save_freq == 0 or is_best:
                self.save_model(
                    only_state_dict=False,
                    epoch=epoch,
                    model_name="model_best.pt" if is_best else "checkpoint.pt",
                )
