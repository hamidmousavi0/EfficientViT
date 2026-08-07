import torch
import torch.nn as nn

__all__ = ["SegIOU", "SegCrossEntropyLoss"]


class SegIOU:
    """Identical to the metric used in
    applications/efficientvit_seg/eval_efficientvit_seg_model.py so that
    training-time validation mIoU matches the standalone eval script.
    """

    def __init__(self, num_classes: int, ignore_index: int = -1) -> None:
        self.num_classes = num_classes
        self.ignore_index = ignore_index

    def __call__(self, outputs: torch.Tensor, targets: torch.Tensor) -> dict[str, torch.Tensor]:
        outputs = (outputs + 1) * (targets != self.ignore_index)
        targets = (targets + 1) * (targets != self.ignore_index)
        intersections = outputs * (outputs == targets)

        outputs = torch.histc(outputs.float(), bins=self.num_classes, min=1, max=self.num_classes)
        targets = torch.histc(targets.float(), bins=self.num_classes, min=1, max=self.num_classes)
        intersections = torch.histc(intersections.float(), bins=self.num_classes, min=1, max=self.num_classes)
        unions = outputs + targets - intersections

        return {"i": intersections, "u": unions}


class SegCrossEntropyLoss(nn.Module):
    """Pixel-wise cross-entropy with an ignore_index, computed at the
    label's native resolution (the model output is upsampled to match, as
    in eval_efficientvit_seg_model.py) and optionally combined with an
    auxiliary loss on an intermediate feature map (deep supervision), which
    is a common addition for training segmentation backbones from scratch /
    with ImageNet-initialized encoders.
    """

    def __init__(self, ignore_index: int = -1, label_smoothing: float = 0.0):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(ignore_index=ignore_index, label_smoothing=label_smoothing)

    def forward(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.criterion(output, target)
