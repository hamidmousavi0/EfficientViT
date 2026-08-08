"""Extracts backbone-only weights from an EfficientViT-Cls checkpoint so they
can be loaded into an EfficientViT-Seg model's backbone via
`efficientvit.apps.setup.init_model(..., backbone_init_from=...)`.

Following the paper's setup ("The backbone is initialized with weights
pretrained on ImageNet and the head is initialized randomly"), segmentation
training starts from an ImageNet-pretrained EfficientViT-Cls backbone.
EfficientViT-Cls and EfficientViT-Seg checkpoints both store weights under a
top-level `backbone.*` prefix (see efficientvit/models/efficientvit/{cls,seg}.py),
so we simply strip that prefix.

Usage:
    python applications/efficientvit_seg/extract_backbone_weight.py \
        --input assets/checkpoints/efficientvit_cls/efficientvit_b1_r224.pt \
        --output assets/checkpoints/efficientvit_seg/efficientvit_b1_backbone.pt
"""

import argparse
import os
import sys

import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(BASE_DIR))
sys.path.append(ROOT_DIR)

from efficientvit.models.utils import get_submodule_weights, load_state_dict_from_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True, help="EfficientViT-Cls checkpoint (.pt)")
    parser.add_argument("--output", type=str, required=True, help="Output path for the backbone-only checkpoint")
    args = parser.parse_args()

    state_dict = load_state_dict_from_file(args.input)
    backbone_state_dict = get_submodule_weights(state_dict, "backbone.")
    if len(backbone_state_dict) == 0:
        raise ValueError(f"No keys starting with 'backbone.' found in {args.input}; is this a cls checkpoint?")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    torch.save(backbone_state_dict, args.output)
    print(f"Saved {len(backbone_state_dict)} backbone tensors to {args.output}")


if __name__ == "__main__":
    main()
