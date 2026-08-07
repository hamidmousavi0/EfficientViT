import argparse
import os
import sys

import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
sys.path.append(ROOT_DIR)

from efficientvit.apps.utils import export_onnx,export_onnx_simple
from efficientvit.models.utils import val2tuple
from efficientvit.seg_model_zoo import create_efficientvit_seg_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--export_path", type=str, default="assets/export_models/onnx/efficientvit_seg_l2_cityscapes_r1024x2048.onnx")
    parser.add_argument("--task", type=str, default="seg", choices=["cls", "seg"])
    parser.add_argument("--model", type=str, default="efficientvit-seg-l2-cityscapes")
    parser.add_argument("--resolution", type=int, nargs="+", default=(1024,2048))
    parser.add_argument("--bs", help="batch size", type=int, default=1)
    parser.add_argument("--op_set", type=int, default=18)

    args = parser.parse_args()

    resolution = val2tuple(args.resolution, 2)
    # if args.task == "cls":
    #     model = create_efficientvit_cls_model(name=args.model, pretrained=False)
    if args.task == "seg":
        model = create_efficientvit_seg_model(name=args.model, pretrained=True, weight_url=None)
    else:
        raise NotImplementedError

    dummy_input = torch.rand((args.bs, 3, *resolution))
    export_onnx(model, args.export_path, dummy_input, simplify=False, opset=args.op_set)


if __name__ == "__main__":
    main()
