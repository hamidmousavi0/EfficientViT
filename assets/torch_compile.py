import argparse
import os
import sys
import torch
torch._logging.set_logs(graph_code=True)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
sys.path.append(ROOT_DIR)

from efficientvit.models.utils import val2tuple
from efficientvit.seg_model_zoo import create_efficientvit_seg_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--export_path", type=str)
    parser.add_argument("--task", type=str, default="cls", choices=["cls", "seg"])
    parser.add_argument("--model", type=str, default="efficientvit-l2")
    parser.add_argument("--resolution", type=int, nargs="+", default=224)
    parser.add_argument("--bs", help="batch size", type=int, default=16)
    parser.add_argument("--op_set", type=int, default=11)

    args = parser.parse_args()

    resolution = val2tuple(args.resolution, 2)
    # if args.task == "cls":
    #     model = create_efficientvit_cls_model(name=args.model, pretrained=False)
    if args.task == "seg":
        model = create_efficientvit_seg_model(name=args.model, pretrained=False)
    else:
        raise NotImplementedError



if __name__ == "__main__":
    main()
