import argparse
import os
from copy import deepcopy
from eval_efficientvit_seg_model import ADE20KDataset, CityscapesDataset, Resize, ToTensor, get_canvas
import cv2
import matplotlib.pyplot as plt
import numpy as np 
import tensorrt as trt
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import yaml
from torch2trt import TRTModule
from PIL import Image
import math
from efficientvit.models.utils import resize
###  python assets/onnx_export.py --export_path assets/export_models/efficientvit_seg_l2_cityscapes_r1024x2048.onnx --task seg --model efficientvit-seg-l2-cityscapes --resolution 1024 2048 --bs 1
### TensorRT-10.16.1.11/bin/trtexec --onnx=assets/export_models/onnx/efficientvit_seg_l2_cityscapes_r1024x2048.onnx --saveEngine=assets/export_models/tensorrt/model.engine
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path", type=str, default="assets/fig/city.png")
    parser.add_argument("--dataset", type=str, default="cityscapes", choices=["cityscapes", "ade20k"])
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--crop_size", type=int, default=1024)
    parser.add_argument("--model", type=str, default="efficientvit-seg-l2-cityscapes")
    parser.add_argument("--model_engine", type=str, required=True, help="TRT engine.")
    parser.add_argument("--weight_url", type=str, default=None)
    parser.add_argument("--output_path", type=str, default=".demo/efficientvit_seg_demo.png")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    image = np.array(Image.open(args.image_path).convert("RGB"))
    data = image
    if args.dataset == "cityscapes":
        transform = transforms.Compose(
            [
                Resize((args.crop_size, args.crop_size * 2)),
                ToTensor(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        class_colors = CityscapesDataset.class_colors
    elif args.dataset == "ade20k":
        h, w = image.shape[:2]
        if h < w:
            th = args.crop_size
            tw = math.ceil(w / h * th / 32) * 32
        else:
            tw = args.crop_size
            th = math.ceil(h / w * tw / 32) * 32
        if th != h or tw != w:
            data = cv2.resize(
                image,
                dsize=(2048, 1024),
                interpolation=cv2.INTER_CUBIC,
            )

        transform = transforms.Compose(
            [
                ToTensor(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        class_colors = ADE20KDataset.class_colors
    else:
        raise NotImplementedError
    data = transform({"data": data, "label": np.ones_like(data)})["data"]
    with trt.Logger() as logger, trt.Runtime(logger) as runtime:
        with open(args.model_engine, "rb") as f:
            engine_bytes = f.read()
        engine = runtime.deserialize_cuda_engine(engine_bytes)
    trt_model = TRTModule(
    engine=engine,
    input_names=["input.1"],
    output_names=["2141"])
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        print(i, name, engine.get_tensor_mode(name), engine.get_tensor_shape(name))
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    with torch.inference_mode():
        data = torch.unsqueeze(data, dim=0).cuda()
        output = trt_model(data)
        # resize the output to match the shape of the mask
        if output.shape[-2:] != image.shape[:2]:
            output = resize(output, size=image.shape[:2])
        output = torch.argmax(output, dim=1).cpu().numpy()[0]
        canvas = get_canvas(image, output, class_colors)
        canvas = Image.fromarray(canvas).save(args.output_path)




