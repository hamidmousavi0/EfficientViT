import argparse
import math
import os

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import sys
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(BASE_DIR))
sys.path.append(ROOT_DIR)
from PIL import Image
from efficientvit.seg_model_zoo import create_efficientvit_seg_model
from eval_efficientvit_seg_model import (ADE20KDataset,
    CityscapesDataset,
    Resize,
    ToTensor,
    get_canvas,
)

from efficientvit.models.utils import resize

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--image_path",type=str,default="assets/fig/city.png")
    parser.add_argument("--dataset",type=str,default="cityscapes",choices=["cityscapes", "ade20k"])
    parser.add_argument("--gpu",type=str,default="0")
    parser.add_argument("--crop_size",type=int,default=1024)
    parser.add_argument("--model_onnx",type=str,required=True,help="ONNX model path")
    parser.add_argument("--output_path",type=str,default=".demo/efficientvit_seg_demo.png")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    image = np.array(Image.open(args.image_path).convert("RGB"))
    data = image
    if args.dataset == "cityscapes":
        transform = transforms.Compose(
            [
                Resize((args.crop_size, args.crop_size * 2)),
                ToTensor(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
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
                dsize=(tw, th),
                interpolation=cv2.INTER_CUBIC,
            )

        transform = transforms.Compose(
            [
                ToTensor(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

        class_colors = ADE20KDataset.class_colors

    else:
        raise NotImplementedError

    data = transform(
        {
            "data": data,
            "label": np.ones_like(data)
        }
    )["data"]

    data = torch.unsqueeze(data, dim=0)

    input_tensor = data.cpu().numpy().astype(np.float32)

    print("Input shape:", input_tensor.shape)

    providers = [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]

    session = ort.InferenceSession(
        args.model_onnx,
        providers=providers,
    )


    print("\nInputs:")
    for inp in session.get_inputs():
        print(inp.name, inp.shape, inp.type)

    print("\nOutputs:")
    for out in session.get_outputs():
        print(out.name, out.shape, out.type)


    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    outputs = session.run(
        [output_name],
        {
            input_name: input_tensor
        }
    )

    output = outputs[0]

    print("\nOutput shape:", output.shape)


    output = torch.from_numpy(output)

    if output.shape[-2:] != image.shape[:2]:
        output = resize(output, size=image.shape[:2])


    output = torch.argmax(output, dim=1).cpu().numpy()[0]

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    canvas = get_canvas(
        image,
        output,
        class_colors,
    )

    os.makedirs(
        os.path.dirname(args.output_path),
        exist_ok=True,
    )

    Image.fromarray(canvas).save(args.output_path)

    print(f"\nSaved output to: {args.output_path}")
    torch_model = create_efficientvit_seg_model("efficientvit-seg-l2-cityscapes", weight_url=None).cpu()
    torch_model.eval()
    torch_outputs = torch_model(data)
    onnx_output = torch.from_numpy(outputs[0])

    print("torch shape:", torch_outputs.shape)
    print("onnx shape:", onnx_output.shape)

    print("torch min/max:", torch_outputs.min(), torch_outputs.max())
    print("onnx min/max:", onnx_output.min(), onnx_output.max())

    diff = torch.abs(torch_outputs - onnx_output)

    print("mean abs diff:", diff.mean())
    print("max abs diff:", diff.max())

    torch.testing.assert_close(
        torch_outputs,
        onnx_output,
        rtol=1e-3,
        atol=1e-3,
    )