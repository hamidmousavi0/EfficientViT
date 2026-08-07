import argparse
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(BASE_DIR))
sys.path.append(ROOT_DIR)

from efficientvit.apps import setup
from efficientvit.apps.utils import dump_config, parse_unknown_args
from efficientvit.seg_model_zoo import create_efficientvit_seg_model
from efficientvit.segcore.data_provider import ADE20KDataProvider, CityscapesDataProvider
from efficientvit.segcore.trainer import SegRunConfig, SegTrainer

parser = argparse.ArgumentParser()
parser.add_argument("config", metavar="FILE", help="config file")
parser.add_argument("--path", type=str, metavar="DIR", help="run directory")
parser.add_argument("--gpu", type=str, default=None)  # used in single machine experiments
parser.add_argument("--manual_seed", type=int, default=0)
parser.add_argument("--resume", action="store_true")
parser.add_argument("--amp", type=str, choices=["fp32", "fp16", "bf16"], default="fp32")

# initialization
parser.add_argument("--rand_init", type=str, default="trunc_normal@0.02")
parser.add_argument("--last_gamma", type=float, default=0)

parser.add_argument("--save_freq", type=int, default=1)


def main():
    # parse args
    args, opt = parser.parse_known_args()
    opt = parse_unknown_args(opt)

    # setup gpu and distributed training
    setup.setup_dist_env(args.gpu)

    # setup path, update args, and save args to path
    os.makedirs(args.path, exist_ok=True)
    dump_config(args.__dict__, os.path.join(args.path, "args.yaml"))

    # setup random seed
    setup.setup_seed(args.manual_seed, args.resume)

    # setup exp config
    config = setup.setup_exp_config(args.config, recursive=True, opt_args=opt)

    # save exp config
    setup.save_exp_config(config, args.path)

    # setup data provider
    data_provider = setup.setup_data_provider(
        config, [CityscapesDataProvider, ADE20KDataProvider], is_distributed=True
    )

    # setup run config
    run_config = setup.setup_run_config(config, SegRunConfig)

    # setup model: backbone architecture is picked via net_config.name
    # (e.g. "efficientvit-seg-b1-cityscapes"), which also fixes n_classes/head
    # to match the chosen dataset (see efficientvit/seg_model_zoo.py).
    model = create_efficientvit_seg_model(config["net_config"]["name"], pretrained=False)

    # setup trainer
    trainer = SegTrainer(
        path=args.path,
        model=model,
        data_provider=data_provider,
    )
    # initialization: random-init everything, then optionally overwrite the
    # backbone with ImageNet-pretrained weights (paper: "The backbone is
    # initialized with weights pretrained on ImageNet and the head is
    # initialized randomly"). Use extract_backbone_weight.py to produce a
    # backbone-only checkpoint from an EfficientViT-Cls checkpoint.
    setup.init_model(
        trainer.network,
        backbone_init_from=config["net_config"].get("backbone_init_from", None),
        rand_init=args.rand_init,
        last_gamma=args.last_gamma,
    )

    # prep for training (no EMA for segmentation training by default)
    trainer.prep_for_training(run_config, ema_decay=config.get("ema_decay", None), amp=args.amp)

    # resume
    if args.resume:
        trainer.load_model()
        trainer.data_provider = setup.setup_data_provider(
            config, [CityscapesDataProvider, ADE20KDataProvider], is_distributed=True
        )
    else:
        trainer.sync_model()

    # launch training
    trainer.train(save_freq=args.save_freq)


if __name__ == "__main__":
    main()
