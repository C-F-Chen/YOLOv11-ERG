"""Train a three-class YOLO11n detector with the original RCL branch."""

import argparse

from ultralytics import YOLO
from rcl_trainer import RCLTrainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Ultralytics dataset YAML")
    parser.add_argument(
        "--model", default="yolo11n.yaml", help="YOLO11n YAML or checkpoint"
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None, help="cpu or one GPU index")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--rcl-start", type=int, default=51, help="First active epoch (zero-based)"
    )
    args = parser.parse_args()
    if args.batch < 2 or args.rcl_start < 0 or args.rcl_start >= args.epochs:
        parser.error("Use batch >= 2 and 0 <= rcl-start < epochs")
    if args.device and "," in args.device:
        parser.error("Select one device")
    RCLTrainer.start_epoch = args.rcl_start
    YOLO(args.model).train(
        trainer=RCLTrainer,
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        amp=False,
    )


if __name__ == "__main__":
    main()
