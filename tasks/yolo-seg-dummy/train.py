"""Dummy segmentation model: fine-tunes YOLO11n-seg on coco8-seg and logs to MLflow."""

import argparse
from pathlib import Path

from ultralytics import YOLO, settings

from solo_ml_common import data_dir, start_run

TASK = "yolo-seg-dummy"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--model", default="yolo11n-seg.pt")
    parser.add_argument("--data", default="coco8-seg.yaml")
    args = parser.parse_args()

    # Datasets go to the shared data folder; MLflow logging is built into Ultralytics
    # and reuses the run started below.
    settings.update({"datasets_dir": str(data_dir()), "mlflow": True, "sync": False})

    with start_run(TASK, {"solo_args": vars(args)}):
        model = YOLO(args.model)
        model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            project=str(Path("runs").resolve()),
            name="train",
            exist_ok=True,
            workers=2,
        )


if __name__ == "__main__":
    main()
