"""Segments every image in dataset/ with SAM 3, one text prompt per object class.

Writes the raw results (masks, boxes, scores, labels) to segmentations/ in the format
described in sam3_output.py; overlay.py draws them over the images afterwards. Images that
already have a result are skipped, so a requeued job carries on where it stopped.

The SAM 3 weights on Hugging Face are gated: accept the license on the model page and put
an access token in HF_TOKEN (on the cluster: ~/.config/solo-ml/env).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import mlflow
import numpy as np
import torch
from solo_ml_common import start_run
from transformers import Sam3Model, Sam3Processor

from sam3_output import INDEX, Segmentation, find_images, open_image, result_path, save

TASK = "sam3-segment"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--out", type=Path, default=Path("segmentations"))
    parser.add_argument(
        "--prompt",
        dest="prompts",
        action="append",
        help="text prompt, one object class (repeat for more classes)",
    )
    parser.add_argument("--model", default="facebook/sam3")
    parser.add_argument("--threshold", type=float, default=0.5, help="minimum instance score")
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--batch", type=int, default=2, help="images per forward pass")
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    parser.add_argument("--overwrite", action="store_true", help="redo images that have results")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be at least 1")
    if not args.prompts:
        parser.error("give at least one --prompt")
    if len(set(args.prompts)) != len(args.prompts):
        parser.error("--prompt values must be different")
    return args


def load_model(name: str, device: torch.device, dtype: torch.dtype):
    try:
        processor = Sam3Processor.from_pretrained(name)
        model = Sam3Model.from_pretrained(name, dtype=dtype).to(device).eval()
    except OSError as err:
        text = str(err)
        if any(hint in text for hint in ("gated", "401", "403", "authenticated")):
            sys.exit(
                f"Could not download {name}: the weights are gated.\n"
                f"Accept the license on https://huggingface.co/{name} and set HF_TOKEN "
                "(on the cluster in ~/.config/solo-ml/env).\n"
                f"{text}"
            )
        raise
    return model, processor


@torch.inference_mode()
def segment_batch(model, processor, images, prompts, args, device, dtype) -> list[Segmentation]:
    inputs = processor(images=[image for _, image in images], return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device, dtype)
    sizes = inputs["original_sizes"].tolist()
    # The image encoder is the expensive part: run it once, then once per prompt the decoder.
    vision = model.get_vision_features(pixel_values=pixel_values)
    text = processor(text=prompts, return_tensors="pt").to(device)
    batch = len(images)

    found: list[list[tuple[int, dict]]] = [[] for _ in images]
    for label in range(len(prompts)):
        outputs = model(
            vision_embeds=vision,
            input_ids=text["input_ids"][label : label + 1].expand(batch, -1),
            attention_mask=text["attention_mask"][label : label + 1].expand(batch, -1),
        )
        results = processor.post_process_instance_segmentation(
            outputs,
            threshold=args.threshold,
            mask_threshold=args.mask_threshold,
            target_sizes=sizes,
        )
        for i, result in enumerate(results):
            found[i].append((label, result))

    segs = []
    for (name, _), size, per_prompt in zip(images, sizes, found):
        masks, boxes, scores, labels = [], [], [], []
        for label, result in per_prompt:
            n = len(result["scores"])
            masks.append(result["masks"].bool().cpu().numpy().reshape(n, *size))
            boxes.append(result["boxes"].float().cpu().numpy().reshape(n, 4))
            scores.append(result["scores"].float().cpu().numpy())
            labels.append(np.full(n, label, dtype=np.int16))
        segs.append(
            Segmentation(
                image=name,
                masks=np.concatenate(masks),
                boxes=np.concatenate(boxes),
                scores=np.concatenate(scores),
                labels=np.concatenate(labels),
                prompts=list(prompts),
                size=(int(size[0]), int(size[1])),
            )
        )
    return segs


def is_done(out: Path, image: str, settings: str) -> bool:
    """True if the image already has a result made with the same settings (a requeued job)."""
    path = result_path(out, image)
    if not path.exists():
        return False
    try:
        with np.load(path) as data:
            return "settings" in data and str(data["settings"]) == settings
    except (OSError, ValueError, KeyError):
        return False


def metric_name(index: int, prompt: str) -> str:
    # The index keeps "goal post" and "goal-post" apart.
    return f"instances_{index}_" + re.sub(r"[^A-Za-z0-9_]+", "_", prompt).strip("_").lower()


def main() -> None:
    args = parse_args()
    dataset = args.dataset.resolve()
    out = args.out.resolve()
    images = find_images(dataset)
    if not images:
        sys.exit(f"No images in {dataset}. Put them in the task's dataset/ folder.")
    # Everything that changes the result: a requeue skips only images made with these.
    settings = json.dumps(
        {
            "model": args.model,
            "prompts": args.prompts,
            "threshold": args.threshold,
            "mask_threshold": args.mask_threshold,
            "dtype": args.dtype,
        },
        sort_keys=True,
    )
    todo = [name for name in images if args.overwrite or not is_done(out, name, settings)]
    print(f"[sam3] {len(images)} image(s) in {dataset}, {len(todo)} to segment", flush=True)
    print(f"[sam3] prompts: {', '.join(args.prompts)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, args.dtype)
    params = {
        "model": args.model,
        "prompts": " | ".join(args.prompts),
        "threshold": args.threshold,
        "mask_threshold": args.mask_threshold,
        "batch": args.batch,
        "dtype": args.dtype,
        "images": len(images),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / INDEX).write_text(
        json.dumps({**params, "prompts": args.prompts, "images": images}, indent=2) + "\n"
    )

    with start_run(TASK, params):
        if not todo:
            print("[sam3] every image already has a result, use --overwrite to redo them")
            return
        model, processor = load_model(args.model, device, dtype)
        print(f"[sam3] {args.model} on {device} ({args.dtype})", flush=True)
        counts = np.zeros(len(args.prompts), dtype=np.int64)
        started = time.monotonic()
        done = 0
        for first in range(0, len(todo), args.batch):
            names = todo[first : first + args.batch]
            batch = [(name, open_image(dataset / name)) for name in names]
            for seg in segment_batch(model, processor, batch, args.prompts, args, device, dtype):
                save(out, seg, settings)
                counts += np.bincount(seg.labels, minlength=len(args.prompts))
                found = ", ".join(
                    f"{np.sum(seg.labels == i)} {p}" for i, p in enumerate(args.prompts)
                )
                print(f"[sam3] {seg.image}: {found}", flush=True)
            done += len(names)
            elapsed = time.monotonic() - started
            mlflow.log_metrics(
                {"images_done": done, "seconds_per_image": elapsed / done}, step=done
            )

        metrics = {"images_segmented": done, "instances": int(counts.sum())}
        metrics.update(
            {metric_name(i, p): int(c) for i, (p, c) in enumerate(zip(args.prompts, counts))}
        )
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(out / INDEX))
        print(f"[sam3] done: {metrics}", flush=True)


if __name__ == "__main__":
    main()
