"""The on-disk format of the SAM 3 results, shared by segment.py and overlay.py.

For every image ``dataset/<path>`` the job writes ``segmentations/<path>.npz`` (the image's
file name plus ``.npz``, so ``a.jpg`` and ``a.png`` never collide) with:

* ``masks``   bool    (N, H, W)  one binary mask per instance, at the image's own size
* ``boxes``   float32 (N, 4)     x0, y0, x1, y1 in pixels
* ``scores``  float32 (N,)       SAM 3 confidence (detection score times presence score)
* ``labels``  int16   (N,)       index into ``prompts``: which text prompt found the instance
* ``prompts`` str     (P,)       the text prompts of the run, in order
* ``size``    int32   (2,)       height, width of the (EXIF-rotated) image
* ``settings`` str               JSON of the model, prompts and thresholds that made it

``segmentations/index.json`` lists the prompts, the settings and every image.

Load one result with ``load()``, or all of them with ``iter_results()``::

    from sam3_output import iter_results
    for seg in iter_results("segmentations"):
        print(seg.image, seg.masks.shape, [seg.prompts[i] for i in seg.labels])
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SUFFIX = ".npz"
INDEX = "index.json"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class Segmentation:
    image: str  # path relative to the dataset folder, with "/" separators
    masks: np.ndarray
    boxes: np.ndarray
    scores: np.ndarray
    labels: np.ndarray
    prompts: list[str]
    size: tuple[int, int]  # height, width

    def __len__(self) -> int:
        return len(self.scores)

    def label_names(self) -> list[str]:
        return [self.prompts[i] for i in self.labels]


def result_path(out_dir: Path, image: str) -> Path:
    return out_dir / (image + SUFFIX)


def save(out_dir: Path, seg: Segmentation, settings: str = "") -> Path:
    path = result_path(out_dir, seg.image)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(
            f,
            masks=seg.masks.astype(bool),
            boxes=seg.boxes.astype(np.float32).reshape(-1, 4),
            scores=seg.scores.astype(np.float32),
            labels=seg.labels.astype(np.int16),
            prompts=np.array(seg.prompts, dtype=str),
            size=np.array(seg.size, dtype=np.int32),
            settings=np.array(settings),
        )
    # Replace in one step, so a job killed mid-write never leaves half a result behind.
    os.replace(tmp, path)
    return path


def load(path: str | Path, out_dir: str | Path | None = None) -> Segmentation:
    path = Path(path)
    with np.load(path) as data:
        size = tuple(int(v) for v in data["size"])
        if out_dir is not None:
            image = path.relative_to(out_dir).as_posix()[: -len(SUFFIX)]
        else:
            image = path.name[: -len(SUFFIX)]
        return Segmentation(
            image=image,
            masks=data["masks"],
            boxes=data["boxes"],
            scores=data["scores"],
            labels=data["labels"],
            prompts=[str(p) for p in data["prompts"]],
            size=(size[0], size[1]),
        )


def iter_results(out_dir: str | Path) -> Iterator[Segmentation]:
    out_dir = Path(out_dir)
    for path in sorted(out_dir.rglob("*" + SUFFIX)):
        yield load(path, out_dir)


def find_images(dataset: Path) -> list[str]:
    """Image files below ``dataset``, relative to it, sorted."""
    return sorted(
        p.relative_to(dataset).as_posix()
        for p in dataset.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and not p.name.startswith(".")
    )


def open_image(path: Path) -> Image.Image:
    """Opens an image upright (EXIF rotation applied) as RGB, like SAM 3 saw it."""
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def read_index(out_dir: Path) -> dict:
    return json.loads((out_dir / INDEX).read_text())
