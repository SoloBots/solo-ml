"""Draws the SAM 3 results in segmentations/ over the images in dataset/.

Run it on your own machine after `solo ml pull`:

    uv run python overlay.py                       # every image -> overlays/<path>.png
    uv run python overlay.py --prompt ball --min-score 0.7
    uv run python overlay.py --image frames/0001.jpg --show

Each instance gets its prompt's color, an outline, its box and "<prompt> <score>".
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from sam3_output import Segmentation, iter_results, load, open_image, result_path

# Distinct, colorblind-friendly colors, one per prompt (cycled after ten).
COLORS = [
    (230, 159, 0),
    (86, 180, 233),
    (0, 158, 115),
    (240, 228, 66),
    (0, 114, 178),
    (213, 94, 0),
    (204, 121, 167),
    (255, 255, 255),
    (153, 153, 153),
    (0, 0, 0),
]


def draw(image: Image.Image, seg: Segmentation, args: argparse.Namespace) -> Image.Image:
    if image.size != (seg.size[1], seg.size[0]):
        raise ValueError(
            f"{seg.image}: image is {image.size[0]}x{image.size[1]} but the result is "
            f"{seg.size[1]}x{seg.size[0]}; was the image changed after the run?"
        )
    pixels = np.asarray(image, dtype=np.float32)
    keep = [
        i
        for i in range(len(seg))
        if seg.scores[i] >= args.min_score
        and (not args.prompt or seg.prompts[seg.labels[i]] in args.prompt)
    ]
    # Low scores first, so the most confident instance ends up on top.
    keep.sort(key=lambda i: seg.scores[i])
    outlines = np.zeros(pixels.shape[:2], dtype=np.int16) - 1
    for i in keep:
        mask = seg.masks[i]
        color = np.array(COLORS[seg.labels[i] % len(COLORS)], dtype=np.float32)
        pixels[mask] = pixels[mask] * (1 - args.alpha) + color * args.alpha
        edge = Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.FIND_EDGES)
        outlines[np.asarray(edge) > 0] = seg.labels[i]
    for label in np.unique(outlines[outlines >= 0]):
        pixels[outlines == label] = COLORS[label % len(COLORS)]

    out = Image.fromarray(pixels.round().astype(np.uint8))
    painter = ImageDraw.Draw(out)
    for i in keep:
        color = COLORS[seg.labels[i] % len(COLORS)]
        x0, y0, x1, y1 = (float(v) for v in seg.boxes[i])
        if not args.no_boxes:
            painter.rectangle((x0, y0, x1, y1), outline=color, width=2)
        text = f"{seg.prompts[seg.labels[i]]} {seg.scores[i]:.2f}"
        left, top, right, bottom = painter.textbbox((x0, y0), text)
        y = max(0.0, y0 - (bottom - top) - 4)
        painter.rectangle((x0, y, x0 + right - left + 4, y + bottom - top + 4), fill=color)
        painter.text((x0 + 2, y + 2 - (top - y0)), text, fill=(0, 0, 0))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--segmentations", type=Path, default=Path("segmentations"))
    parser.add_argument("--out", type=Path, default=Path("overlays"))
    parser.add_argument("--image", action="append", help="only this image (path inside dataset/)")
    parser.add_argument("--prompt", action="append", help="only instances of this prompt")
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument("--alpha", type=float, default=0.45, help="mask opacity")
    parser.add_argument("--no-boxes", action="store_true")
    parser.add_argument("--show", action="store_true", help="open each overlay in an image viewer")
    args = parser.parse_args()

    if not args.segmentations.is_dir():
        sys.exit(
            f"No {args.segmentations}/ here. Run `solo ml pull` for a {Path.cwd().name} run first."
        )
    if args.image:
        results = [
            load(result_path(args.segmentations, name), args.segmentations) for name in args.image
        ]
    else:
        results = iter_results(args.segmentations)

    written = 0
    for seg in results:
        source = args.dataset / seg.image
        if not source.exists():
            print(f"skipping {seg.image}: not in {args.dataset}/", file=sys.stderr)
            continue
        image = draw(open_image(source), seg, args)
        target = args.out / (seg.image + ".png")
        target.parent.mkdir(parents=True, exist_ok=True)
        image.save(target)
        written += 1
        if args.show:
            image.show(title=seg.image)
    print(f"{written} overlay(s) in {args.out}/")


if __name__ == "__main__":
    main()
