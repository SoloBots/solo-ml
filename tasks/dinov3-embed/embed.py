"""Computes a DINOv3 embedding for every image in dataset/.

Each image goes through the pretrained DINOv3 ViT-S/16 encoder; its 384-dimensional pooler
output (the class token after the final layer norm) is L2-normalized, so the dot product of
two embeddings is their cosine similarity. All vectors go into one file,
embeddings/embeddings.npz, described in embeddings_file.py.

Images that already have an embedding made with the same settings, and whose file did not
change (same SHA-256), are kept, so a rerun or a requeued job only embeds new images.

The DINOv3 weights on Hugging Face are gated: accept the license on the model page and put
an access token in HF_TOKEN (on the cluster: ~/.config/solo-ml/env).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import sys
import time
from pathlib import Path

import mlflow
import numpy as np
import torch
import transformers
from PIL import Image, ImageOps
from solo_ml_common import start_run
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModel

from embeddings_file import FILE_NAME, Embeddings, find_images, load, save

TASK = "dinov3-embed"
DEFAULT_MODEL = "facebook/dinov3-vits16-pretrain-lvd1689m"
# Settings that change the vectors: only embeddings with equal values are reused.
IDENTITY = ("model", "revision", "pooling", "image_size", "dtype")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--out", type=Path, default=Path("embeddings") / FILE_NAME)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face id or local folder")
    parser.add_argument("--revision", default=None, help="model revision (branch, tag or commit)")
    parser.add_argument("--batch", type=int, default=32, help="images per forward pass")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="processes that read and resize images (0: in the main process)",
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:1, mps, ...")
    parser.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    parser.add_argument(
        "--save-every",
        type=int,
        default=2000,
        help="write the file every this many new images (resume point)",
    )
    parser.add_argument("--overwrite", action="store_true", help="embed every image again")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be at least 1")
    if args.workers < 0:
        parser.error("--workers must not be negative")
    return args


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(name: str, revision: str | None, device: torch.device, dtype: torch.dtype):
    try:
        processor = AutoImageProcessor.from_pretrained(name, revision=revision)
        model = AutoModel.from_pretrained(name, revision=revision, dtype=dtype)
    except OSError as err:
        text = str(err)
        if any(hint in text for hint in ("gated", "401", "403", "authenticated")):
            sys.exit(
                f"Could not download {name}: the weights are gated.\n"
                f"Accept the license on https://huggingface.co/{name} and set HF_TOKEN "
                "(locally in your shell, on the cluster in ~/.config/solo-ml/env).\n"
                f"{text}"
            )
        raise
    return model.to(device).eval(), processor


def image_size(processor) -> list[int]:
    """Height and width the processor resizes to (part of the embedding's identity)."""
    size = getattr(processor, "size", None) or {}
    if not isinstance(size, dict):
        size = dict(size)
    if "height" in size and "width" in size:
        return [int(size["height"]), int(size["width"])]
    if "shortest_edge" in size:
        return [int(size["shortest_edge"])] * 2
    return []


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Images(Dataset):
    """Reads, hashes and preprocesses one image; broken files come back as an error string."""

    def __init__(self, root: Path, names: list[str], processor) -> None:
        self.root, self.names, self.processor = root, names, processor

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, i: int):
        name = self.names[i]
        try:
            data = (self.root / name).read_bytes()
            with Image.open(io.BytesIO(data)) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
            pixels = self.processor(images=image, return_tensors="pt")["pixel_values"][0]
            return name, hashlib.sha256(data).hexdigest(), pixels, ""
        except Exception as err:  # noqa: BLE001 - corrupt or unreadable file: report it, keep going
            return name, "", None, f"{type(err).__name__}: {err}"


def collate(items):
    good = [item for item in items if item[2] is not None]
    failed = [(name, error) for name, _, pixels, error in items if pixels is None]
    pixels = torch.stack([item[2] for item in good]) if good else None
    return [item[0] for item in good], [item[1] for item in good], pixels, failed


@torch.inference_mode()
def embed(model, pixels: torch.Tensor, device: torch.device, dtype: torch.dtype) -> np.ndarray:
    out = model(pixel_values=pixels.to(device, dtype))
    vectors = torch.nn.functional.normalize(out.pooler_output.float(), dim=-1)
    return vectors.cpu().numpy()


def reusable(out: Path, settings: dict, overwrite: bool) -> dict[str, tuple[str, np.ndarray]]:
    """Rows of an earlier run with the same settings: path -> (sha256, vector)."""
    if overwrite or not out.exists():
        return {}
    try:
        old = load(out)
    except (OSError, ValueError, KeyError) as err:
        print(f"[embed] ignoring unreadable {out}: {err}", flush=True)
        return {}
    if any(old.settings.get(key) != settings.get(key) for key in IDENTITY):
        print(f"[embed] {out} was made with other settings, embedding everything again", flush=True)
        return {}
    return {p: (s, v) for p, s, v in zip(old.paths, old.sha256, old.vectors)}


def main() -> None:
    args = parse_args()
    dataset = args.dataset.resolve()
    out = args.out.resolve()
    names = find_images(dataset)
    if not names:
        sys.exit(f"No images in {dataset}. Put them in the task's dataset/ folder.")

    device = pick_device(args.device)
    dtype = getattr(torch, args.dtype)
    model, processor = load_model(args.model, args.revision, device, dtype)

    settings = {
        "model": args.model,
        # The commit the weights came from, so a moved branch can't mix embedding spaces.
        "revision": getattr(model.config, "_commit_hash", None) or args.revision,
        "pooling": "pooler_output",
        "normalized": True,
        "image_size": image_size(processor),
        "dim": int(model.config.hidden_size),
        "dtype": args.dtype,
        "transformers": transformers.__version__,
        "torch": torch.__version__,
    }

    old = reusable(out, settings, args.overwrite)
    rows: dict[str, tuple[str, np.ndarray]] = {}
    todo = []
    for name in names:
        if name in old and old[name][0] == sha256_file(dataset / name):
            rows[name] = old[name]
        else:
            todo.append(name)
    print(
        f"[embed] {len(names)} image(s) in {dataset}, {len(rows)} already embedded, "
        f"{len(todo)} to do",
        flush=True,
    )
    print(
        f"[embed] {args.model} on {device} ({args.dtype}), input {settings['image_size']}, "
        f"{settings['dim']}-d",
        flush=True,
    )

    def write() -> None:
        order = [name for name in names if name in rows]
        vectors = np.stack([rows[n][1] for n in order]) if order else np.zeros((0, settings["dim"]))
        save(out, Embeddings(vectors, order, [rows[n][0] for n in order], settings))

    params = {key: settings[key] for key in ("model", "revision", "pooling", "dtype")}
    params.update(batch=args.batch, images=len(names), device=str(device))
    with start_run(TASK, params):
        failed: list[tuple[str, str]] = []
        loader = DataLoader(
            Images(dataset, todo, processor),
            batch_size=args.batch,
            num_workers=args.workers,
            collate_fn=collate,
        )
        started = time.monotonic()
        done = since_save = 0
        for batch_names, hashes, pixels, batch_failed in loader:
            for name, error in batch_failed:
                print(f"[embed] skipped {name}: {error}", flush=True)
            failed += batch_failed
            if pixels is not None:
                for name, digest, vector in zip(
                    batch_names, hashes, embed(model, pixels, device, dtype)
                ):
                    rows[name] = (digest, vector)
            done += len(batch_names) + len(batch_failed)
            since_save += len(batch_names)
            elapsed = time.monotonic() - started
            print(f"[embed] {done}/{len(todo)} ({done / elapsed:.1f} images/s)", flush=True)
            mlflow.log_metrics(
                {"images_done": done, "images_per_second": done / elapsed}, step=done
            )
            if since_save >= args.save_every:
                write()
                since_save = 0
        write()

        failed_file = out.with_name("failed.txt")
        if failed:
            failed_file.write_text("".join(f"{name}\t{error}\n" for name, error in failed))
        elif failed_file.exists():
            failed_file.unlink()
        metrics = {
            "images_embedded": len(rows),
            "images_new": done - len(failed),
            "images_failed": len(failed),
        }
        mlflow.log_metrics(metrics)
        print(f"[embed] wrote {out}: {metrics}", flush=True)


if __name__ == "__main__":
    main()
