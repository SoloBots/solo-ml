"""The on-disk format of the embeddings, shared by embed.py and select.py.

``embeddings/embeddings.npz`` holds one row per image of ``dataset/``:

* ``embeddings`` float32 (N, D)  L2-normalized image embeddings (D = 384 for ViT-S/16),
                                 so ``a @ b`` is the cosine similarity of two images
* ``paths``      str     (N,)    image path relative to the dataset folder, "/" separators
* ``sha256``     str     (N,)    SHA-256 of the image file's bytes (hex)
* ``settings``   str             JSON: model, revision, pooling, input size, dtype, versions

Vectors are only comparable when ``settings`` match: a different model, revision or input
size gives a different embedding space. ``Embeddings.settings`` has them as a dict.

    from embeddings_file import load
    emb = load("embeddings/embeddings.npz")
    similar = emb.vectors @ emb.vectors[0]   # cosine similarity of every image to the first
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FILE_NAME = "embeddings.npz"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class Embeddings:
    vectors: np.ndarray  # float32 (N, D)
    paths: list[str]
    sha256: list[str]
    settings: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.paths)

    def __post_init__(self) -> None:
        if not (len(self.vectors) == len(self.paths) == len(self.sha256)):
            raise ValueError("vectors, paths and sha256 must have the same length")


def save(path: str | Path, emb: Embeddings) -> Path:
    """Writes ``emb`` to ``path`` in one step, so a killed job never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    dim = emb.vectors.shape[1] if emb.vectors.ndim == 2 else 0
    with open(tmp, "wb") as f:
        np.savez(
            f,
            embeddings=np.asarray(emb.vectors, dtype=np.float32).reshape(len(emb), dim),
            paths=np.array(emb.paths, dtype=str),
            sha256=np.array(emb.sha256, dtype=str),
            settings=np.array(json.dumps(emb.settings, sort_keys=True)),
        )
    os.replace(tmp, path)
    return path


def load(path: str | Path) -> Embeddings:
    with np.load(path) as data:
        return Embeddings(
            vectors=data["embeddings"].astype(np.float32, copy=False),
            paths=[str(p) for p in data["paths"]],
            sha256=[str(s) for s in data["sha256"]],
            settings=json.loads(str(data["settings"])),
        )


def find_images(dataset: Path) -> list[str]:
    """Image files below ``dataset``, relative to it, sorted."""
    return sorted(
        p.relative_to(dataset).as_posix()
        for p in dataset.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and not p.name.startswith(".")
    )
