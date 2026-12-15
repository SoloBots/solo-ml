"""Picks a diverse subset of the embedded images: no two kept images are more similar than τ.

Selection as in the HSLVision paper: build the graph of image pairs with cosine similarity
above τ, then repeatedly drop the image with the most such neighbours until no pair is left.
The result does not depend on the order of the images.

With --against, images that are within τ of any image in another embeddings file (e.g. the
ones already uploaded) are dropped first, so they don't take part in the selection at all.

    uv run python select_diverse.py --tau 0.95                    # -> embeddings/selected-0.95.txt
    uv run python select_diverse.py --sweep 0.80 0.99 0.01        # how many survive at each τ
    uv run python select_diverse.py --tau 0.95 --against uploaded.npz --copy-to selected/
"""

from __future__ import annotations

import argparse
import heapq
import shutil
import sys
from pathlib import Path

import numpy as np

from embeddings_file import FILE_NAME, Embeddings, load

COMPARABLE = ("model", "revision", "pooling", "image_size", "dtype")
BLOCK = 2048


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings") / FILE_NAME)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--tau", type=float, help="similarity threshold τ (cosine, -1..1)")
    group.add_argument(
        "--sweep",
        type=float,
        nargs=3,
        metavar=("FROM", "TO", "STEP"),
        help="print the number of kept images for every τ in FROM..TO",
    )
    parser.add_argument(
        "--against",
        type=Path,
        action="append",
        default=[],
        help="embeddings file of images already kept (repeatable)",
    )
    parser.add_argument(
        "--out", type=Path, help="list of kept paths (default: next to --embeddings)"
    )
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--copy-to", type=Path, help="copy the kept images from --dataset here")
    return parser.parse_args()


def similar_pairs(vectors: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All pairs i < j with vectors[i] @ vectors[j] > tau, and their similarity."""
    rows, cols, sims = [np.zeros(0, int)], [np.zeros(0, int)], [np.zeros(0, np.float32)]
    for start in range(0, len(vectors), BLOCK):
        block = vectors[start : start + BLOCK] @ vectors[start:].T
        # Only j > i: zero out the diagonal and everything left of it.
        block[np.tril_indices(block.shape[0], 0, block.shape[1])] = -np.inf
        i, j = np.nonzero(block > tau)
        rows.append(i + start)
        cols.append(j + start)
        sims.append(block[i, j])
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(sims)


def max_similarity(vectors: np.ndarray, other: np.ndarray) -> np.ndarray:
    """For every row of ``vectors`` its highest similarity to any row of ``other``."""
    best = np.full(len(vectors), -np.inf, dtype=np.float32)
    for start in range(0, len(other), BLOCK):
        np.maximum(best, (vectors @ other[start : start + BLOCK].T).max(axis=1), out=best)
    return best


def select(
    n: int, rows: np.ndarray, cols: np.ndarray, rank: np.ndarray | None = None
) -> np.ndarray:
    """Drops the node with the most remaining edges until there are none; returns a keep mask.

    Ties go to the lowest ``rank`` (default: the index). Pass a rank that comes from the
    images themselves, e.g. their sorted paths, and the result doesn't depend on their order.
    """
    rank = np.arange(n) if rank is None else np.asarray(rank)
    neighbours: list[list[int]] = [[] for _ in range(n)]
    for i, j in zip(rows.tolist(), cols.tolist()):
        neighbours[i].append(j)
        neighbours[j].append(i)
    degree = np.array([len(nb) for nb in neighbours])
    keep = np.ones(n, dtype=bool)
    # Max-heap on degree, ties broken by rank.
    heap = [(-int(d), int(rank[i]), i) for i, d in enumerate(degree) if d > 0]
    heapq.heapify(heap)
    while heap:
        d, _, i = heapq.heappop(heap)
        if not keep[i] or -d != degree[i]:
            continue  # already dropped, or an outdated entry
        keep[i] = False
        for j in neighbours[i]:
            if keep[j]:
                degree[j] -= 1
                if degree[j] > 0:
                    heapq.heappush(heap, (-int(degree[j]), int(rank[j]), j))
    return keep


def check_comparable(a: Embeddings, b: Embeddings, name: Path) -> None:
    diff = [k for k in COMPARABLE if a.settings.get(k) != b.settings.get(k)]
    if diff:
        sys.exit(
            f"{name} was made with other settings ({', '.join(diff)}): its vectors can't "
            "be compared, embed those images again with the same settings"
        )


def main() -> None:
    args = parse_args()
    emb = load(args.embeddings)
    vectors = emb.vectors
    candidates = np.ones(len(emb), dtype=bool)
    for path in args.against:
        other = load(path)
        check_comparable(emb, other, path)
        if len(other):
            limit = args.tau if args.tau is not None else args.sweep[0]
            candidates &= max_similarity(vectors, other.vectors) <= limit
    print(f"{len(emb)} image(s), {int(candidates.sum())} not too close to --against", flush=True)
    index = np.flatnonzero(candidates)
    sub = vectors[index]
    # Rank by path so ties are broken the same way whatever order the images came in.
    rank = np.argsort(np.argsort(np.array(emb.paths, dtype=str)[index]))

    if args.sweep:
        lo, hi, step = args.sweep
        taus = np.arange(lo, hi + step / 2, step)
        rows, cols, sims = similar_pairs(sub, float(taus.min()))
        print(f"{'tau':>6}  {'kept':>7}  {'share':>6}")
        for tau in taus:
            above = sims > tau
            kept = int(select(len(sub), rows[above], cols[above], rank).sum())
            print(f"{tau:6.3f}  {kept:7d}  {kept / max(len(emb), 1):6.1%}")
        if args.against:
            print("(--against was applied with τ = FROM)")
        return

    rows, cols, _ = similar_pairs(sub, args.tau)
    keep = select(len(sub), rows, cols, rank)
    kept = [emb.paths[i] for i in index[keep]]
    out = args.out or args.embeddings.with_name(f"selected-{args.tau:g}.txt")
    out.write_text("".join(p + "\n" for p in kept))
    print(
        f"τ = {args.tau:g}: kept {len(kept)} of {len(emb)} ({len(kept) / len(emb):.1%}), "
        f"{len(rows)} similar pair(s) -> {out}"
    )
    if args.copy_to:
        for path in kept:
            target = args.copy_to / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(args.dataset / path, target)
        print(f"copied {len(kept)} image(s) to {args.copy_to}")


if __name__ == "__main__":
    main()
