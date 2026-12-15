# dinov3-embed

Computes an image embedding for every image in `dataset/` with the pretrained
[DINOv3 ViT-S/16](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m)
encoder: its 384-dimensional pooler output (the class token after the final layer
norm), L2-normalized so the dot product of two embeddings is their cosine similarity.
This is the first step of filtering near-duplicate frames before labeling, as in the
HSLVision paper. `select_diverse.py` does that selection on the result.

## Run it locally

```sh
cp ~/frames/*.jpg tasks/dinov3-embed/dataset/   # subfolders are fine
solo ml run --local dinov3-embed                # or: cd tasks/dinov3-embed && uv run python embed.py
```

The result is `embeddings/embeddings.npz`. Run it again after adding images and only
the new or changed ones are embedded (images are matched by path and SHA-256, and only
if the model and settings are the same). Unreadable images are skipped and listed in
`embeddings/failed.txt`.

ViT-S/16 is small (22M parameters): a CPU does tens of images per second, a GPU
hundreds. Useful options: `--device cuda|mps|cpu`, `--batch 64`, `--workers 8`,
`--dtype bfloat16` (GPU only, the vectors then differ slightly and count as other
settings).

## Run it on the cluster

For a big backfill, the same task runs as a Slurm job:

```sh
solo ml run dinov3-embed      # uploads dataset/ with the code
solo ml pull                  # -> tasks/dinov3-embed/embeddings/
```

## Weights (gated)

The DINOv3 weights are released under Meta's DINOv3 License and are gated on Hugging
Face. Accept the license on the
[model page](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m), create
a read token at <https://huggingface.co/settings/tokens> and set it as `HF_TOKEN`:
in your shell for local runs, in `~/.config/solo-ml/env` on the cluster. The weights
are cached in the Hugging Face cache (`~/.cache/huggingface` locally).

## Output

`embeddings/embeddings.npz`, described in `embeddings_file.py`:

| key          | dtype / shape   | meaning                                                   |
| ------------ | --------------- | --------------------------------------------------------- |
| `embeddings` | float32 (N, D)  | L2-normalized embeddings, D = 384                          |
| `paths`      | str (N,)        | image path relative to `dataset/`                          |
| `sha256`     | str (N,)        | SHA-256 of the image file                                  |
| `settings`   | str             | JSON: model, revision (commit), pooling, input size, dtype, library versions |

Vectors are only comparable when model, revision, pooling, input size and dtype are the
same. Keep `settings` next to every vector you store elsewhere.

```python
from embeddings_file import load

emb = load("embeddings/embeddings.npz")
similarity = emb.vectors @ emb.vectors[0]   # every image against the first one
```

## Select a diverse subset

`select_diverse.py` does the paper's selection: of every pair of images with cosine
similarity above τ, drop the image with the most such neighbours, until no pair is
left. The result doesn't depend on the order of the images.

```sh
uv run python select_diverse.py --sweep 0.80 0.99 0.01   # how many images survive at each τ
uv run python select_diverse.py --tau 0.95               # -> embeddings/selected-0.95.txt
uv run python select_diverse.py --tau 0.95 --copy-to ~/to-label
```

Choose τ from the sweep and by looking at a few pairs just above and below it: on a
football field all frames look alike, so useful values are high (likely above 0.9).

`--against other.npz` (repeatable) first drops every image within τ of an image in
another embeddings file, e.g. the images already uploaded for labeling, so only new
scenes take part in the selection.
