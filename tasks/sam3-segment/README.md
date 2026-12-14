# sam3-segment

Segments the images in `dataset/` with [SAM 3](https://huggingface.co/facebook/sam3)
(Meta's Segment Anything 3) from text prompts, one prompt per object class. The job
keeps the raw SAM 3 output, so it can be used for more than pictures, and
`overlay.py` draws it over the images on your own machine.

## Run it

```sh
cp ~/frames/*.jpg tasks/sam3-segment/dataset/   # subfolders are fine
solo ml run sam3-segment                        # uploads dataset/ with the code
solo ml logs sam3-segment -f
solo ml pull                                    # -> tasks/sam3-segment/segmentations/
cd tasks/sam3-segment && uv run python overlay.py   # -> overlays/
```

`dataset/` is in `.gitignore`, so images never end up in git; `[files] include` in
`task.toml` makes `solo ml run` upload it anyway. `[files] results` makes
`solo ml pull` download only `segmentations/` and put it into this folder, next to
`dataset/` (`solo ml pull --all` gets the whole run folder as before).

The classes are the `--prompt` arguments of the `command` in `task.toml`. Add more for
one run with `solo ml run sam3-segment -- --prompt referee`, or change the score
cut-off with `-- --threshold 0.3`. A requeued job skips images that already have a
result.

## Weights (gated)

`facebook/sam3` needs an accepted license. Request access on the
[model page](https://huggingface.co/facebook/sam3), create a read token at
<https://huggingface.co/settings/tokens> and add it on the cluster to
`~/.config/solo-ml/env`:

```sh
HF_TOKEN=hf_...
```

The weights (about 3.4 GB) are cached on lustre in `<root>/cache/huggingface`.

## Output

For every `dataset/<path>` there is `segmentations/<path>.npz` (`a.jpg` ->
`a.jpg.npz`) with:

| key       | dtype / shape         | meaning                                           |
| --------- | --------------------- | ------------------------------------------------- |
| `masks`   | bool (N, H, W)        | one mask per instance, at the image's size        |
| `boxes`   | float32 (N, 4)        | x0, y0, x1, y1 in pixels                          |
| `scores`  | float32 (N,)          | SAM 3 score (detection times presence)            |
| `labels`  | int16 (N,)            | index into `prompts`                              |
| `prompts` | str (P,)              | the prompts of the run                            |
| `size`    | int32 (2,)            | height, width (after EXIF rotation)               |
| `settings`| str                   | JSON of model, prompts and thresholds used        |

`segmentations/index.json` has the prompts, thresholds and image list.
`sam3_output.py` loads it:

```python
from sam3_output import iter_results

for seg in iter_results("segmentations"):
    for mask, name, score in zip(seg.masks, seg.label_names(), seg.scores):
        ...
```

## Overlays

```sh
uv run python overlay.py                                  # all images -> overlays/<path>.png
uv run python overlay.py --prompt ball --min-score 0.7    # only confident balls
uv run python overlay.py --image sub/0001.jpg --show      # one image, opened in a viewer
```
