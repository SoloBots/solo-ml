# rl-k1-kick

Trains the Booster K1 to walk to a ball and kick it in a requested direction and range, with mjlab and PPO, after B-Human's
[IsaacGymRL](https://github.com/bhuman/MachineLearning/tree/master/IsaacGymRL).
The environment code is shared with the other K1 tasks in
[packages/k1-tasks](../../packages/k1-tasks/README.md), which also explains the
training recipe and the differences from B-Human.

```sh
solo ml run rl-k1-kick                         # on the cluster
uv run python train.py --iterations 3 --num-envs 16   # quick local check
uv run python train.py --help                # all options
uv run python play.py path/to/policy.onnx   # or model_n.pt; none: newest logs/*/policy.onnx
```

The exported `policy.onnx` carries its interface in its metadata
(`policy_interface`, joint names, gains, limits).
