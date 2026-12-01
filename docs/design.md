# Design

NCM generation has an ordered hierarchy of concept levels. Every level still
runs the shared Transformer; the grouping boundary changes execution ownership,
not model semantics.

```text
submit -> short queue -> group A -> state handoff -> long queue -> group B -> decode
```

The handoff state owns the embedded prompt, padding mask and bias, accumulated
latent, all sampled codes, the next level index, model/config fingerprint, and
per-request CPU/CUDA RNG state. The old state becomes invalid at handoff.

With `prefix_cache=True`, level 0 also captures each block's rotated prefix K
and unrotated V. Later concept levels project and process only their target
positions, attending jointly to the saved prefix and the current target.
Padding keys remain masked; target positions restart at zero for every level.
Target K/V are temporary and never appended to the persistent prefix cache.
The cache lives in request state, never in the shared attention module.

Handoff normally clones the cache. With `move_prefix_kv=True`, group B takes
ownership of the same storage. Both paths invalidate the old state, clear its
cache reference and isolate mutable latent, codes and RNG state. Completion,
cancellation, and execution errors release the owned cache; terminal scheduler
records clear their state. Caller-retained tensors and CUDA allocator reserved
memory are separate from active request cache. The cache path supports the
pinned FP32 MHA ordinary residual-block configuration and rejects unsupported
block variants. Its default is off. See [F01 proposal](../reports/proposals/F01-v1.md)
for the numerical and quality acceptance contract.

The synchronous two-group scheduler runs on one device and keeps a fixed batch per request.
It prioritizes the long queue to release transferred state. The split is
configurable; `split=5` maps WMT14 levels `[1,4,8,14,20]` to A and
`[26,32,40,48,56,64]` to B. That default is validated for correctness but has
not been shown to be performance-optimal.

The NCM adapter requires an external checkout at upstream commit
`c70274273f489abc73832b2b98584a8483b6b203`. This repository does not vendor
upstream NCM, model weights, tokenizer data, or evaluation datasets.

For online serving, `LevelBatchServer` admits individual CPU prefixes. One
event loop advances either whole batches or one concept level per dispatch.
Rows retain their own sampling state when a batch changes membership.
CUDA Graph captures and optional FP32 attention variants are implemented in
[`stack.py`](../src/ncm_serving/stack.py).

The [two-GPU benchmark](../benchmarks/multi_gpu.py) loads a replica on each
device. It compares independent replicas with two serial stage workers and a
bounded queue of boundary packets. At a fixed split, worker B can copy KV and
latent or rebuild them from the prompt and sampled codes. See the
[stage plan](serving-optimization-plan.md) for the comparison criteria.
