# CUDA Graphs candidate for WMT14

Status: implementation prepared on 2026-11-02; no tests, CUDA capture, quality
evaluation or performance runs have been executed for this candidate. The
existing grouped executor's validation does not validate this implementation.

The implementation is in `src/ncm_serving/cuda_graphs.py`. The ncminfra adapter
is `adapters/ncminfra_cuda_graphs.py`; ncminfra owns the loaded model, quality
gate, measurement and provenance. The default `NCMServingSystem` scheduler
continues to use its existing executor. This runner is a separate opt-in path.

## Capture boundary

`NCMCudaGraphRunner` records transformer stacks with manual `torch.cuda.graph`.
Each configured request batch B and CFG has twelve graphs for WMT14:

- level 0: the uncached prefix stack;
- prefill: a separate prefix stack that fills static per-layer K/V;
- levels 1 through 10: target-only stacks reading prefix-only cached K/V.

Keeping prefill separate isolates the Graphs optimization from the proposed
level-0 K/V reuse optimization. At serving CFG=1 and max B=4, configure all
request batch sizes 1, 2, 3 and 4; CFG doubles each to its effective sequence
count. The graph bank therefore contains 48 graphs for that cell. Smaller
batches do not pad up to max B or trigger new capture during a request.

Prefix encoding, latent reconstruction between levels, final normalization,
output heads and sampling remain eager. In particular, the upstream sampler
still runs temperature=1, top-k=1, top-p=0 with the same level-dependent CFG
formula and multinomial calls. It is not replaced with argmax. Decoder and
final latent reconstruction remain ncminfra's reference operations.

Capture only contains the transformer block sequence and copies to static
outputs. No `.item()`, tensor-value Python branch, quant-residual dispatch or
sampling enters capture. Model-option and shape branches are fixed Python
metadata. Modules stay in eval mode; no dropout RNG is consumed by warmup or
capture. No `torch.compile` or kernel fusion is involved.

## Buffers and lifetime

Construction and `configure(batch_sizes=..., cfg=...)` store CPU metadata.
`activate()` allocates all persistent CUDA buffers and performs warmup and
capture before timed requests. It allocates prefix tokens/embeddings, padding
mask and `_pbias`, full attention masks, per-layer prefix K/V, per-level inputs
and outputs, latent state and level embeddings.

Before every request, prefix tokens and padding bias are refreshed in place,
including the CFG null branch (EOS followed by PAD). Level 0 pooling uses the
upstream padding-aware gather. Prefix masks keep shape `[B_eff,1,P,P]`; level
masks keep `[B_eff,1,L,P+L]`. Every level refreshes the prefix portion of its
mask, while target-key bias remains zero. Latent state is zeroed per request.
The graph never freezes the padding of the dummy warmup input.

The prefill graph copies each layer's rotated K/V into the static prefix-only
buffers. A level capture binds those buffers before executing the upstream
cached attention path; it never uses a previous level's extended cache. Model
`cached_k`, `cached_v` and `caching` attributes are restored after warmup/capture
and remain clear during replay. `_cfg` is not mutated.

Each shape has its own graph memory pool. Within a shape, capture and replay
use the same order: level 0 → prefill → levels 1..10. Graph-private tensors do
not escape: output values are copied into buffers allocated before capture.
Different request shapes do not share a private pool. This avoids relying on
the dynamic serving batch sequence to match a global capture sequence.

One host worker and one replay stream are supported. The runner serializes its
methods and rejects generation on a different stream from activation. Its
model and weights must be dedicated to the runner during activation; no other
worker may mutate or execute them concurrently. Returned concept codes own a
fresh allocation and remain valid after the next replay or deactivation.

`deactivate()` waits for pending work, resets the graphs and releases references
to the graph pools and static buffers. It is safe to call again. Unknown
shapes, unsupported models and capture failures raise errors; there is no
implicit eager fallback or request-time capture.

PyTorch 2.6 caches cuBLAS workspaces by handle and stream. The exclusive
ncminfra adapter opts into `release_cublas_workspaces=True`, calling the private
`torch._C._cuda_clearCublasWorkspaces()` only after destroying its graphs and
synchronizing. This is needed to return candidate allocations to the benchmark
baseline. It clears process-wide cuBLAS workspaces and is unsuitable alongside
other live CUDA graphs or concurrent workers. The standalone runner defaults
this option to false; its process-managed cuBLAS workspace can remain allocated
after deactivation. Both paths still release their own graph and tensor state.

## Supported path and direct use

The initial scope is the WMT14 raw-token-prefix, predict-level0, block-diagonal
RoPE model, CFG 0/1, one CUDA device, eval, FP32, autocast off and TF32 off.
Query-level0, context encoders, contextual prefixes and flex attention are
rejected. Precision and model configuration must remain fixed while active.
The adapter uses ncminfra's existing model, including its cache padding fix;
it does not load another checkpoint or alter the historical runtime revision.

For an already loaded NCMserving runtime:

```python
from ncm_serving.cuda_graphs import NCMCudaGraphRunner

runner = NCMCudaGraphRunner(runtime.net, runtime.tokenizer.vqvae)
runner.configure(batch_sizes=(1, 2, 3, 4), cfg=1.0)
runner.activate()  # allocation, side-stream warmup and capture; outside timing
try:
    prefix = runtime.encode(["Ein Beispieltext"]).to(runner.device)
    codes = runner.generate(prefix, cfg=1.0, eos=runtime.eos)
finally:
    runner.deactivate()
```

Call `configure` again only after deactivation. Do not request a batch or CFG
that was not prepared. CUDA Graphs are not serialized or reused across model
loads, device changes or processes.

## Measurement and validation on the target machine

Install this checkout with `python -m pip install -e ../NCMserving` from a sibling
ncminfra checkout. Use the matching ncminfra implementation that supports the
optional `configure` hook and recursive `--candidate-source` directories:

```text
python -m benchmarks.wmt14 --mode profile --systems eager,cache,candidate --candidate ../NCMserving/adapters/ncminfra_cuda_graphs.py --candidate-source ../NCMserving/src/ncm_serving --batches 1,4,8 --cfg 0,1 --n 1024 --windows 5 --profile-batches 16 --output reports/raw/graphs-profile
python -m benchmarks.wmt14 --mode e2e --systems eager,cache,candidate --candidate ../NCMserving/adapters/ncminfra_cuda_graphs.py --candidate-source ../NCMserving/src/ncm_serving --batches 1,4,8 --cfg 0,1 --n 1024 --windows 5 --output reports/raw/graphs-e2e
python -m benchmarks.wmt14 --mode serving --systems eager,cache,candidate --candidate ../NCMserving/adapters/ncminfra_cuda_graphs.py --candidate-source ../NCMserving/src/ncm_serving --batches 4 --cfg 1 --n 1024 --windows 5 --requests 10000 --arrival-rates 5,10,20 --output reports/raw/graphs-serving
```

The rates are an example sweep, not measured candidate capacity. Output
directories must be new. Record original source hashes and keep sources fixed
during runs. ncminfra prepares exact offline batch sizes (including any final
remainder); serving prepares every size from 1 to max B before quality checks.
Each activation rebuilds the prepared graph bank outside timing, so setup
cost must be considered separately from steady-state latency/throughput.

Acceptance remains exact concept codes and final IDs against eager on all
selected inputs, profile transparency, stable warmup and the existing serving
replay gate. The model-state and candidate-memory checks remain enabled. Test
different prompt padding patterns and repeated requests, every configured
serving B, and repeated activate/deactivate cycles before interpreting speed.
Capture/initialization cost is excluded from windows; persistent graph/static
memory is included in candidate peak allocated memory.

`generate_profiled` emits `level_N` around stack replay and `level_total_N`
around input preparation through sampling; separate `cache_prefill` is nested
within level 1 total, matching the baseline convention. Extra static-output
copies (and per-layer prefill K/V copies) are real candidate work included in
these spans. They must not be subtracted from a reported gain.

For subsequent Nsight analysis, CUDA Graph kernel counting requires node-level
graph tracing and graph-aware launch attribution in the installed Nsight
version. The initial ncminfra `benchmarks.nsys` analyzer was written for native
cache launches; its graph-candidate attribution is not validated. CUDA-event
profile and exact quality comparisons above do not depend on that analyzer.

Implementation follows [PyTorch 2.6 CUDA Graph constraints and memory-pool
rules](https://docs.pytorch.org/docs/2.6/notes/cuda.html#cuda-graphs). The workspace
cleanup behavior is visible in [PyTorch 2.6 CublasHandlePool.cpp](https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/cuda/CublasHandlePool.cpp).
