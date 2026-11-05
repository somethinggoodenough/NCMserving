"""Manually captured, prefix-cached NCM stacks for a single CUDA worker.

Only transformer blocks are captured. Prefix encoding, latent updates, heads
and upstream sampling stay eager so their control flow and RNG are unchanged.
This is an unvalidated optimization candidate, not a measured speedup.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import threading
from typing import Any

import torch


@dataclass
class _Stack:
    level: int | str
    inputs: torch.Tensor
    mask: torch.Tensor
    output: torch.Tensor | None
    graph: Any


@dataclass
class _Buffers:
    batch: int
    cfg: float
    tokens: torch.Tensor
    prefix_input: torch.Tensor
    pad_mask: torch.Tensor
    pbias: torch.Tensor
    prefix_mask: torch.Tensor
    prefix_kv: list[tuple[torch.Tensor, torch.Tensor]]
    latent: torch.Tensor
    level_embedding: torch.Tensor
    stacks: dict[int | str, _Stack]
    pool: Any


class NCMCudaGraphRunner:
    """Fixed-shape stack graphs keyed by (request batch, CFG, level).

    Call configure() while inactive, then activate() outside request timing.
    Activation captures every configured B, with a separate prefix prefill.
    Each request executes level 0, prefill, then levels 1..N in capture order.
    Graphs of one shape share a pool; different shapes have separate pools.

    The model must remain in eval/FP32 and unchanged for the activation's
    lifetime. One host worker and one replay stream are supported. Unsupported
    shapes fail explicitly; requests never trigger a hidden capture/fallback.
    """

    def __init__(self, net, vqvae, *, warmup_iterations=3,
                 release_cublas_workspaces=False):
        self.net, self.vqvae = net, vqvae
        self.vq = vqvae.vq
        self.levels = tuple(map(int, net.levels))
        self.prefix_length = int(net.prefix_len)
        self.device = next(net.parameters()).device
        self.warmup_iterations = int(warmup_iterations)
        if self.warmup_iterations < 1:
            raise ValueError("warmup_iterations must be positive")
        self.release_cublas_workspaces = bool(release_cublas_workspaces)
        self._shapes = ()
        self._buffers = {}
        self._active = False
        self._capture_stream = self._replay_stream = None
        self._lock = threading.RLock()
        # No CUDA buffers/graphs are allocated by construction or configure().
        self._validate_model()

    def _validate_model(self):
        net = self.net
        if (not net.predict_level0 or net.query_level0 or net.use_ctx_encoder
                or not net.use_rope or net.use_flex_attention
                or not bool(getattr(net.config, "raw_token_prefix", False))
                or bool(getattr(net.config, "contextual_prefix", False))
                or getattr(net.config, "attn_pattern", "block_diagonal") != "block_diagonal"
                or net.prefix_pad_id is None or net.vqvae_local[0] is not self.vqvae):
            raise ValueError("CUDA graphs require the WMT14 raw-prefix, predict-level0, block-diagonal RoPE path")
        if self.device.type != "cuda":
            raise ValueError("NCMCudaGraphRunner requires CUDA")
        if not self.levels or any(n <= 0 for n in self.levels):
            raise ValueError("concept lengths must be positive")
        for module in (net, self.vqvae):
            if any(child.training for child in module.modules()):
                raise ValueError("all model modules must be in eval mode")
            for tensor in (*module.parameters(), *module.buffers()):
                if tensor.device != self.device or (tensor.is_floating_point() and tensor.dtype != torch.float32):
                    raise ValueError("all model tensors must be on one CUDA device in FP32")
        self._require_clean_attention()

    def _require_clean_attention(self):
        if getattr(self.net, "_cfg", None) is not None:
            raise RuntimeError("model CFG state is already in use")
        if any(block.attn.caching or block.attn.cached_k is not None or block.attn.cached_v is not None
               for block in self.net.transformer.blocks):
            raise RuntimeError("model KV state is already in use")

    def configure(self, *, batch_sizes, cfg):
        """Select concrete shapes; serving callers must include 1..max batch."""
        with self._lock:
            if self._active or self._buffers:
                raise RuntimeError("deactivate before configuring graph shapes")
            sizes = tuple(sorted(set(batch_sizes)))
            if not sizes or any(not isinstance(n, int) or isinstance(n, bool) or n < 1 for n in sizes):
                raise ValueError("batch_sizes must contain positive integers")
            if not isinstance(cfg, (float, int)) or cfg not in (0., 1.):
                raise ValueError("CFG must be 0 or 1")
            self._shapes = tuple((batch, float(cfg)) for batch in sizes)

    @property
    def graph_keys(self):
        return tuple((batch, cfg, level) for (batch, cfg), buffers in self._buffers.items()
                     for level in buffers.stacks)

    def _allocate(self, batch, cfg):
        sequences = batch * (2 if cfg else 1)
        p, width = self.prefix_length, int(self.net.config.n_embd)
        options = {"device": self.device, "dtype": torch.float32}
        prefix = torch.zeros(sequences, p, width, **options)
        prefix_mask = torch.zeros(sequences, 1, p, p, **options)
        kv = []
        for block in self.net.transformer.blocks:
            # Upstream expands GQA to n_head before caching rotated prefix K/V.
            shape = (sequences, block.attn.n_head, p, width // block.attn.n_head)
            kv.append((torch.zeros(shape, **options), torch.zeros(shape, **options)))
        if self.net.config.use_level_encoding:
            embedding = self.net.transformer.wle(self.net.lvl_1L)
        else:
            embedding = torch.zeros(1, sum(self.levels[1:]), width, **options)
        stacks = {
            0: _Stack(0, prefix, prefix_mask, torch.empty_like(prefix), torch.cuda.CUDAGraph()),
            "prefill": _Stack("prefill", prefix, prefix_mask, None, torch.cuda.CUDAGraph()),
        }
        for level, length in enumerate(self.levels[1:], 1):
            inputs = torch.zeros(sequences, length, width, **options)
            stacks[level] = _Stack(level, inputs,
                torch.zeros(sequences, 1, length, p + length, **options),
                torch.empty_like(inputs), torch.cuda.CUDAGraph())
        return _Buffers(batch, cfg,
            torch.zeros(sequences, p, device=self.device, dtype=torch.long), prefix,
            torch.zeros(sequences, p, device=self.device, dtype=torch.bool),
            torch.zeros(sequences, 1, 1, p, **options), prefix_mask, kv,
            torch.zeros(sequences, self.levels[-1], self.vqvae.embed_dim, **options),
            embedding, stacks, torch.cuda.graph_pool_handle())

    @contextmanager
    def _bind_cache(self, buffers, level):
        """Python bindings are capture-time constants, never replay-time state."""
        self._require_clean_attention()
        try:
            for block, (pk, pv) in zip(self.net.transformer.blocks, buffers.prefix_kv):
                block.attn.caching = level != 0
                block.attn.cached_k = pk if level not in (0, "prefill") else None
                block.attn.cached_v = pv if level not in (0, "prefill") else None
            yield
        finally:
            for block in self.net.transformer.blocks:
                block.attn.caching = False
                block.attn.cached_k = block.attn.cached_v = None

    def _stack_body(self, buffers, stack):
        # This is the entire captured region. Branches depend only on fixed
        # Python metadata. No sampling, quant-resi .item(), or tensor truth test.
        rope_index = 0 if stack.level in (0, "prefill") else stack.level - 1
        rope = (getattr(self.net, f"rope_cos_gen_{rope_index}"),
                getattr(self.net, f"rope_sin_gen_{rope_index}"))
        hidden = stack.inputs
        for block, (pk, pv) in zip(self.net.transformer.blocks, buffers.prefix_kv):
            hidden = block(hidden, attn_mask=stack.mask, rope_cos_sin=rope)
            if stack.level == "prefill":
                pk.copy_(block.attn.cached_k)
                pv.copy_(block.attn.cached_v)
            # Keep graph-private intermediates out of model attributes. The
            # recorded GPU operations still refer to their captured addresses.
            block.attn.cached_k = block.attn.cached_v = None
        if stack.output is not None:
            stack.output.copy_(hidden)

    def _capture(self, buffers, stack):
        # Static inputs/masks/KV/output buffers were allocated before capture.
        # Warm up on the same non-default stream used for capture.
        with torch.cuda.stream(self._capture_stream):
            for _ in range(self.warmup_iterations):
                with self._bind_cache(buffers, stack.level):
                    self._stack_body(buffers, stack)
        self._capture_stream.synchronize()
        with self._bind_cache(buffers, stack.level):
            with torch.cuda.graph(stack.graph, pool=buffers.pool, stream=self._capture_stream):
                self._stack_body(buffers, stack)

    @torch.no_grad()
    def activate(self):
        with self._lock, torch.cuda.device(self.device):
            if self._active or self._buffers:
                raise RuntimeError("CUDA graphs are already active")
            if not self._shapes:
                raise RuntimeError("configure graph shapes before activate")
            self._validate_model()
            if torch.is_autocast_enabled() or torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
                raise ValueError("CUDA graph candidate requires FP32, autocast off, TF32 off")
            if self.release_cublas_workspaces and not hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
                raise RuntimeError("this PyTorch build lacks cuBLAS workspace cleanup required by the benchmark adapter")
            self._replay_stream = torch.cuda.current_stream(self.device)
            self._capture_stream = torch.cuda.Stream(device=self.device)
            try:
                for batch, cfg in self._shapes:
                    buffers = self._allocate(batch, cfg)
                    self._buffers[batch, cfg] = buffers
                    # Drain buffer initialization and all earlier model work.
                    torch.cuda.synchronize(self.device)
                    for stack in buffers.stacks.values():
                        self._capture(buffers, stack)
                self._capture_stream.synchronize()
                self._replay_stream.wait_stream(self._capture_stream)
                self._require_clean_attention()
                self._active = True
            except BaseException:
                try:
                    self.deactivate()
                except Exception:
                    # Keep the capture/OOM error if CUDA itself prevents cleanup.
                    pass
                raise

    def deactivate(self):
        with self._lock:
            if self._capture_stream is None and not self._buffers:
                return
            with torch.cuda.device(self.device):
                torch.cuda.synchronize(self.device)
                for buffers in self._buffers.values():
                    for stack in buffers.stacks.values():
                        stack.graph.reset()
                self._buffers.clear()
                self._capture_stream = self._replay_stream = None
                self._active = False
                # PyTorch 2.6 retains cuBLAS workspaces per handle/stream, even
                # when a Stream object dies. Only the exclusive benchmark
                # adapter opts into this process-wide cleanup, AFTER graph reset.
                # Never enable it alongside other live CUDA graphs/workers.
                if self.release_cublas_workspaces:
                    torch._C._cuda_clearCublasWorkspaces()

    @staticmethod
    def _span(profiler, name, shape=None):
        return nullcontext() if profiler is None else profiler.span(name, input_shape=shape)

    def _prepare_prefix(self, buffers, prefix, eos):
        batch, p = buffers.batch, self.prefix_length
        buffers.tokens[:batch].copy_(prefix)
        if buffers.cfg:
            buffers.tokens[batch:].fill_(self.net.prefix_pad_id)
            buffers.tokens[batch:, 0].fill_(eos)
        torch.eq(buffers.tokens, self.net.prefix_pad_id, out=buffers.pad_mask)
        buffers.pbias.zero_().masked_fill_(buffers.pad_mask[:, None, None, :], -torch.inf)
        buffers.prefix_mask.copy_(buffers.pbias.expand(-1, 1, p, -1))
        buffers.prefix_input.copy_(self.net.transformer.wte(self.vqvae.encoder.wte(buffers.tokens)))
        buffers.latent.zero_()

    def _sample(self, logits, buffers, level):
        # Match upstream _sample_level exactly, including multinomial and ties.
        if buffers.cfg:
            t = buffers.cfg * (level / max(len(self.levels) - 1, 1))
            logits = (1.0 + t) * logits[:buffers.batch] - t * logits[buffers.batch:]
        codes = self.net._sample_level_raw(logits, temperature=1., top_k=1, top_p=0.)
        return torch.cat([codes, codes], dim=0) if buffers.cfg else codes

    @torch.no_grad()
    def generate(self, prefix, cfg, eos):
        return self._generate(prefix, cfg, eos, None)

    @torch.no_grad()
    def generate_profiled(self, prefix, cfg, eos, profiler):
        return self._generate(prefix, cfg, eos, profiler)

    def _generate(self, prefix, cfg, eos, profiler):
        with self._lock, torch.cuda.device(self.device):
            if not self._active:
                raise RuntimeError("activate CUDA graphs before generation")
            if torch.cuda.current_stream(self.device) != self._replay_stream:
                raise RuntimeError("use the activation's replay stream; static buffers cannot be shared across streams")
            if (prefix.ndim != 2 or prefix.shape[1] != self.prefix_length
                    or prefix.device != self.device or prefix.dtype != torch.long):
                raise ValueError("expected CUDA int64 [B, prefix_length] input")
            if not isinstance(cfg, (int, float)) or (prefix.shape[0], float(cfg)) not in self._buffers:
                raise ValueError("uncaptured (B, CFG); configure and activate outside request timing")
            if (not isinstance(eos, int) or not 0 <= eos < self.vqvae.encoder.wte.num_embeddings
                    or eos == self.net.prefix_pad_id):
                raise ValueError("EOS must be a valid non-padding vocabulary ID")
            if torch.is_autocast_enabled() or torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
                raise ValueError("autocast and TF32 must stay disabled for graph replay and eager sampling")
            self._require_clean_attention()
            buffers = self._buffers[prefix.shape[0], float(cfg)]
            net = self.net
            codes = []
            with self._span(profiler, "level_total_0"):
                self._prepare_prefix(buffers, prefix, eos)
                stack = buffers.stacks[0]
                with self._span(profiler, "level_0", stack.inputs.shape):
                    stack.graph.replay()
                hidden = net.transformer.ln_f(stack.output)
                logits = net.lm_head_l0(net._level0_slice(hidden, buffers.pad_mask))
                codes.append(self._sample(logits, buffers, 0))
            offset = 0
            for level in range(1, len(self.levels)):
                with self._span(profiler, f"level_total_{level}"):
                    if level == 1:
                        stack = buffers.stacks["prefill"]
                        with self._span(profiler, "cache_prefill", stack.inputs.shape):
                            stack.graph.replay()
                    embedded = self.vq.embeddings[level - 1](codes[-1])
                    _, inputs = self.vq.get_next_autoregressive_input(level - 1, buffers.latent, embedded)
                    if net.use_post_upsample_conv:
                        inputs = net._apply_post_upsample_conv_single(inputs, level - 1)
                    length = self.levels[level]
                    inputs = net.transformer.wte(inputs) + buffers.level_embedding[:, offset:offset + length, :]
                    stack = buffers.stacks[level]
                    stack.inputs.copy_(inputs)
                    # Target keys remain zero; only prefix padding is refreshed.
                    stack.mask[..., :self.prefix_length].copy_(buffers.pbias)
                    with self._span(profiler, f"level_{level}", stack.inputs.shape):
                        stack.graph.replay()
                    logits = net.lm_heads[level - 1](net.transformer.ln_f(stack.output))
                    codes.append(self._sample(logits, buffers, level))
                    offset += length
            # A fresh tensor owns the output; later replays cannot overwrite it.
            return torch.cat(codes, dim=1)[:buffers.batch]

    def profile_token_rows(self, prefix_length, levels):
        if int(prefix_length) != self.prefix_length or tuple(map(int, levels)) != self.levels:
            raise ValueError("profile workload differs from the captured model")
        return [self.prefix_length, *self.levels[1:]]
