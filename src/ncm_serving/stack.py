"""Stage S1 and S2 transformer-stack candidates for the single-device executor."""
from dataclasses import dataclass
import weakref

import torch

from . import prefix_kv as kv
from .fused_qk import FusedQK


@dataclass(frozen=True)
class StackOptions:
    double_prefill: bool = False
    fixed_kv: bool = False
    fused_qk: bool = False
    graph_shapes: tuple[tuple[int, float], ...] = ()


class StackBackend:
    """One executor, one submission stream, request-owned KV between calls."""

    def __init__(self, net, options):
        self.net = net
        self.options = options
        self.device = next(net.parameters()).device
        if (options.graph_shapes or options.fused_qk) and self.device.type != "cuda":
            raise ValueError("graph replay and fused QK require CUDA")
        if options.fused_qk and any(not b.attn.use_qk_norm or b.attn.n_embd // b.attn.n_head != 64
                                    for b in net.transformer.blocks):
            raise ValueError("fused QK requires 64-wide normalized heads")
        self.fused = FusedQK(self.device) if options.fused_qk else None
        self.kwargs = dict(capacity=max(net.levels) if options.fixed_kv else 0, fused=self.fused)
        self.graphs = {}
        self.stream = None
        self.closed = False
        try:
            if options.graph_shapes:
                if (torch.is_autocast_enabled("cuda") or torch.backends.cuda.matmul.allow_tf32
                        or torch.backends.cudnn.allow_tf32):
                    raise ValueError("capture requires FP32 with TF32 disabled")
                self.stream = torch.cuda.current_stream(self.device)
                with torch.cuda.device(self.device):
                    for batch, cfg in options.graph_shapes:
                        if batch <= 0 or cfg not in (0., 1.):
                            raise ValueError("invalid graph batch or CFG")
                        self.graphs[batch, cfg] = _ShapeGraphs(self, batch * (2 if cfg else 1))
        except BaseException:
            self.close()
            raise

    def prefill_eager(self, inputs, bias):
        if self.options.double_prefill:
            # Stage S1 / two-pass control: level 0 first without cache, then
            # independently build KV. Single-pass computes hidden + KV together.
            net = self.net
            hidden = inputs
            mask = bias.expand(-1, 1, inputs.size(1), -1)
            rope = net.rope_cos_gen_0, net.rope_sin_gen_0
            for block in net.transformer.blocks:
                hidden = block(hidden, attn_mask=mask, rope_cos_sin=rope)
            hidden = net.transformer.ln_f(hidden)
            _, caches = kv.prefill(net, inputs, bias, **self.kwargs)
            return hidden, caches
        return kv.prefill(self.net, inputs, bias, **self.kwargs)

    def shape(self, state):
        if self.closed:
            raise RuntimeError("stack backend is closed")
        shape = self.graphs.get((state.original_batch, state.cfg))
        if shape and (self.stream != torch.cuda.current_stream(self.device)
                      or torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32):
            raise RuntimeError("graph replay requires its capture stream with TF32 off")
        return shape

    def prefill(self, state):
        shape = self.shape(state)
        if shape:
            return shape.prefill(state.prefix, state.pad_bias)
        return self.prefill_eager(state.prefix, state.pad_bias)

    def target(self, state, inputs, head):
        shape = self.shape(state)
        if shape:
            return shape.target(inputs, state.pad_bias, state.prefix_kv, head)
        return kv.target_logits(self.net, inputs, state.prefix_kv, state.pad_bias, head, **self.kwargs)

    def close(self):
        self.closed = True
        if self.graphs:
            torch.cuda.synchronize(self.device)
            self.graphs.clear()
        if self.fused:
            self.fused.close()


class _ShapeGraphs:
    @torch.no_grad()
    def __init__(self, backend, rows):
        # Stage S1 / fixed-shape stack capture: group by logical B and CFG.
        # Only deterministic transformer stacks enter capture; sampling stays
        # in the executor's request-local RNG scope.
        net, device = backend.net, backend.device
        p, width = net.prefix_len, net.config.n_embd
        self.prefix = torch.zeros(rows, p, width, device=device)
        self.bias = torch.zeros(rows, 1, 1, p, device=device)
        self.resident = None
        self.targets = []
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        pool = torch.cuda.graph_pool_handle()

        def capture(fn):
            with torch.cuda.stream(stream):
                for _ in range(3):
                    fn()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool, stream=stream):
                output = fn()
            return graph, output

        # Persistent input KV lives outside the shared graph pool. Graph outputs
        # only need to survive until the next replay on the same stream.
        heads = net.transformer.blocks[0].attn.n_head
        shape = (rows, heads, p + backend.kwargs["capacity"], width // heads)
        self.caches = tuple((self.prefix.new_empty(shape), self.prefix.new_empty(shape))
                            for _ in net.transformer.blocks)

        def prefill():
            hidden, cache = backend.prefill_eager(self.prefix, self.bias)
            self._copy_prefix(cache)
            return hidden

        torch.cuda.synchronize(device)
        self.prefix_graph, self.hidden = capture(prefill)
        for head, length in enumerate(net.levels[1:]):
            x = self.prefix.new_zeros((rows, length, width))
            stream.wait_stream(torch.cuda.current_stream(device))
            graph, output = capture(lambda: kv.target_logits(net, x, self.caches, self.bias,
                                                             head, **backend.kwargs))
            self.targets.append((x, graph, output))
        torch.cuda.current_stream(device).wait_stream(stream)

    def _copy_prefix(self, cache):
        p = self.prefix.shape[1]
        for targets, sources in zip(self.caches, cache):
            for dest, src in zip(targets, sources):
                dest[:, :, :p].copy_(src[:, :, :p])

    def prefill(self, prefix, bias):
        self.prefix.copy_(prefix)
        self.bias.copy_(bias)
        self.prefix_graph.replay()
        # Stage S1 / interleaving: return independent KV so the next request
        # may overwrite the graph inputs immediately, even at the same shape.
        caches = tuple((k.clone(), v.clone()) for k, v in self.caches)
        self.resident = weakref.ref(caches[0][0])
        return self.hidden, caches

    def target(self, x, bias, cache, head):
        if self.resident is None or self.resident() is not cache[0][0]:
            self._copy_prefix(cache)
            self.bias.copy_(bias)
            self.resident = weakref.ref(cache[0][0])
        inputs, graph, output = self.targets[head]
        inputs.copy_(x)
        graph.replay()
        return output
