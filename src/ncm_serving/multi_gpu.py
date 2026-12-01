"""Fixed concept-level boundaries for two serial, device-local workers."""

from dataclasses import dataclass, field
import json
import threading
import time

import torch

from . import prefix_kv


def size_bytes(tensor):
    return tensor.numel() * tensor.element_size()


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def check_backend(executor):
    # M1 / payload format: only prefix-length K/V is transferred. A fixed-KV
    # buffer also contains transient target capacity. Fused math requires its
    # own destination parity gate before sharing the same payload contract.
    backend = executor.stack_backend
    if backend and (backend.options.fixed_kv or backend.options.fused_qk):
        raise ValueError("multi-device boundary needs standard prefix KV layout and math")


def check_architecture(source, target):
    if source.type != target.type:
        raise ValueError("mixed CPU and CUDA execution cannot continue the same RNG")
    if source.type == "cuda" and source != target:
        a, b = [torch.cuda.get_device_properties(d) for d in (source, target)]
        if (a.name, a.major, a.minor, a.multi_processor_count) != (
                b.name, b.major, b.minor, b.multi_processor_count):
            raise ValueError("cross-device RNG continuation requires matching GPU architectures")


def resolve_route(source, target, requested):
    # M0 / topology: do not silently label host staging as direct transport.
    if requested not in ("auto", "host", "peer"):
        raise ValueError("unknown transfer route")
    both_cuda = source.type == target.type == "cuda"
    peer = (both_cuda and source != target
            and torch.cuda.can_device_access_peer(source.index, target.index)
            and torch.cuda.can_device_access_peer(target.index, source.index))
    if requested == "peer" and not peer:
        raise ValueError("requested peer copy requires peer access in both directions")
    return "peer" if peer and requested != "host" else "host"


@dataclass
class BoundaryPacket:
    """One in-process delivery. Only a single worker may consume or cancel it."""

    meta: dict
    values: dict
    byte_counts: dict
    source: torch.device
    consumed: bool = False
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def take(self, request_id):
        with self._lock:
            if self.consumed:
                raise ValueError("boundary packet already consumed")
            if self.meta["request_id"] != request_id:
                raise ValueError("request ID mismatch")
            values, self.values = self.values, {}
            self.consumed = True
            return values

    def cancel(self):
        # M1 / cancellation: drop all source storage held by an in-flight job.
        self.take(self.meta["request_id"]).clear()


@torch.no_grad()
def short_stage(executor, request_id, prefix, seed, cfg, mode):
    """Produce a self-contained packet from pretokenized CPU input."""
    if mode not in ("transfer", "rebuild") or prefix.device.type != "cpu":
        raise ValueError("boundary requires CPU token IDs and transfer or rebuild mode")
    check_backend(executor)
    state = executor.submit(request_id, prefix, seed=seed, cfg=cfg)
    try:
        executor.short_group(state)
        synchronize(executor.device)
        started = time.perf_counter()
        # M1 / packing: carry one copy of each sampled code. The null CFG
        # branch has identical codes. Both workers can embed the CPU tokens
        # locally to recover padding, prefix embeddings and level embeddings.
        meta = dict(request_id=request_id, model=executor.model_id, cfg=cfg,
                    split=state.next_level, mode=mode, cache=executor.prefix_cache)
        values = dict(tokens=prefix.clone(), codes=torch.cat(
            [code[:state.original_batch] for code in state.codes], dim=1),
            cpu_rng=state.cpu_rng, cuda_rng=state.device_rng)
        # M0 / transfer budget: at split=1 the latent is still all zeros.
        if mode == "transfer" and executor.split > 1:
            values["latent"] = state.latent
        if mode == "transfer" and state.prefix_kv is not None:
            values["kv"] = state.prefix_kv
        byte_counts = {name: size_bytes(tensor) for name, tensor in values.items()
                       if tensor is not None and name != "kv"}
        byte_counts["kv"] = sum(size_bytes(t) for pair in values.get("kv", ()) for t in pair)
        byte_counts["metadata_json"] = len(json.dumps(meta, separators=(",", ":")).encode())
        packet = BoundaryPacket(meta, values, byte_counts, executor.device)
        synchronize(executor.device)
        state.status = "transferred"
        state.prefix_kv = None
        del executor.states[request_id]
        return packet, (time.perf_counter() - started) * 1000
    except BaseException:
        executor.abort(state)
        raise


@torch.no_grad()
def restore(executor, packet, request_id, route="auto", deadline=None):
    """Consume the packet or reject it, leaving no partially registered request."""
    meta = packet.meta
    check_backend(executor)
    check_architecture(packet.source, executor.device)
    if (meta["model"], meta["split"], meta["cache"]) != (
            executor.model_id, executor.split, executor.prefix_cache):
        raise ValueError("model/config/split mismatch")
    if request_id in executor.states:
        raise ValueError("duplicate request ID at receiver")
    route = resolve_route(packet.source, executor.device, route)
    values = packet.take(request_id)
    if deadline is not None and time.perf_counter() >= deadline:
        raise TimeoutError("boundary expired")

    # M0 / transport: host explicitly stages via CPU. Peer uses contiguous,
    # same-dtype CUDA device copies. Synchronize once to measure exposed wait.
    start = time.perf_counter()
    def copy_to_worker(value):
        if route == "host":
            value = value.cpu()
        return value.to(executor.device, non_blocking=(route == "peer"))

    codes = copy_to_worker(values["codes"])
    cache = tuple(tuple(copy_to_worker(t) for t in pair) for pair in values.get("kv", ()))
    latent = copy_to_worker(values["latent"]) if "latent" in values else None
    enqueued = time.perf_counter()
    synchronize(executor.device)
    arrived = time.perf_counter()
    # M1 / destination reconstruction: submit recreates mask, embeddings and
    # the zero initial latent from tokens. The seed is immediately replaced
    # with the exact generator state recorded at the boundary.
    state = executor.submit(request_id, values["tokens"], seed=0, cfg=meta["cfg"])
    try:
        state.next_level = meta["split"]
        # M1 / ownership: a restored worker owns the B-stage state. It
        # cannot issue a second local A/B handoff at the same boundary.
        state.handed_off = True
        if state.cfg:
            codes = torch.cat((codes, codes), dim=0)
        state.codes = list(codes.split(executor.levels[:executor.split], dim=1))
        state.cpu_rng, state.device_rng = values["cpu_rng"], values["cuda_rng"]
        if latent is not None:
            state.latent = latent
        elif meta["mode"] == "rebuild":
            for i, code in enumerate(state.codes[:-1]):
                embedded = executor.vq.embeddings[i](code)
                state.latent, _ = executor.vq.get_next_autoregressive_input(i, state.latent, embedded)
        if cache:
            state.prefix_kv = cache
        elif executor.prefix_cache:
            if executor.stack_backend:
                _, state.prefix_kv = executor.stack_backend.prefill(state)
            else:
                _, state.prefix_kv = prefix_kv.prefill(executor.net, state.prefix, state.pad_bias)
        synchronize(executor.device)
        if deadline is not None and time.perf_counter() >= deadline:
            raise TimeoutError("boundary expired during transport or restoration")
        return state, dict(route=route, copy_submit_ms=1000*(enqueued-start),
                           copy_wait_ms=1000*(arrived-enqueued),
                           copy_start_monotonic=start,
                           restore_ms=1000*(time.perf_counter()-arrived))
    except BaseException:
        executor.abort(state)
        raise
