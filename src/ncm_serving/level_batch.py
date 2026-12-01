"""S0 whole-request and S4 level batching on one device with one model."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from itertools import count
from math import isfinite
from time import perf_counter

import torch

from .engine import LevelState, NCMLevelExecutor


@dataclass(eq=False)
class Row:
    request_id: str
    prefix: torch.Tensor
    cfg: float
    seed: int
    ready: float
    sampling: tuple[float, int, float]
    cpu_rng: torch.Tensor | None = None
    device_rng: torch.Tensor | None = None


@dataclass(eq=False)
class Cohort:
    rows: list[Row]
    state: LevelState
    ready: float


class _RowExecutor(NCMLevelExecutor):
    rows: list[Row]

    def _sample_codes(self, state, logits):
        # S4 / sampling: restore each row's generator at the exact draw boundary.
        # _step's enclosing RNG scope restores the caller's external RNG.
        codes = []
        for index, row in enumerate(self.rows):
            if self.device.type == "cuda":
                torch.cuda.set_rng_state(row.device_rng, self.device)
            else:
                torch.set_rng_state(row.cpu_rng)
            codes.append(self.net._sample_level_raw(logits[index:index + 1], *row.sampling))
            if self.device.type == "cuda":
                row.device_rng = torch.cuda.get_rng_state(self.device)
            else:
                row.cpu_rng = torch.get_rng_state()
        return torch.cat(codes)


class LevelBatchServer:
    """One prefix row per request. Call dispatch() between arrivals or cancellations.

    The caller owns returned results. Completed/cancelled requests are retired.
    One event loop owns this scheduler. Each submission snapshots the model's sampling settings.
    """

    def __init__(self, runtime, *, policy="level", max_batch=8, max_wait_ms=2.0,
                 split=5, prefix_cache=True, active_limit=None, observe=None,
                 move_prefix_kv=False, stack_options=None):
        if policy not in ("whole", "level"):
            raise ValueError("policy must be whole or level")
        if max_batch < 1 or not isfinite(max_wait_ms) or max_wait_ms < 0:
            raise ValueError("invalid batch limit or wait time")
        self.executor = _RowExecutor(runtime, split, prefix_cache=prefix_cache, record_trace=False,
                                     move_prefix_kv=move_prefix_kv, stack_options=stack_options)
        self.policy = policy
        self.max_batch = max_batch
        self.max_wait = max_wait_ms / 1000
        # S4 / admission: unadmitted prefixes stay on CPU while KV slots are busy.
        self.active_limit = 2 * max_batch if active_limit is None else active_limit
        if self.active_limit < max_batch:
            raise ValueError("active_limit must accommodate a full batch")
        self.observe = observe
        self.waiting = defaultdict(deque)
        self.active: list[Cohort] = []
        self.requests: dict[str, Row] = {}
        self.serial = count()

    def submit(self, request_id, prefix, *, seed, cfg=0., ready_at=None):
        if request_id in self.requests:
            raise ValueError("duplicate request_id")
        if cfg not in (0., 1.):
            raise ValueError("unsupported CFG")
        if prefix.shape != (1, self.executor.net.prefix_len) or prefix.dtype != torch.long:
            raise ValueError("submit one prefix row with model prefix length and dtype long")
        if prefix.device.type != "cpu" or not (prefix != self.executor.runtime.pad).any():
            raise ValueError("submit a CPU prefix with at least one non-padding token")
        # S0/S4 / admission: retain the submitted tokens if the caller reuses its input buffer.
        now = perf_counter()
        if ready_at is not None and (not isfinite(ready_at) or ready_at > now):
            raise ValueError("ready_at must be an elapsed perf_counter arrival time")
        g = self.executor.runtime.cfg.generation
        sampling = float(g.temperature), int(g.top_k), float(g.top_p)
        row = Row(request_id, prefix.clone(), cfg, seed, now if ready_at is None else ready_at, sampling)
        self.waiting[cfg, sampling].append(row)
        self.requests[request_id] = row

    def _start(self, rows):
        ex = self.executor
        # S4 / failed admission: initialize every generator before registering
        # an active state so one bad seed cannot leave an orphaned GPU slot.
        for row in rows:
            row.cpu_rng = torch.Generator().manual_seed(row.seed).get_state()
            if ex.device.type == "cuda":
                row.device_rng = torch.Generator(device=ex.device).manual_seed(row.seed).get_state()
        return ex.submit(str(next(self.serial)), torch.cat([r.prefix for r in rows]),
                         seed=rows[0].seed, cfg=rows[0].cfg)

    def _repack(self, selection):
        # S4 / regroup: logical order is [all conditional rows, all null rows].
        # Copy immutable KV only when combining cohorts or removing a member.
        old = selection[0][0].state
        def gather(field):
            pieces = []
            for branch in range(2 if old.cfg else 1):
                for group, indices in selection:
                    tensor = field(group.state)
                    offset = branch * len(group.rows)
                    if indices == list(range(len(group.rows))):
                        pieces.append(tensor.narrow(0, offset, len(indices)))
                    else:
                        pieces.extend(tensor.narrow(0, offset + i, 1) for i in indices)
            return torch.cat(pieces)

        cache = None
        if old.prefix_kv is not None:
            cache = tuple(tuple(gather(lambda s: s.prefix_kv[layer][part]) for part in range(2))
                          for layer in range(len(old.prefix_kv)))
        state = replace(old, request_id=str(next(self.serial)),
                        original_batch=sum(len(idx) for _, idx in selection),
                        prefix=gather(lambda s: s.prefix), pad_mask=gather(lambda s: s.pad_mask),
                        pad_bias=gather(lambda s: s.pad_bias), latent=gather(lambda s: s.latent),
                        codes=[gather(lambda s: s.codes[i]) for i in range(len(old.codes))],
                        prefix_kv=cache)
        self.executor.states[state.request_id] = state
        for group, _ in selection:
            self.executor.cancel(group.state)
        return state

    def cancel(self, request_id):
        row = self.requests[request_id]
        key = row.cfg, row.sampling
        queue = self.waiting.get(key)
        # S4 / cancellation: compact survivors immediately, releasing the old KV allocation.
        if queue and any(item is row for item in queue):
            queue.remove(row)
            if not queue:
                del self.waiting[key]
        else:
            for i, group in enumerate(self.active):
                keep = [j for j, item in enumerate(group.rows) if item is not row]
                if len(keep) == len(group.rows):
                    continue
                if keep:
                    state = self._repack([(group, keep)])
                    self.active[i] = Cohort([group.rows[j] for j in keep], state, group.ready)
                else:
                    self.executor.cancel(group.state)
                    self.active.pop(i)
                break
        del self.requests[request_id]

    def _select(self, now):
        # S0/S4 / fairness: first eligible ready-time wins. Limit intentional
        # batching delay on admission; once running, a cohort can proceed immediately.
        slots = self.active_limit - sum(len(group.rows) for group in self.active)
        choices = [(group.ready, group) for group in self.active]
        for key, pending in self.waiting.items():
            if pending and slots > 0:
                if len(pending) >= min(slots, self.max_batch) or now >= pending[0].ready + self.max_wait:
                    choices.append((pending[0].ready, key))
        return min(choices, key=lambda item: item[0])[1] if choices else None

    def wake_at(self):
        """Absolute perf_counter time of the next dispatch if there are no new arrivals."""
        now = perf_counter()
        if self._select(now) is not None:
            return now
        return min((q[0].ready + self.max_wait for q in self.waiting.values() if q), default=None)

    @torch.no_grad()
    def dispatch(self):
        now = perf_counter()
        selected = self._select(now)
        if selected is None:
            return {}
        started = perf_counter()
        ex = self.executor
        state = None
        groups = []
        rows = []
        try:
            if isinstance(selected, Cohort):
                groups = [selected]
                rows = list(selected.rows)
                for group in self.active:
                    if (group is not selected and group.state.next_level == selected.state.next_level
                            and group.state.cfg == selected.state.cfg
                            and group.rows[0].sampling == selected.rows[0].sampling
                            and len(rows) + len(group.rows) <= self.max_batch):
                        rows.extend(group.rows)
                        groups.append(group)
                state = selected.state if len(groups) == 1 else self._repack(
                    [(g, list(range(len(g.rows)))) for g in groups])
                selected_ids = {id(g) for g in groups}
                self.active = [g for g in self.active if id(g) not in selected_ids]
            else:
                slots = self.active_limit - sum(len(g.rows) for g in self.active)
                pending = self.waiting[selected]
                rows = [pending.popleft() for _ in range(min(slots, self.max_batch, len(pending)))]
                if not pending:
                    del self.waiting[selected]
                state = self._start(rows)
            regroup_ms = (perf_counter() - started) * 1000
            level = state.next_level
            ex.rows = rows
            stop = len(ex.levels) if self.policy == "whole" else level + 1
            while state.next_level < stop:
                ex._step(state, "A" if state.next_level < ex.split else "B")
                if state.next_level == ex.split:
                    state = ex.handoff(state)
            result = {}
            if state.next_level == len(ex.levels):
                outputs = ex.finish(state)
                for i, row in enumerate(rows):
                    result[row.request_id] = {k: tensor[i:i+1] for k, tensor in outputs.items()}
                    del self.requests[row.request_id]
            else:
                self.active.append(Cohort(rows, state, perf_counter()))
            if self.observe:
                self.observe(level, stop, len(rows), regroup_ms,
                             (now - min(g.ready for g in groups)) * 1000 if groups
                             else (now - min(r.ready for r in rows)) * 1000)
            return result
        except BaseException:
            if state is not None:
                ex.abort(state)
            failed = {id(g) for g in groups}
            self.active = [g for g in self.active if id(g) not in failed]
            for g in groups:
                ex.abort(g.state)
            for row in rows:
                self.requests.pop(row.request_id, None)
            raise
        finally:
            ex.rows = []
