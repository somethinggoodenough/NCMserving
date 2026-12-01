"""Public serving facade for synchronous single-device requests."""

from __future__ import annotations

from uuid import uuid4

import torch

from .engine import NCMLevelExecutor
from .scheduler import TwoGroupScheduler


class NCMServingSystem:
    def __init__(self, runtime, *, split: int = 5, prefix_cache=False, record_trace=True,
                 move_prefix_kv=False, stack_options=None):
        self.runtime = runtime
        self.executor = NCMLevelExecutor(runtime, split=split, prefix_cache=prefix_cache,
                                         record_trace=record_trace, move_prefix_kv=move_prefix_kv,
                                         stack_options=stack_options)
        self.scheduler = TwoGroupScheduler(self.executor)
        self._closed = False

    def close(self):
        """Release captured graph pools and the optional fused CUDA module."""
        # Stage S1/S2 / teardown: retain stack resources while any queued
        # request could still resume, then release them on the executor device.
        if self.executor.states:
            raise RuntimeError("finish or cancel outstanding requests before close")
        if self.executor.stack_backend:
            self.executor.stack_backend.close()
        self._closed = True

    def submit_prefixes(
        self,
        prefixes: torch.Tensor,
        *,
        seed: int,
        cfg: float = 0.0,
        request_id: str | None = None,
    ) -> str:
        if self._closed:
            raise RuntimeError("serving system is closed")
        request_id = request_id or uuid4().hex
        self.scheduler.submit(request_id, prefixes, seed=seed, cfg=cfg)
        return request_id

    def generate_prefixes(
        self,
        prefixes: torch.Tensor,
        *,
        seed: int,
        cfg: float = 0.0,
        request_id: str | None = None,
    ) -> dict[str, torch.Tensor]:
        request_id = self.submit_prefixes(
            prefixes, seed=seed, cfg=cfg, request_id=request_id
        )
        return self.scheduler.run_until_complete(request_id)

    def generate_text(
        self,
        prompts: list[str],
        *,
        seed: int,
        cfg: float = 0.0,
        request_id: str | None = None,
    ) -> dict:
        prefixes = self.runtime.encode(prompts)
        result = self.generate_prefixes(
            prefixes, seed=seed, cfg=cfg, request_id=request_id
        )
        return {
            "texts": self.runtime.decode(result["token_ids"]),
            "token_ids": result["token_ids"].detach().cpu(),
            "codes": result["codes"].detach().cpu(),
        }
