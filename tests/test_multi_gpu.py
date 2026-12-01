"""M0/M1 boundary correctness on CPU; link measurements require two GPUs."""
import threading
import time
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from ncm_serving.engine import NCMLevelExecutor
from ncm_serving.multi_gpu import check_architecture, resolve_route, restore, short_stage
from test_prefix_kv import ROOT, toy, reference
from benchmarks import multi_gpu as bench


class WorkerLoopTests(unittest.TestCase):
    def test_architecture_and_route_guards(self):
        # M0 / preflight: logical IDs must be distinct, and topology selection
        # must never claim peer copies on a host-only link.
        a, b = torch.device("cuda:0"), torch.device("cuda:1")
        with patch.object(torch.cuda,"device_count",return_value=1):
            with self.assertRaisesRegex(ValueError,"distinct"):
                bench.check_devices([0,1])
        with patch.object(torch.cuda,"can_device_access_peer",return_value=False):
            self.assertEqual(resolve_route(a,b,"auto"),"host")
            with self.assertRaisesRegex(ValueError,"peer"):
                resolve_route(a,b,"peer")
        with patch.object(torch.cuda,"can_device_access_peer",return_value=True):
            self.assertEqual(resolve_route(a,b,"auto"),"peer")
            self.assertEqual(resolve_route(a,b,"host"),"host")
        props = [SimpleNamespace(name="same",major=8,minor=9,multi_processor_count=n)
                 for n in (4,8)]
        with patch.object(torch.cuda,"get_device_properties",side_effect=props):
            with self.assertRaisesRegex(ValueError,"architectures"):
                check_architecture(a,b)

    def test_all_three_deployments_drain_and_count_exact_rows(self):
        # M0/M1 / host queues: use the real threaded loop and bounded handoff;
        # this exercises batch-level arrival/row-level SLO accounting on CPU.
        inputs = (torch.tensor([[2], [3]]), torch.tensor([[5], [7]]))
        def result(p):
            return dict(codes=p+1, token_ids=p)
        oracle = [(p+1,p) for p in inputs]
        # Half of the second batch has an incorrect concept code but exact IDs.
        oracle[1][0][0] += 1
        workers = [SimpleNamespace(device=i, long_group=result) for i in range(2)]
        local = threading.local()
        lock = threading.Lock()
        live_packets = 0
        @contextmanager
        def device(i):
            local.device = i
            try:
                yield
            finally:
                del local.device
        def replica(ex, rid, prefix, seed, cfg):
            self.assertEqual(local.device,ex.device)
            return None,result(prefix)
        def first(ex, rid, prefix, seed, cfg, mode):
            nonlocal live_packets
            self.assertEqual(local.device,0)
            with lock:
                live_packets += 1
                self.assertLessEqual(live_packets,2)
            return SimpleNamespace(prefix=prefix, byte_counts={}), 0.
        def second(ex, packet, rid, route):
            nonlocal live_packets
            self.assertEqual(local.device,1)
            # Keep B busy while A produces another packet.
            time.sleep(.001)
            with lock:
                live_packets -= 1
            return packet.prefix, dict(copy_submit_ms=0.,copy_wait_ms=0.,restore_ms=0.,
                                       copy_start_monotonic=time.perf_counter())
        with (patch.object(torch.cuda, "device", side_effect=device),
              patch.object(bench, "execute", side_effect=replica),
              patch.object(bench, "short_stage", side_effect=first),
              patch.object(bench, "restore", side_effect=second)):
            for mode in ("replicas", "transfer", "rebuild"):
                w = bench.window(workers, mode, "host", inputs, oracle, 1., 2, 12,
                                 float("inf"), 10000., 1)
                self.assertEqual((w["requests"],w["correct"],w["timely"]), (12,9,9))
                self.assertFalse(w["p99_acceptance_sample_size"])
                self.assertEqual(live_packets,0)
                self.assertEqual(len(w["rows"]),6)
                self.assertGreaterEqual(w["p99_ms"], w["p50_ms"])



@unittest.skipUnless(ROOT, "set NCM_ROOT for actual-model CPU tests")
class BoundaryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.prefix = torch.tensor([[2,0,0,0,0], [3,4,5,0,0]])

    def pair(self, cut, cache=True):
        runtimes = [toy(), toy()]
        for rt in runtimes:
            rt.cfg.generation.top_k, rt.cfg.generation.top_p = 5, .8
        return [NCMLevelExecutor(rt, cut, prefix_cache=cache) for rt in runtimes]

    def test_reordered_packets_outputs_rng_and_payload(self):
        # M1 / continuation: two independently seeded requests cross at each
        # split, with different CFG/PAD. Resume in reverse order on worker B.
        for cut in (1, 2):
            for cache in (False, True):
                src, dst = self.pair(cut, cache)
                saved = []
                ambient = torch.get_rng_state()
                for i, mode in enumerate(("rebuild", "transfer")):
                    rid, seed, cfg = str(i), 41+i, float(i)
                    prefix = self.prefix.roll(i, dims=0)
                    expected = reference(src.runtime, prefix, cfg, seed)
                    local = src.submit("local", prefix, seed=seed, cfg=cfg)
                    src.short_group(local)
                    local = src.handoff(local)
                    src.long_group(local)
                    packet, _ = short_stage(src, rid, prefix, seed, cfg, mode)
                    self.assertEqual(bool(packet.byte_counts["kv"]), cache and mode=="transfer")
                    self.assertEqual("latent" in packet.values, cut>1 and mode=="transfer")
                    saved.append((packet, rid, expected, local.cpu_rng))
                for packet, rid, expected, rng in reversed(saved):
                    moved, stats = restore(dst, packet, rid)
                    with self.assertRaisesRegex(ValueError, "configured split"):
                        dst.handoff(moved)
                    actual = dst.long_group(moved)
                    self.assertEqual(stats["route"], "host")
                    self.assertTrue(torch.equal(rng, moved.cpu_rng))
                    for key in ("codes", "token_ids"):
                        self.assertTrue(torch.equal(expected[key],actual[key]))
                    with self.assertRaisesRegex(ValueError, "consumed"):
                        restore(dst, packet, rid)
                self.assertFalse(src.states or dst.states)
                self.assertTrue(torch.equal(torch.get_rng_state(), ambient))

    def test_identity_timeout_cancel_failed_reconstruction(self):
        src, dst = self.pair(1)
        def produce():
            return short_stage(src, "r", self.prefix, 31, 0, "rebuild")[0]
        packet = produce()
        with self.assertRaisesRegex(ValueError, "ID mismatch"):
            restore(dst, packet, "wrong")
        with patch.object(dst, "model_id", "wrong"), self.assertRaisesRegex(ValueError, "model"):
            restore(dst, packet, "r")
        dst.submit("r", self.prefix, seed=1)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            restore(dst, packet, "r")
        dst.cancel(dst.states["r"])
        packet.cancel()
        with self.assertRaisesRegex(ValueError, "consumed"):
            restore(dst, packet, "r")
        packet = produce()
        with self.assertRaises(TimeoutError):
            restore(dst, packet, "r", deadline=time.perf_counter()-1)
        self.assertFalse(packet.values)
        packet = produce()
        with patch("ncm_serving.multi_gpu.prefix_kv.prefill", side_effect=RuntimeError("injected")):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                restore(dst, packet, "r")
        self.assertFalse(src.states or dst.states or packet.values)


if __name__ == "__main__":
    unittest.main()
