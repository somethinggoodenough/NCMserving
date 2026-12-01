import os
import unittest
from unittest.mock import patch

import torch

from ncm_serving.level_batch import LevelBatchServer
from test_prefix_kv import toy, reference


@unittest.skipUnless(os.environ.get("NCM_ROOT"), "requires pinned NCM checkout")
class LevelBatchTests(unittest.TestCase):
    def test_later_invalid_seed_releases_entire_admission(self):
        rt = toy()
        s = LevelBatchServer(rt, max_wait_ms=0, max_batch=2, split=1)
        p = torch.tensor([[2, 3, 0, 0, 0]])
        s.submit("good", p, seed=10)
        s.submit("bad", p, seed=2**80)
        with self.assertRaises((RuntimeError, OverflowError)):
            s.dispatch()
        self.assertFalse(s.requests)
        self.assertFalse(s.waiting)
        self.assertFalse(s.active)
        self.assertFalse(s.executor.states)
        s.submit("good", p, seed=10)
        while s.requests:
            result = s.dispatch()
        torch.testing.assert_close(result["good"]["codes"], reference(rt, p, 0, 10)["codes"])

    def test_sampling_frozen_at_admission(self):
        rt = toy()
        s = LevelBatchServer(rt, max_wait_ms=0, max_batch=2, split=1)
        p = torch.tensor([[2, 3, 0, 0, 0]])
        expected = reference(rt, p, 0, 88)
        s.submit("first", p, seed=88)
        rt.cfg.generation.top_k, rt.cfg.generation.top_p = 5, .8
        expected_other = reference(rt, p, 0, 99)
        s.submit("other", p, seed=99)
        self.assertEqual(len(s.waiting), 2)
        results = {}
        while s.requests:
            results.update(s.dispatch())
        torch.testing.assert_close(results["first"]["codes"], expected["codes"])
        torch.testing.assert_close(results["other"]["codes"], expected_other["codes"])
        self.assertFalse(s.waiting)

    def test_regroup_cancel_and_independent_rng(self):
        torch.set_num_threads(1)
        rt = toy()
        rt.cfg.generation.top_k, rt.cfg.generation.top_p = 5, .8
        inputs = [torch.tensor([p]) for p in [[2, 0, 0, 0, 0], [3, 4, 5, 0, 0],
                                                [7, 1, 0, 0, 0], [8, 6, 0, 0, 0]]]
        for policy in ("whole", "level"):
            for cfg in (0, 1):
                expected = [reference(rt, p, cfg, 21 + i) for i, p in enumerate(inputs)]
                singleton_rng = []
                for i, p in enumerate(inputs):
                    single = LevelBatchServer(rt, max_batch=1, split=1)
                    single.submit("one", p, cfg=cfg, seed=21+i)
                    row = single.requests["one"]
                    while single.requests:
                        single.dispatch()
                    singleton_rng.append(row.cpu_rng)
                events = []
                s = LevelBatchServer(rt, policy=policy, max_batch=4, max_wait_ms=0,
                                     split=1, observe=lambda *args: events.append(args))
                before = torch.get_rng_state()
                s.submit("0", inputs[0], seed=21, cfg=cfg)
                tracked = {"0": s.requests["0"]}
                result = s.dispatch()
                for i in (1, 2, 3):
                    # S4 / fairness: these arrived while the previous level was on-device.
                    s.submit(str(i), inputs[i], seed=21+i, cfg=cfg, ready_at=0)
                    tracked[str(i)] = s.requests[str(i)]
                if policy == "level":
                    s.dispatch()
                    s.cancel("2")
                else:
                    s.cancel("2")
                while s.requests:
                    result.update(s.dispatch())
                self.assertEqual(set(result), {"0", "1", "3"})
                for i in (0, 1, 3):
                    self.assertTrue(torch.equal(tracked[str(i)].cpu_rng, singleton_rng[i]))
                    for k in ("codes", "token_ids"):
                        torch.testing.assert_close(result[str(i)][k], expected[i][k], rtol=0, atol=0)
                if policy == "level":
                    self.assertIn((1, 2, 3), [e[:3] for e in events])
                self.assertTrue(torch.equal(before, torch.get_rng_state()))
                self.assertFalse(s.executor.states)

    def test_regroup_error_releases_all_slots(self):
        rt = toy()
        s = LevelBatchServer(rt, max_wait_ms=0, max_batch=2, split=1)
        prefix = torch.tensor([[9, 1, 0, 0, 0]])
        for i in (0, 1):
            s.submit(str(i), prefix, seed=i, ready_at=0)
            s.dispatch()
        with patch.object(rt.net, "_sample_level_raw", side_effect=ValueError("sampling failed")):
            with self.assertRaisesRegex(ValueError, "sampling failed"):
                s.dispatch()
        self.assertFalse(s.requests)
        self.assertFalse(s.active)
        self.assertFalse(s.executor.states)
