"""Stage S1/S2 parity checks for graph replay, request isolation and fused QK."""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from validate_prefix_kv import SEED, dump, exact, load_data
from ncm_serving.engine import NCMLevelExecutor
from ncm_serving.fused_qk import FusedQK, FusedQKUnavailable
from ncm_serving.prefix_kv import rotate
from ncm_serving.runtime import load_wmt14_runtime
from ncm_serving.stack import StackBackend, StackOptions


@torch.no_grad()
def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    rt = load_wmt14_runtime(args.ncm_root, args.checkpoint_dir, args.tokenizer_dir)
    p, _ = load_data(rt, args.data_dir)
    eager = NCMLevelExecutor(rt)
    candidate = NCMLevelExecutor(rt, prefix_cache=True)
    out = dict(fused_max_abs={}, cells=[])
    kernel = None
    try:
        kernel = FusedQK(candidate.device)
        # Stage S2 / operator parity across all real head/level shapes with
        # trained Q/K projection and norm weights, including padded prompts.
        net = rt.net
        hidden = net.transformer.wte(rt.tokenizer.vqvae.encoder.wte(p[:3].cuda()))
        for block in net.transformer.blocks:
            attn = block.attn
            for i, length in enumerate((net.prefix_len, *net.levels[1:])):
                x = hidden[:, :length]
                q, k, _ = attn.c_attn(x).chunk(3, dim=-1)
                q, k = (t.view(3, length, attn.n_head, -1).transpose(1, 2) for t in (q,k))
                offset = net.prefix_len if i else 0
                rope = tuple(getattr(net, f"rope_{s}_gen_{max(0,i-1)}")[offset:offset+length]
                             for s in ("cos","sin"))
                fused = kernel(q, k, attn.q_norm, attn.k_norm, *rope)
                for got, ref in zip(fused,(rotate(attn.q_norm(q),*rope),rotate(attn.k_norm(k),*rope))):
                    torch.testing.assert_close(got,ref,atol=1e-4,rtol=1e-3)
                    out["fused_max_abs"][length] = max(out["fused_max_abs"].get(length,0.),
                                                        (got-ref).abs().max().item())
        out["fused_qk"] = {"status":"PASS"}
    except FusedQKUnavailable as exc:
        out["fused_qk"] = {"status":"UNSUPPORTED","reason":str(exc)}
    finally:
        if kernel:
            kernel.close()
    for batch in (2,3):
        for cfg in (0,1):
            backend = StackBackend(rt.net, StackOptions(graph_shapes=((batch,cfg),)))
            candidate.stack_backend = backend
            try:
                # Stage S1 / interleaved replay, including short final batches
                # through the fallback and stale resident KV after cancellation.
                for top_k, top_p in ((1,0.), (5,.8)):
                    rt.cfg.generation.top_k, rt.cfg.generation.top_p = top_k, top_p
                    sizes = (batch, batch, 1)
                    states = []
                    expected = []
                    for i, size in enumerate(sizes):
                        prefix = p[i*batch:i*batch+size]
                        seed = SEED + i
                        s = eager.submit(str(i), prefix, seed=seed, cfg=cfg)
                        eager.short_group(s)
                        s = eager.handoff(s)
                        expected.append((eager.long_group(s), s.cpu_rng, s.device_rng))
                        c = candidate.submit(str(i), prefix, seed=seed, cfg=cfg)
                        candidate.short_group(c)
                        states.append(candidate.handoff(c))
                    c = candidate.submit("cancel", p[13:13+batch], seed=99, cfg=cfg)
                    candidate.short_group(c)
                    candidate.cancel(c)
                    for i in (2,0,1):
                        ref, cpu_rng, device_rng = expected[i]
                        exact(candidate.long_group(states[i]), ref, "graph interleaving")
                        assert torch.equal(states[i].cpu_rng,cpu_rng)
                        assert torch.equal(states[i].device_rng,device_rng)
                    assert not candidate.states
                    out["cells"].append(dict(batch=batch,cfg=cfg,top_k=top_k,
                                             requests=len(states),status="PASS"))
                    dump(args.output,out)
            finally:
                candidate.stack_backend = None
                backend.close()
    out["status"] = "PASS" if out["fused_qk"]["status"] == "PASS" else "PARTIAL"
    dump(args.output,out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ncm-root","checkpoint-dir","tokenizer-dir","data-dir","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    run(parser.parse_args())
