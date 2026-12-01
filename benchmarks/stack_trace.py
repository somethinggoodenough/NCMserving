"""Stage S1/S2 / B1 launch and GPU gap diagnosis; raw Kineto traces are separate."""
import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from validate_prefix_kv import dump, load_data
from ncm_serving.runtime import load_wmt14_runtime
from ncm_serving.service import NCMServingSystem
from ncm_serving.stack import StackBackend
from stack_matrix import generate, options


@torch.no_grad()
def nvtx_ranges(rt, server, p, cfg):
    # Stage S1/S2 / Nsight Systems fallback for PyTorch builds without CUPTI.
    # Warm all shapes outside capture. Synchronization confines every sampled
    # CUDA operation to its host NVTX interval, including graph nodes.
    variants = {"single":None}
    try:
        for name in ("graph_single","graph_fused_qk"):
            variants[name] = StackBackend(rt.net,options(name,1,cfg))
        for backend in variants.values():
            server.executor.stack_backend = backend
            for _ in range(3):
                generate(server,p[:1],cfg)
        torch.cuda.synchronize()
        with torch.cuda.profiler.profile():
            for name, backend in variants.items():
                server.executor.stack_backend = backend
                with torch.cuda.nvtx.range("S1-S2/"+name):
                    generate(server,p[:1],cfg)
                    torch.cuda.synchronize()
    finally:
        server.executor.stack_backend = None
        for backend in variants.values():
            if backend:
                backend.close()


def summarize(events):
    # Stage S1 / timeline: gaps measure time between the union of visible
    # kernel intervals, so kernels overlapping on different streams count once.
    kernels = sorted((e["ts"],e["ts"]+e["dur"]) for e in events if e.get("cat") == "kernel")
    launches = [e for e in events if e.get("cat") in {"cuda_runtime","cuda_driver"}
                and "Launch" in e.get("name","")]
    result = dict(cuda_launch_calls=len(launches), launch_cpu_us=sum(e["dur"] for e in launches))
    if not kernels:
        return dict(result, status="NO_KERNEL_EVENTS")
    end = kernels[0][1]
    gap_us = 0
    for a, b in kernels[1:]:
        gap_us += max(a-end,0)
        end = max(b,end)
    return dict(result, status="OBSERVED", kernel_events=len(kernels),
                between_kernel_us=gap_us, first_to_last_kernel_us=end-kernels[0][0])


@torch.no_grad()
def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    args.trace_dir.mkdir(parents=True,exist_ok=True)
    rt = load_wmt14_runtime(args.ncm_root,args.checkpoint_dir,args.tokenizer_dir)
    p, _ = load_data(rt,args.data_dir)
    server = NCMServingSystem(rt,prefix_cache=True,record_trace=False)
    if args.nvtx_only:
        nvtx_ranges(rt,server,p,args.cfg)
        return
    activities = torch.profiler.supported_activities()
    result = {"activities":sorted(a.name for a in activities),"rows":[]}
    for name in ("single","graph_single","graph_fused_qk"):
        backend = None if name == "single" else StackBackend(rt.net,options(name,1,args.cfg))
        server.executor.stack_backend = backend
        try:
            for _ in range(2):
                generate(server,p[:1],args.cfg)
            with torch.profiler.profile(activities=list(activities)) as prof:
                generate(server,p[:1],args.cfg)
            path = args.trace_dir / f"{name}.json"
            prof.export_chrome_trace(str(path))
            events = json.loads(path.read_bytes().decode("utf8", errors="replace"))["traceEvents"]
            row = summarize(events)
            row.update(variant=name,batch=1,cfg=args.cfg,requests=1)
            result["rows"].append(row)
            dump(args.output,result)
        finally:
            server.executor.stack_backend = None
            if backend:
                backend.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ncm-root","checkpoint-dir","tokenizer-dir","data-dir","trace-dir","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--cfg",type=int,choices=(0,1),default=0)
    parser.add_argument("--nvtx-only",action="store_true")
    main(parser.parse_args())
