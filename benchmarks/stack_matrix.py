"""WMT14 S1 prefill × replay factorial and independent S2 stack ablations."""
import argparse
import gc
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from validate_prefix_kv import SEED, load_data
from ncm_serving.runtime import load_wmt14_runtime
from ncm_serving.fused_qk import FusedQKUnavailable
from ncm_serving.service import NCMServingSystem
from ncm_serving.stack import StackBackend, StackOptions


VARIANTS = ("single", "double", "graph_single", "graph_double", "fixed_kv", "fused_qk",
            "graph_fixed_kv", "graph_fused_qk")


def options(name, batch, cfg):
    return StackOptions(double_prefill=name in ("double", "graph_double"),
                        graph_shapes=((batch, cfg),) if name.startswith("graph") else (),
                        fixed_kv=name.endswith("fixed_kv"), fused_qk=name.endswith("fused_qk"))


def generate(server, prefix, cfg):
    # Stage S1/S2 / E2E boundary agrees with F01: CPU prefix to CPU final IDs,
    # including scheduler cleanup. Output checking follows the timer.
    start = time.perf_counter()
    out = server.generate_prefixes(prefix, seed=SEED, cfg=cfg, request_id="batch")
    ids = out["token_ids"].cpu()
    server.scheduler.requests.pop("batch")
    elapsed = time.perf_counter() - start
    return (out["codes"].cpu(), ids), elapsed


def profile_levels(server, p, cfg):
    # Stage S1/S2 / separate profile: these synchronized event spans include
    # host launch gaps; do not add them to steady-state wall measurements.
    ex = server.executor
    original = ex._step
    events = []

    def measured(state, group):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        now = time.perf_counter()
        original(state, group)
        cpu_ms = (time.perf_counter() - now) * 1000
        end.record()
        events.append((start, end, cpu_ms))

    ex._step = measured
    try:
        generate(server, p, cfg)
    finally:
        del ex._step
    return [{"level": i, "cuda_ms": a.elapsed_time(b), "cpu_ms": cpu}
            for i, (a, b, cpu) in enumerate(events)]


def exact(output, expected):
    return all(torch.equal(a, b) for a, b in zip(output, expected))


def measured_window(server, batches, expected, cfg, variant, warmups):
    ex = server.executor
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline_res = torch.cuda.memory_reserved()
    start = time.perf_counter()
    backend = None
    try:
        if variant != "single":
            backend = StackBackend(ex.net, options(variant, len(batches[0]), cfg))
        ex.stack_backend = backend
        torch.cuda.synchronize()
        setup_s = time.perf_counter() - start
        setup_bytes = torch.cuda.memory_reserved() - baseline_res
        for _ in range(warmups):
            out, _ = generate(server, batches[0], cfg)
            if not exact(out, expected[0]):
                return {"status": "OUTPUT_MISMATCH", "at_batch": 0}
        torch.cuda.reset_peak_memory_stats()
        elapsed = []
        for i, (p, ref) in enumerate(zip(batches, expected)):
            out, seconds = generate(server, p, cfg)
            if not exact(out, ref):
                return {"status": "OUTPUT_MISMATCH", "at_batch": i}
            elapsed.append(seconds)
        row = dict(status="PASS", setup_seconds=setup_s, setup_reserved_bytes=setup_bytes,
                   peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved(), batch_seconds=elapsed,
                   req_per_s=sum(map(len, batches))/sum(elapsed), seconds=sum(elapsed))
        row["profile"] = profile_levels(server, batches[0], cfg)
        return row
    finally:
        ex.stack_backend = None
        if backend:
            backend.close()


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
        return h.hexdigest()


def output_digest(batches):
    # Stage S1/S2 / record reference codes and IDs after validation, outside
    # all windows. A PASS compares the complete tensors to this reference.
    checksums = [hashlib.sha256(), hashlib.sha256()]
    for result in batches:
        for tensor, digest in zip(result, checksums):
            digest.update(tensor.contiguous().numpy().tobytes())
    return dict(zip(("codes","token_ids"),(d.hexdigest() for d in checksums)))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ncm-root", "checkpoint-dir", "tokenizer-dir", "data-dir", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 4, 8])
    parser.add_argument("--cfg", nargs="+", type=int, choices=(0, 1), default=[0, 1])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--windows", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=10)
    args = parser.parse_args()
    if min(args.batches + [args.samples, args.windows, args.warmups]) < 1:
        parser.error("counts must be positive")
    if args.output.exists():
        parser.error("choose a fresh output path")
    rt = load_wmt14_runtime(args.ncm_root, args.checkpoint_dir, args.tokenizer_dir)
    prefixes, _ = load_data(rt, args.data_dir)
    if args.samples > len(prefixes) or max(args.batches) > args.samples:
        parser.error("provide at least one full batch within the WMT14 sample count")
    reference = NCMServingSystem(rt, record_trace=False)
    server = NCMServingSystem(rt, prefix_cache=True, record_trace=False)
    files = [*sorted((ROOT / "src/ncm_serving").glob("*.py")), Path(__file__),
             args.data_dir / "sources.pickle", args.checkpoint_dir / "generator.pt",
             args.checkpoint_dir / "tokenizer.pt"]
    manifest = dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                    driver=subprocess.check_output(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"], text=True).strip(),
                    python=platform.python_version(), model_id=server.executor.model_id,
                    upstream=subprocess.check_output(["git","-c",f"safe.directory={rt.root.as_posix()}","-C",str(rt.root),"rev-parse","HEAD"],text=True).strip(),
                    sha256={f.name:digest(f) for f in files},
                    samples=args.samples, windows=args.windows, warmups=args.warmups,
                    tf32=False, precision="fp32", seed=SEED, cfg=args.cfg, batches=args.batches,
                    variants=args.variants, status="running", references=[], rows=[], summary=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        pending = args.output.with_suffix(".partial")
        pending.write_text(json.dumps(manifest, indent=2), encoding="utf8")
        pending.replace(args.output)

    for b in args.batches:
        for cfg in args.cfg:
            # Stage S1 / extra shapes 2 and 3 can be requested for parity. A
            # partial final batch also exercises the uncaptured eager fallback.
            batches = prefixes[:args.samples].split(b)
            expected = [generate(reference, p, cfg)[0] for p in batches]
            manifest["references"].append(dict(batch=b,cfg=cfg,sha256=output_digest(expected)))
            for window in range(args.windows):
                rotate = window % len(args.variants)
                for name in args.variants[rotate:] + args.variants[:rotate]:
                    if any(r["variant"] == name and r["batch"] == b and r["cfg"] == cfg
                           and r["status"] != "PASS" for r in manifest["rows"]):
                        continue
                    try:
                        row = measured_window(server, batches, expected, cfg, name, args.warmups)
                    except torch.cuda.OutOfMemoryError as exc:
                        row = {"status":"OOM", "error":str(exc)}
                    except FusedQKUnavailable as exc:
                        row = {"status":"UNSUPPORTED", "error":str(exc)}
                    row.update(variant=name, batch=b, cfg=cfg, window=window)
                    manifest["rows"].append(row)
                    save()
                    print(b, cfg, window, name, row["status"], flush=True)
            cell = [r for r in manifest["rows"] if r["batch"] == b and r["cfg"] == cfg]
            base = {r["window"]:r["seconds"] for r in cell if r["variant"]=="single" and r["status"]=="PASS"}
            for name in args.variants:
                rows = [r for r in cell if r["variant"] == name and r["status"]=="PASS"]
                paired = [1-r["seconds"]/base[r["window"]] for r in rows if r["window"] in base]
                if rows:
                    graph_base = {r["window"]:r["seconds"] for r in cell
                                  if r["variant"]=="graph_single" and r["status"]=="PASS"}
                    manifest["summary"].append(dict(batch=b,cfg=cfg,variant=name,
                        median_req_s=statistics.median(r["req_per_s"] for r in rows),
                        paired_latency_improvement=paired,
                        paired_vs_single_graph=[1-r["seconds"]/graph_base[r["window"]]
                                                for r in rows if r["window"] in graph_base],
                        stable_gain=(len(paired)==args.windows and len(paired)>=5
                                     and args.samples>=1024 and min(paired)>0
                                     and statistics.median(paired)>=.05)))
            save()
    statuses = {r["status"] for r in manifest["rows"]}
    if "OUTPUT_MISMATCH" in statuses:
        manifest["status"] = "parity_failed"
    elif statuses != {"PASS"}:
        manifest["status"] = "finished_with_unavailable_cells"
    else:
        manifest["status"] = "complete"
    save()
    if manifest["status"] == "parity_failed":
        raise SystemExit("one or more variants failed exact output validation; see raw rows")


if __name__ == "__main__":
    main()
