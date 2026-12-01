"""S0 / offline baseline and S3 / same-device cache handoff comparison."""
import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from ncm_serving.runtime import load_wmt14_runtime
from ncm_serving.service import NCMServingSystem
from validate_prefix_kv import SEED, load_data
from prefix_kv import quantile


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def generate(server, prefix, cfg):
    out = server.generate_prefixes(prefix, seed=SEED, cfg=cfg, request_id="bench")
    ids = out["token_ids"].cpu()
    server.scheduler.requests.pop("bench")
    return ids, out["codes"]


def profile(server, prefix, cfg):
    # S0 / phase attribution: CUDA events and CPU call times in a separate pass.
    events = []
    ex = server.executor
    def instrument(obj, method, label):
        original = getattr(obj, method)
        def measured(*args, **kwargs):
            phase = label(args) if callable(label) else label
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            start = time.perf_counter()
            result = original(*args, **kwargs)
            end = time.perf_counter()
            b.record()
            events.append((phase, start, end, a, b))
            return result
        return patch.object(obj, method, measured)
    cache = {}
    original = ex.handoff
    def measured_handoff(old):
        # S3 / memory: measure the peak inside handoff against allocation at entry.
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        buffers = old.prefix_kv or ()
        new = original(old)
        cache.update(bytes=sum(t.nbytes for pair in buffers for t in pair),
                     same_storage=all(a.data_ptr() == b.data_ptr() for x, y in
                         zip(buffers, new.prefix_kv or ()) for a, b in zip(x, y)),
                     peak_extra_bytes=torch.cuda.max_memory_allocated() - before)
        return new
    with ExitStack() as stack:
        stack.enter_context(patch.object(ex, "handoff", measured_handoff))
        stack.enter_context(instrument(ex, "handoff", "handoff"))
        stack.enter_context(instrument(ex, "submit", "submit"))
        stack.enter_context(instrument(ex, "_step", lambda args: f"level-{args[0].next_level}"))
        stack.enter_context(instrument(ex.vq, "idx_to_zhats", "reconstruct"))
        stack.enter_context(instrument(server.runtime.tokenizer.vqvae.decoder, "forward", "decoder"))
        out = generate(server, prefix, cfg)
        torch.cuda.synchronize()
    return out, dict(cache=cache, phases=[dict(phase=p, cpu_ms=(e-s)*1000,
                     cuda_span_ms=a.elapsed_time(b)) for p,s,e,a,b in events])


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ncm-root", "checkpoint-dir", "tokenizer-dir", "data-dir", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--windows", type=int, default=5)
    args = parser.parse_args()
    if args.samples <= 0 or args.samples % 8 or args.windows <= 0:
        parser.error("samples must be a positive multiple of eight and windows positive")
    if args.output.exists():
        raise FileExistsError(args.output)
    rt = load_wmt14_runtime(args.ncm_root, args.checkpoint_dir, args.tokenizer_dir)
    prefixes, _ = load_data(rt, args.data_dir)
    if args.samples > len(prefixes):
        parser.error("sample count exceeds dataset")
    paths = {name: NCMServingSystem(rt, prefix_cache=name != "eager",
             move_prefix_kv=name == "move", record_trace=False) for name in ("eager","copy","move")}
    files = [*sorted((ROOT/"src/ncm_serving").glob("*.py")), Path(__file__),
             ROOT/"benchmarks/prefix_kv.py", ROOT/"scripts/validate_prefix_kv.py",
             *args.checkpoint_dir.glob("*.pt"), *args.data_dir.glob("*.pickle"),
             *[p for p in args.tokenizer_dir.iterdir() if p.is_file()]]
    result = dict(stage="S0/S3", samples_per_window=args.samples, windows=args.windows,
                  status="running", gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  driver=subprocess.check_output(["nvidia-smi","--query-gpu=driver_version",
                          "--format=csv,noheader"],text=True).strip(), os=platform.platform(),
                  ncm_commit=subprocess.check_output(["git","-c","safe.directory="+rt.root.as_posix(),
                          "-C",str(rt.root),"rev-parse","HEAD"],text=True).strip(),
                  seed=SEED, generation=str(rt.cfg.generation), tf32=False, precision="FP32",
                  source_and_inputs={str(f):digest(f) for f in files}, cells=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        temp = args.output.with_suffix(".tmp")
        temp.write_text(json.dumps(result, indent=2),encoding="utf-8")
        temp.replace(args.output)
    save()
    for batch in (1,4,8):
        for cfg in (0,1):
            cell = dict(batch=batch, cfg=cfg, profile={}, raw=[])
            result["cells"].append(cell)
            reference = None
            for name, server in paths.items():
                for _ in range(5):
                    generate(server,prefixes[:batch],cfg)
                out, cell["profile"][name] = profile(server, prefixes[:batch], cfg)
                if reference is None:
                    reference = out
                elif not all(torch.equal(a,b) for a,b in zip(reference,out)):
                    raise RuntimeError(f"profile output mismatch: {name} B{batch} CFG{cfg}")
            for w in range(args.windows):
                names = list(paths)
                signatures = set()
                for name in names[w%3:]+names[:w%3]:
                    # S0 / E2E: CPU prefixes through CPU final IDs, including cleanup.
                    # Compare all codes and IDs outside each batch's timed boundary.
                    torch.cuda.reset_peak_memory_stats()
                    elapsed = []
                    checksum = hashlib.sha256()
                    for start in range(0,args.samples,batch):
                        prefix = prefixes[start:start+batch]
                        before = time.perf_counter()
                        ids,codes = generate(paths[name],prefix,cfg)
                        elapsed.append(time.perf_counter()-before)
                        checksum.update(codes.cpu().contiguous().numpy().tobytes())
                        checksum.update(ids.contiguous().numpy().tobytes())
                        del ids,codes
                    signatures.add(checksum.hexdigest())
                    cell["raw"].append(dict(window=w,path=name, seconds=sum(elapsed),
                        req_s=args.samples/sum(elapsed), batch_p50_ms=quantile(elapsed,.5)*1000,
                        batch_p95_ms=quantile(elapsed,.95)*1000, peak_bytes=torch.cuda.max_memory_allocated(),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                        codes_ids_sha256=checksum.hexdigest()))
                if len(signatures) != 1:
                    raise RuntimeError(f"measured output mismatch B{batch} CFG{cfg} window {w}")
                save()
                print(f"B{batch} CFG{cfg} window {w+1}/{args.windows} exact", flush=True)
            # S3 / paired decision: a memory win is useful even if timing is flat.
            seconds = {path: [r["seconds"] for r in cell["raw"] if r["path"] == path]
                       for path in paths}
            gains = [1 - m/c for m,c in zip(seconds["move"], seconds["copy"])]
            cell["handoff_peak_bytes_saved"] = (cell["profile"]["copy"]["cache"]["peak_extra_bytes"]
                                                - cell["profile"]["move"]["cache"]["peak_extra_bytes"])
            cell["paired_latency_improvement"] = gains
            cell["stable_latency_gain"] = (args.windows >= 5 and args.samples >= 1024
                                           and min(gains) > 0 and statistics.median(gains) >= .05)
    result["status"]="complete"
    save()


if __name__ == "__main__":
    main()
