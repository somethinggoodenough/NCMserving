"""S0/S4 paired open-loop replay from scheduled arrival through CPU final IDs."""
import argparse
import hashlib
import json
import math
import platform
import random
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from bisect import bisect_right
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ncm_serving.level_batch import LevelBatchServer
from ncm_serving.stack import StackOptions
from ncm_serving.runtime import SUPPORTED_NCM_SHA, load_wmt14_runtime
from validate_prefix_kv import SEED, load_data, native


def make_trace(count, rate, shape, seed, dataset_size):
    # S0 / open-loop load: no service completion can change these offsets or inputs.
    rng = random.Random(seed)
    rows = []
    offset = 0.
    for i in range(count):
        if i:
            # Alternate slow and fast blocks of equal request counts with the same
            # mean time per request as the regular Poisson trace.
            stretch = (1.75, .25)[(i // 32) % 2] if shape == "burst" else 1.
            offset += rng.expovariate(rate) * stretch
        rows.append([offset, rng.randrange(dataset_size), rng.randrange(2**31)])
    return rows


def percentile(values, q):
    if not values:
        return None
    return sorted(values)[max(0, math.ceil(q * len(values)) - 1)]


def paired_summary(rows, enough_requests):
    # S4 / promotion: compare only paired trace windows; screen-sized runs
    # describe the observed tradeoff without selecting a deployment policy.
    cells = defaultdict(dict)
    for row in rows:
        cells[row["shape"]].setdefault(row["window"], {})[row["policy"]] = row
    summary = {}
    for shape, windows in cells.items():
        pairs = [(p["whole"], p["level"]) for p in windows.values() if len(p) == 2]
        if not pairs:
            continue
        gains = [(l["goodput"] / w["goodput"] - 1) if w["goodput"] else None for w, l in pairs]
        regressions = [l["p95_ms"] / w["p95_ms"] - 1 for w, l in pairs if w["p95_ms"] and l["p95_ms"]]
        clean = all(not (l["errors"] or w["errors"]) for w, l in pairs)
        summary[shape] = dict(windows=len(pairs), correct=clean, paired_goodput_changes=gains,
                              p99_sample_threshold_met=all(l["p99_sample_threshold_met"] and w["p99_sample_threshold_met"]
                                                           for w, l in pairs),
                              median_p95_change=statistics.median(regressions) if regressions else None,
                              stable_goodput_gain=bool(enough_requests and clean and len(pairs) >= 5
                                                       and all(g is not None and g > 0 for g in gains)
                                                       and statistics.median(gains) >= .05))
    return summary


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False), encoding="utf8")
    tmp.replace(path)


def validate_stochastic(server, prefixes, cfg):
    # S4 / reorder and cancellation gate: compare every retained row and its
    # next RNG draw with independent native eager generation on the same GPU.
    rt = server.executor.runtime
    g = rt.cfg.generation
    saved = g.top_k, g.top_p
    original_rng = torch.cuda.get_rng_state().clone()
    expected = {}
    try:
        g.top_k, g.top_p = 5, .8
        server.submit("cancel-before-admission", prefixes[:1], seed=0, cfg=cfg)
        server.cancel("cancel-before-admission")
        if server.requests or server.executor.states:
            raise ValueError("pre-admission cancellation leaked a request")
        for i in (0, 2):
            with torch.random.fork_rng(devices=[server.executor.device]), torch.no_grad():
                torch.cuda.manual_seed(i + 1234)
                codes = rt.net.generate(None, prefixes[i:i+1].cuda(), temperature=float(g.temperature),
                                        top_k=5, top_p=.8, cfg_scale=cfg, cfg_null_eos=rt.eos)
                _, z = server.executor.vq.idx_to_zhats(codes, return_zlevels=True)
                ids = rt.tokenizer.vqvae.decoder(z[-1]).argmax(-1)
                expected[str(i)] = codes.cpu(), ids.cpu(), torch.cuda.get_rng_state()
        server.submit("0", prefixes[:1], seed=1234, cfg=cfg, ready_at=0.)
        rows = {"0": server.requests["0"]}
        server.dispatch()
        for i in (1, 2):
            server.submit(str(i), prefixes[i:i+1], seed=i + 1234, cfg=cfg, ready_at=0.)
        rows["2"] = server.requests["2"]
        server.dispatch()
        server.cancel("1")
        actual = {}
        while server.requests:
            actual.update(server.dispatch())
        for key, (codes, ids, rng) in expected.items():
            if not (torch.equal(actual[key]["codes"].cpu(), codes)
                    and torch.equal(actual[key]["token_ids"].cpu(), ids)
                    and torch.equal(rows[key].device_rng, rng)):
                raise ValueError(f"stochastic regroup or RNG continuation differs from eager for row {key}")
        if not torch.equal(original_rng, torch.cuda.get_rng_state()):
            raise ValueError("online sampling changed external CUDA generator")
    finally:
        g.top_k, g.top_p = saved


def replay(server, trace, prefixes, cfg, slo, oracle, queue_cap):
    # S0/S4 / queue and occupancy: collect CPU dispatch spans independently of
    # asynchronous CUDA execution. All completion times wait for CPU-visible IDs.
    batches = defaultdict(Counter)
    regroup, waits = [], []
    def observe(first, stop, size, pack_ms, wait_ms):
        for level in range(first, stop):
            batches[level][size] += 1
        regroup.append(pack_ms)
        waits.append(wait_ms)
    server.observe = observe
    n = len(trace)
    latency = [None] * n
    queue = []
    completion_times = []
    retained = []
    rejected = 0
    i = 0
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    # S0 / latency clock: QPC on Windows resolves the 2 ms admission budget.
    start = time.perf_counter()
    while i < n or server.requests:
        now = time.perf_counter()
        while i < n and trace[i][0] <= now - start:
            offset, index, seed = trace[i]
            # S0 / backpressure: only queue_cap, when configured, rejects arrivals.
            # S0 / queue accounting: some arrivals occurred during a GPU batch.
            # Completions after that scheduled instant were still in flight then.
            outstanding = i - rejected - bisect_right(completion_times, offset)
            queue.append(outstanding)
            if queue_cap and outstanding >= queue_cap:
                rejected += 1
            else:
                server.submit(str(i), prefixes[index:index+1], seed=seed, cfg=cfg,
                              ready_at=start + offset)
            i += 1
        wake = server.wake_at()
        if wake is not None and wake <= time.perf_counter():
            results = server.dispatch()
            if results:
                keys = [int(k) for k in results]
                ids = torch.cat([v["token_ids"] for v in results.values()]).cpu()
                done = time.perf_counter() - start
                completion_times.extend([done] * len(keys))
                for key in keys:
                    latency[key] = (done - trace[key][0]) * 1000
                # Verify the offloaded codes after the timer. Copy cost before
                # the next dispatch remains included in the wall-clock denominator.
                retained.append((keys, ids, torch.cat([v["codes"] for v in results.values()]).cpu()))
            del results
        else:
            times = [start + trace[i][0]] if i < n else []
            if wake is not None:
                times.append(wake)
            if times:
                time.sleep(max(0., min(times) - time.perf_counter()))
    elapsed = time.perf_counter() - start
    valid = [False] * n
    for keys, ids, codes in retained:
        input_indices = [trace[k][1] for k in keys]
        correct = ((ids == oracle["token_ids"][input_indices]).all(1)
                   & (codes == oracle["codes"][input_indices]).all(1)).tolist()
        for k, ok in zip(keys, correct):
            valid[k] = ok
    times = [v for v in latency if v is not None]
    on_time = sum(ok and t is not None and t <= slo for t, ok in zip(latency, valid))
    if server.requests or server.active or server.executor.states:
        raise RuntimeError("online window leaked an active request")
    quarter = max(1, len(queue) // 4)
    return dict(arrivals=n, completed=len(times), rejected=rejected, errors=len(times)-sum(valid),
                slo_ms=slo, elapsed_s=elapsed, requests_per_s=len(times)/elapsed,
                goodput=on_time/elapsed, timeout_fraction=sum(t > slo for t in times)/n,
                rejection_fraction=rejected/n, latencies_ms=latency,
                p50_ms=percentile(times, .5), p95_ms=percentile(times, .95), p99_ms=percentile(times, .99),
                p99_sample_threshold_met=len(times) >= 10000, level_batch_counts=batches,
                running_and_queued_at_arrival=queue, queue_first_quarter_mean=statistics.mean(queue[:quarter]),
                queue_last_quarter_mean=statistics.mean(queue[-quarter:]),
                cpu_admit_or_regroup_p50_ms=percentile(regroup, .5),
                cpu_admit_or_regroup_p95_ms=percentile(regroup, .95), ready_wait_p95_ms=percentile(waits, .95),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                mismatched_trace_rows=[k for k in range(n) if latency[k] is not None and not valid[k]])


def run(args):
    out = args.output_dir
    rt = load_wmt14_runtime(args.ncm_root, args.checkpoint_dir, args.tokenizer_dir)
    prefixes, _ = load_data(rt, args.data_dir)
    # S0 / portable oracle: fixed WMT14 greedy settings allow one reference
    # per input even when the replay varies per-request seeds and grouping.
    g = rt.cfg.generation
    if float(g.temperature) != 0 and (int(g.top_k), float(g.top_p)) != (1, 0.):
        raise ValueError("online reference requires greedy generation; use the separate stochastic gate")
    if args.historical_dir:
        source = args.historical_dir / f"quality-native-capture-cfg{args.cfg}.json"
        ref = json.loads(source.read_text(encoding="utf8"))
        oracle = {key: torch.tensor(ref[key]) for key in ("codes", "token_ids")}
        oracle_source = {"kind":"historical_native", "file":source.name,
                         "sha256":hashlib.sha256(source.read_bytes()).hexdigest()}
    else:
        parts = {"codes": [], "token_ids": []}
        for begin in range(0, len(prefixes), 4):
            reference = native(rt, prefixes[begin:begin+4], args.cfg)
            for key in parts:
                parts[key].append(reference[key])
        oracle = {key:torch.cat(values) for key, values in parts.items()}
        oracle_source = {"kind":"fresh_native_eager", "batch":4, "seed":SEED}
    stack = StackOptions(graph_shapes=tuple((b, args.cfg) for b in args.graph_batches),
                         fixed_kv=args.fixed_kv, fused_qk=args.fused_qk)
    # S4 / controlled comparison: share one warmed executor and its graph pool,
    # switching policies only between windows when all requests have drained.
    server = LevelBatchServer(rt, max_batch=args.max_batch, max_wait_ms=args.wait_ms,
                              move_prefix_kv=args.move_prefix_kv,
                              stack_options=stack if args.graph_batches or args.fixed_kv or args.fused_qk else None)
    validate_stochastic(server, prefixes, args.cfg)
    # S0 / saturated reference: a continuously backlogged whole-policy worker
    # calibrates the load axis; the subsequent replay shows where queues actually grow.
    for policy in ("level", "whole"):
        server.policy = policy
        warm_trace = [[0., i % len(prefixes), i + args.seed] for i in range(2 * args.max_batch)]
        warm = replay(server, warm_trace, prefixes, args.cfg, args.slo_ms, oracle, 0)
        if warm["errors"]:
            raise ValueError(f"{policy} warmup differs from native eager")
    calibration = replay(server, [[0., i % len(prefixes), i] for i in range(args.calibration_batches * args.max_batch)],
                         prefixes, args.cfg, args.slo_ms, oracle, 0)
    write_json(out / "calibration.json", calibration)
    if calibration["errors"]:
        raise ValueError("whole-policy calibration differs from eager")
    capacity = args.capacity or calibration["requests_per_s"]
    files = [*sorted((ROOT / "src/ncm_serving").glob("*.py")), Path(__file__),
             ROOT / "scripts/validate_prefix_kv.py"]
    manifest = dict(torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
                    driver=subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                                   text=True).splitlines()[0],
                    python=platform.python_version(), clock=vars(time.get_clock_info("perf_counter")),
                    upstream=SUPPORTED_NCM_SHA, fp32=True, tf32=False,
                    model=server.executor.model_id,
                    sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                    reference_source=oracle_source, sampling=dict(temperature=float(g.temperature),
                        top_k=int(g.top_k), top_p=float(g.top_p), cfg=args.cfg),
                    input_sha256=hashlib.sha256(prefixes.numpy().tobytes()).hexdigest(),
                    reference_sha256={k: hashlib.sha256(v.numpy().tobytes()).hexdigest() for k, v in oracle.items()},
                    args={k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
                    calibrated_capacity=capacity, stochastic_codes_ids_and_rng="pass", windows=[])
    write_json(out / "manifest.json", manifest)
    for index, label in enumerate(args.loads):
        burst = label == "burst"
        fraction = 1. if burst else float(label)
        for window in range(args.windows):
            tag = f"{label}-{window}"
            trace = make_trace(args.requests, capacity*fraction, "burst" if burst else "uniform",
                               args.seed + window, len(prefixes))
            write_json(out / f"trace-{tag}.json", trace)
            for policy in (("whole", "level") if (index+window)%2 == 0 else ("level", "whole")):
                server.policy = policy
                report = replay(server, trace, prefixes, args.cfg, args.slo_ms, oracle, args.queue_cap)
                write_json(out / f"{policy}-{tag}.json", report)
                keys = ("goodput", "p95_ms", "p99_ms", "p99_sample_threshold_met", "errors", "timeout_fraction", "rejection_fraction",
                        "peak_allocated_bytes", "queue_first_quarter_mean", "queue_last_quarter_mean")
                row = {k:report[k] for k in keys}
                row.update(policy=policy, shape=label, window=window, offered_rate=capacity*fraction)
                manifest["windows"].append(row)
                write_json(out / "manifest.json", manifest)
                print(row, flush=True)
    # S4 / quality gate: preserve every paired measurement if a shape has
    # occasional numerical mismatches. Its incorrect rows earn zero goodput.
    write_json(out / "paired-summary.json", paired_summary(manifest["windows"], args.requests >= 10000))
    if any(row["errors"] for row in manifest["windows"]):
        raise ValueError("online outputs differ from eager; raw windows list the affected trace rows")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ncm-root", "checkpoint-dir", "tokenizer-dir", "data-dir", "output-dir"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--historical-dir", type=Path, help="use saved native outputs; default runs fresh eager batches")
    p.add_argument("--cfg", type=int, choices=[0,1], default=0)
    p.add_argument("--requests", type=int, default=10000)
    p.add_argument("--calibration-batches", type=int, default=16)
    p.add_argument("--capacity", type=float)
    p.add_argument("--windows", type=int, default=5)
    p.add_argument("--max-batch", type=int, default=8)
    p.add_argument("--wait-ms", type=float, default=2.)
    p.add_argument("--queue-cap", type=int, default=0, help="0 uses an unbounded CPU admission queue")
    p.add_argument("--move-prefix-kv", action="store_true", help="use S3 same-device ownership transfer")
    p.add_argument("--graph-batches", type=int, nargs="+", default=[], help="capture these S1 batch shapes")
    p.add_argument("--fixed-kv", action="store_true", help="enable S2 fixed KV buffers")
    p.add_argument("--fused-qk", action="store_true", help="enable S2 fused RMSNorm/RoPE")
    p.add_argument("--slo-ms", type=float, default=500.)
    p.add_argument("--loads", nargs="+", default=[".25",".5",".75","1","1.25","burst"])
    p.add_argument("--seed", type=int, default=20261023)
    args = p.parse_args()
    if (min(args.requests, args.calibration_batches, args.windows, args.max_batch) < 1 or args.queue_cap < 0
            or args.slo_ms <= 0 or (args.capacity is not None and args.capacity <= 0)
            or any(x != "burst" and not 0 < float(x) < math.inf for x in args.loads)):
        p.error("counts, rates and SLO must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    try:
        run(args)
    except Exception as exc:
        write_json(args.output_dir / "failure.json", {"error": f"{type(exc).__name__}: {exc}"})
        raise


if __name__ == "__main__":
    main()
