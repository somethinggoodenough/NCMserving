"""M0/M1 two-card comparison. All timestamps use the same monotonic host clock."""

import argparse
import bisect
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from ncm_serving.engine import NCMLevelExecutor
from ncm_serving.multi_gpu import resolve_route, restore, short_stage
from ncm_serving.runtime import SUPPORTED_NCM_SHA, load_wmt14_runtime
from ncm_serving.stack import StackOptions
from validate_prefix_kv import SEED, load_data


def check_devices(indices):
    if len(indices) != 2 or len(set(indices)) != 2 or any(
            i < 0 or i >= torch.cuda.device_count() for i in indices):
        raise ValueError("M0/M1 require two distinct visible CUDA devices")
    props = [torch.cuda.get_device_properties(i) for i in indices]
    if (props[0].name, props[0].total_memory) != (props[1].name, props[1].total_memory):
        raise ValueError("M0/M1 require matching GPU models and memory capacities")
    return [torch.device("cuda", i) for i in indices]


def execute(ex, request_id, prefix, seed, cfg):
    state = ex.submit(request_id, prefix, seed=seed, cfg=cfg)
    ex.short_group(state)
    state = ex.handoff(state)
    return state, ex.long_group(state)


def preflight(executors, reference, prefixes, cfg, route):
    # M1 / replay safety: exercise interleaved handoffs, including stochastic
    # continuation on the destination GPU. Baseline runs the full eager request.
    src, dst = executors
    generations = [ex.runtime.cfg.generation for ex in (src, dst, reference)]
    initial = [(g.top_k, g.top_p) for g in generations]
    try:
        for stochastic in (False, True):
            if stochastic:
                for g in generations:
                    g.top_k, g.top_p = 5, .8
            packets = []
            for index, mode in enumerate(("transfer", "rebuild")):
                rid, seed = f"check{index}", SEED + index
                inputs = prefixes.roll(index, dims=0)
                with torch.cuda.device(src.device):
                    expected_state, expected = execute(reference, rid, inputs, seed, cfg)
                    packet, _ = short_stage(src, rid, inputs, seed, cfg, mode)
                packets.append((packet, rid, expected_state, expected))
            for packet, rid, expected_state, expected in reversed(packets):
                with torch.cuda.device(dst.device):
                    state, _ = restore(dst, packet, rid, route)
                    actual = dst.long_group(state)
                for key in ("codes", "token_ids"):
                    if not torch.equal(actual[key].cpu(), expected[key].cpu()):
                        raise AssertionError(f"{rid}: {key} mismatch, stochastic={stochastic}")
                if not all(torch.equal(a, b) for a, b in (
                        (expected_state.device_rng, state.device_rng), (expected_state.cpu_rng, state.cpu_rng))):
                    raise AssertionError("RNG continuation differs")
    finally:
        for g, (k, p) in zip(generations, initial):
            g.top_k, g.top_p = k, p


def percentile(values, q):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered)*q) - 1)] if ordered else None


def transfer_overlap(rows):
    # M0 / visible transfer: intersect each receiver copy span with source
    # stage computation on other jobs. These are host wall spans, not a claim
    # that a DMA engine and GPU kernels were busy for the entire intersection.
    starts = [r["a_start"] for r in rows]
    stops = [r["a_end"]-r["pack_ms"]/1000 for r in rows]
    for row in rows:
        begin = row["copy_start"]
        duration = (row["copy_submit_ms"]+row["copy_wait_ms"])/1000
        end = begin+duration
        i = bisect.bisect_right(stops, begin)
        overlap = 0.
        while i < len(starts) and starts[i] < end:
            overlap += max(0., min(stops[i], end)-max(starts[i], begin))
            i += 1
        row["copy_overlaps_source_compute_wall_ms"] = 1000*overlap
        row["copy_exposed_wall_ms"] = 1000*max(0., duration-overlap)


@contextmanager
def gpu_activity(path):
    # M0/M1 / observed device utilization: one nvidia-smi process samples both
    # GPUs at 500ms throughout all windows. NVML indices can differ from CUDA
    # logical indices, so collect every GPU and retain UUIDs in the CSV.
    with path.open("x", encoding="utf8") as log:
        process = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,index,uuid,utilization.gpu,memory.used",
             "--format=csv", "--loop-ms=500"], stdout=log, stderr=subprocess.STDOUT)
        try:
            yield
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()


def window(executors, mode, route, batches, gold, cfg, batch_size, count, rate, slo, burst):
    # M0 / open-loop trace: every row has a fixed arrival regardless of past
    # completions. B rows arrive together; count and rate count individual rows.
    # M1 / backpressure: at most two live boundary packets await stage B.
    slots = threading.BoundedSemaphore(2)
    pending = [0, 0]
    pending_lock = threading.Lock()
    rows = []
    wall_start = time.time()
    start = time.perf_counter()

    def verify(row, result):
        # M0/M1 / SLO boundary: CPU IDs mark completion. Every row must also
        # match every eager concept code. The oracle comparison follows timing.
        ids = result["token_ids"].cpu()
        row["done"] = time.perf_counter() - start
        expected_codes, expected_ids = gold[row["input"]]
        correct = (ids == expected_ids).all(dim=1) & (result["codes"].cpu() == expected_codes).all(dim=1)
        row["correct"] = correct.tolist()

    def arrival(index):
        return 0. if math.isinf(rate) else (index // burst) * burst * batch_size / rate

    def replica(ex, job, row):
        with torch.cuda.device(ex.device):
            row["a_start"] = time.perf_counter() - start
            _, result = execute(ex, str(job), batches[row["input"]], SEED, cfg)
            verify(row, result)

    def first(job, row):
        ex = executors[0]
        slots.acquire()
        try:
            with torch.cuda.device(ex.device):
                row["a_start"] = time.perf_counter() - start
                packet, row["pack_ms"] = short_stage(
                    ex, str(job), batches[row["input"]], SEED, cfg, mode)
                row["bytes"] = packet.byte_counts
                row["a_end"] = time.perf_counter() - start
                return packet
        except BaseException:
            slots.release()
            raise

    def second(future, job, row):
        packet = future.result()
        ex = executors[1]
        with torch.cuda.device(ex.device):
            try:
                row["b_start"] = time.perf_counter() - start
                state, stats = restore(ex, packet, str(job), route)
                row["copy_start"] = stats.pop("copy_start_monotonic") - start
                row.update(stats)
            finally:
                slots.release()
            verify(row, ex.long_group(state))

    def retire(index):
        with pending_lock:
            pending[index] -= 1

    with ExitStack() as stack:
        workers = [stack.enter_context(ThreadPoolExecutor(max_workers=1)) for _ in executors]
        futures = []
        for job in range(count // batch_size):
            target = arrival(job)
            wait = start + target - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            row = dict(job=job, arrival=target, dispatched=time.perf_counter()-start,
                       input=job % len(batches))
            rows.append(row)
            if mode == "replicas":
                # M0 / dispatch: count queued and running work. Rotate ties for
                # independent replicas, instead of always sending light load to 0.
                with pending_lock:
                    ix = min((job % 2, (job + 1) % 2), key=pending.__getitem__)
                    pending[ix] += 1
                row["worker"] = ix
                future = workers[ix].submit(replica, executors[ix], job, row)
                future.add_done_callback(lambda _, index=ix: retire(index))
            else:
                stage_a = workers[0].submit(first, job, row)
                future = workers[1].submit(second, stage_a, job, row)
            futures.append(future)
        for future in futures:
            future.result()

    duration = max(row["done"] for row in rows)
    lat = [1000*(r["done"]-r["arrival"]) for r in rows]
    correct = sum(sum(r["correct"]) for r in rows)
    timely = sum(sum(r["correct"]) for r, ms in zip(rows, lat) if ms <= slo)
    busy = [0., 0.]
    for row in rows:
        if mode == "replicas":
            busy[row["worker"]] += row["done"] - row["a_start"]
        else:
            busy[0] += row["a_end"] - row["a_start"]
            busy[1] += row["done"] - row["b_start"]
    # M1 / exposed handoff: separate receiver wait from packing and compute.
    # Worker busy time is wall occupancy, not SM utilization.
    handoff = [sum(r[k] for k in ("pack_ms", "copy_submit_ms", "copy_wait_ms", "restore_ms"))
               for r in rows if "pack_ms" in r]
    if handoff:
        transfer_overlap(rows)
    # M0/M1 / backlog: outstanding requests seen at each scheduled arrival
    # include running work. Compare early vs late quarters to expose buildup.
    completions = sorted(r["done"] for r in rows)
    backlog = [max(0,i-bisect.bisect_right(completions,r["arrival"])) * batch_size
               for i,r in enumerate(rows)]
    quarter = max(1,len(backlog)//4)
    return dict(wall_start_unix=wall_start, seconds=duration, requests=count, correct=correct, timely=timely,
                wrong=count-correct, rejected=0, timeout_fraction=sum(x>slo for x in lat)/len(lat),
                goodput_per_gpu=timely/duration/2, req_per_second=count/duration,
                p50_ms=statistics.median(lat), p95_ms=percentile(lat,.95), p99_ms=percentile(lat,.99),
                p99_acceptance_sample_size=count >= 10000,
                handoff_p50_ms=percentile(handoff,.5), handoff_p95_ms=percentile(handoff,.95),
                outstanding_p50_first_quarter=statistics.median(backlog[:quarter]),
                outstanding_p50_last_quarter=statistics.median(backlog[-quarter:]),
                worker_busy_fraction=[v/duration for v in busy],
                rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ncm-root", "checkpoint-dir", "tokenizer-dir", "data-dir", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--devices", type=int, nargs=2, default=[0, 1])
    parser.add_argument("--splits", type=int, nargs="+", default=[1, 5])
    parser.add_argument("--replica-split", type=int, default=5, help="same-device baseline A/B split")
    parser.add_argument("--batch", type=int, choices=(1, 2, 3, 4, 8), default=1)
    parser.add_argument("--cfg", type=int, choices=(0, 1), default=0)
    parser.add_argument("--requests", type=int, default=10000)
    parser.add_argument("--windows", type=int, default=5)
    parser.add_argument("--rates", type=float, nargs="+", help="input rows/s; default is calibrated on M0")
    parser.add_argument("--slo-ms", type=float, default=500)
    parser.add_argument("--route", choices=("host", "auto", "peer"), default="auto")
    parser.add_argument("--stack", choices=("eager","cache","graph"), default="cache")
    parser.add_argument("--move-prefix-kv", action="store_true", help="S3 same-card KV ownership transfer for M0")
    args = parser.parse_args()
    devices = check_devices(args.devices)
    if (args.requests < args.batch or args.requests % args.batch or args.windows < 1
            or not math.isfinite(args.slo_ms) or args.slo_ms <= 0
            or any(not math.isfinite(r) or r <= 0 for r in (args.rates or []))):
        raise ValueError("invalid workload size, rate or SLO")
    if args.output.exists():
        raise FileExistsError(args.output)
    route = resolve_route(*devices, args.route)
    rts = []
    for device in devices:
        with torch.cuda.device(device):
            rts.append(load_wmt14_runtime(args.ncm_root, args.checkpoint_dir, args.tokenizer_dir, device=str(device)))
    reference = NCMLevelExecutor(rts[0], 1, record_trace=False)
    prefixes, _ = load_data(rts[0], args.data_dir)
    n_batches = min(len(prefixes)//args.batch, args.requests//args.batch)
    if not n_batches:
        raise ValueError("input dataset smaller than batch")
    batches = prefixes[:n_batches*args.batch].split(args.batch)
    gold = []
    with torch.cuda.device(devices[0]):
        for x in batches:
            _, out = execute(reference, "eager", x, SEED, args.cfg)
            gold.append((out["codes"].cpu(),out["token_ids"].cpu()))
            del _, out
    first_cut = args.splits[0]
    # M0/M1 / equal resources: share the same two loaded stacks and graph pools
    # across variants. Only switch cut when the previous window has drained.
    options = StackOptions(graph_shapes=((args.batch, args.cfg),)) if args.stack=="graph" else None
    pair = []
    for rt, device in zip(rts, devices):
        with torch.cuda.device(device):
            pair.append(NCMLevelExecutor(rt, first_cut, prefix_cache=args.stack!="eager", record_trace=False,
                                         move_prefix_kv=args.move_prefix_kv, stack_options=options))
    def select_split(cut):
        for ex in pair:
            if ex.states or not 1 <= cut < len(ex.levels):
                raise ValueError("invalid split or unfinished request")
            ex.split = cut
        return pair
    for cut in args.splits:
        preflight(select_split(cut), reference, batches[0], args.cfg, route)
    paths = [(args.replica_split,"replicas")] + [(cut, m) for cut in args.splits for m in ("transfer","rebuild")]
    # M0 / warmup and calibration precede the timed open-loop comparison.
    warm_count = 16 * args.batch
    for cut, mode in paths:
        warm = window(select_split(cut), mode, route, batches, gold, args.cfg, args.batch,
                      warm_count, math.inf, args.slo_ms, 1)
        if warm["wrong"]:
            raise AssertionError("warmup output mismatch")
    calibration = window(select_split(args.replica_split), "replicas", route, batches, gold, args.cfg,
                         args.batch, 64*args.batch, math.inf, args.slo_ms, 1)
    if calibration["wrong"]:
        raise AssertionError("calibration output mismatch")
    rates = args.rates or [calibration["req_per_second"]*p for p in (.25,.5,.75,1,1.25)]
    traces = [(r,1) for r in rates] + [(rates[-1] if len(rates)==1 else rates[len(rates)//2],8)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # M0/M1 / audit: stream each completed paired window to disk, including
    # the replay schedule, actual timings, output parity and local source hash.
    files = [Path(__file__), *sorted((ROOT/"src/ncm_serving").glob("*.py"))]
    utilization = args.output.with_suffix(".gpu.csv")
    with args.output.open("x", encoding="utf8") as f, gpu_activity(utilization):
        def record(data):
            f.write(json.dumps(data, separators=(",",":"))+"\n")
            f.flush()
        try:
            topo = subprocess.run(["nvidia-smi","topo","-m"], capture_output=True, text=True, timeout=10)
            topology = topo.stdout if not topo.returncode else topo.stderr
        except (OSError, subprocess.TimeoutExpired) as exc:
            topology = str(exc)
        driver = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,name,driver_version",
                                          "--format=csv"], text=True)
        record(dict(kind="manifest", gpu=[torch.cuda.get_device_name(d) for d in devices],
                    torch=torch.__version__, cuda=torch.version.cuda, topology=topology,
                    driver=driver, utilization_csv=utilization.name, precision="FP32",
                    tf32_matmul=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32,
                    devices=args.devices, host_time=datetime.now().astimezone().isoformat(),
                    route=route, model=reference.model_id, upstream=SUPPORTED_NCM_SHA,
                    source={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                    input_sha256=hashlib.sha256(prefixes.numpy().tobytes()).hexdigest(),
                    cfg=args.cfg, batch=args.batch, seed=SEED, slo_ms=args.slo_ms,
                    stack=args.stack, move_prefix_kv=args.move_prefix_kv, rates=rates, capacity=calibration["req_per_second"],
                    exact_preflight=True))
        for w in range(args.windows):
            ordered = paths[w % len(paths):] + paths[:w % len(paths)]
            for rate, burst in traces:
                for cut, mode in ordered:
                    for d in devices:
                        torch.cuda.reset_peak_memory_stats(d)
                    result = window(select_split(cut), mode, route, batches, gold, args.cfg, args.batch,
                                    args.requests, rate, args.slo_ms, burst)
                    result.update(kind="window", window=w, split=cut, mode=mode, rate=rate,
                                  burst_batches=burst,
                                  peak_allocated_bytes=[torch.cuda.max_memory_allocated(d) for d in devices],
                                  peak_reserved_bytes=[torch.cuda.max_memory_reserved(d) for d in devices])
                    record(result)
                    if result["wrong"]:
                        raise AssertionError("timed window differs from eager")


if __name__ == "__main__":
    main()
