"""Stage S1/S2 / collect node-level Nsight Systems timelines when Kineto has CPU only."""
import argparse
import json
from pathlib import Path
import sqlite3
import subprocess
import sys


def union_ns(ops):
    end, duration = 0, 0
    for a, b in sorted(ops):
        duration += max(0, b-max(a,end))
        end = max(end,b)
    return duration


def summarize(database):
    with sqlite3.connect(database.resolve().as_uri()+"?mode=ro",uri=True) as db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master")}
        ranges = db.execute("""SELECT COALESCE(e.text,s.value),e.start,e.end FROM NVTX_EVENTS e
            LEFT JOIN StringIds s ON e.textId=s.id WHERE COALESCE(e.text,s.value) LIKE 'S1-S2/%'""").fetchall()
        rows = []
        for name, start, end in ranges:
            def ops(kind):
                table = "CUPTI_ACTIVITY_KIND_"+kind
                if table not in tables:
                    return []
                return db.execute(f"SELECT start,end FROM {table} WHERE start>=? AND end<=?",
                                  (start,end)).fetchall()
            kernels = ops("KERNEL")
            memops = ops("MEMCPY") + ops("MEMSET")
            all_ops = kernels + memops
            if not kernels:
                raise RuntimeError(f"{name}: Nsight recorded no kernel events")
            span = max(b for _,b in all_ops) - min(a for a,_ in all_ops)
            launches = []
            for table in ("CUPTI_ACTIVITY_KIND_RUNTIME","CUPTI_ACTIVITY_KIND_DRIVER"):
                if table in tables:
                    launches.extend(db.execute(f"""SELECT t.start,t.end FROM {table} t
                        JOIN StringIds s ON s.id=t.nameId WHERE s.value LIKE '%Launch%'
                        AND t.start>=? AND t.end<=?""",(start,end)).fetchall())
            rows.append(dict(variant=name.split("/")[-1],kernel_events=len(kernels),
                             memop_events=len(memops),span_ms=span/1e6,
                             kernel_ms=union_ns(kernels)/1e6,memop_ms=union_ns(memops)/1e6,
                             idle_gap_ms=(span-union_ns(all_ops))/1e6,
                             launch_api_calls=len(launches),launch_cpu_ms=union_ns(launches)/1e6))
        if len(rows) != 3:
            raise RuntimeError(f"expected three warm request ranges but found {len(rows)}")
    return rows


def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    args.trace_dir.mkdir(exist_ok=True,parents=True)
    trace = args.trace_dir / "node-trace"
    report = trace.with_suffix(".nsys-rep")
    database = trace.with_suffix(".sqlite")
    if report.exists() or database.exists():
        raise FileExistsError("select an unused trace directory")
    common = []
    for key in ("ncm-root","checkpoint-dir","tokenizer-dir","data-dir","trace-dir","output"):
        common.extend(("--"+key,str(getattr(args,key.replace("-","_")))))
    subprocess.run([args.nsys,"profile","--trace=cuda,nvtx","--sample=none","--cpuctxsw=none",
                    "--capture-range=cudaProfilerApi","--cuda-graph-trace=node","--output",trace,
                    sys.executable,Path(__file__).with_name("stack_trace.py"),"--nvtx-only",
                    *common],check=True)
    subprocess.run([args.nsys,"export","--type=sqlite","--output",database,report],check=True)
    result = dict(batch=1,cfg=0,warmups=3,requests_per_variant=1,
                  nsys=subprocess.check_output([args.nsys,"--version"],text=True).strip(),
                  rows=summarize(database))
    args.output.write_text(json.dumps(result,indent=2),encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nsys",default="nsys")
    for name in ("ncm-root","checkpoint-dir","tokenizer-dir","data-dir","trace-dir","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    main(parser.parse_args())
