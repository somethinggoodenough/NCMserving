"""Run the formal S0–S4 workloads serially from a frozen copy of the serving code."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ncm-root", "checkpoint-dir", "tokenizer-dir", "data-dir", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--historical-dir", type=Path,
                        help="optional existing WMT14 eager oracle for the online comparison")
    parser.add_argument("--stages", choices=("offline", "stack", "online"), nargs="+",
                        default=("offline", "stack", "online"))
    args = parser.parse_args()
    folder = args.output_dir.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    # S0 / reproducibility: every worker imports the same snapshot. Later
    # workspace edits cannot change the implementation halfway through a run.
    snapshot = folder / "source"
    for subdir in ("src/ncm_serving", "benchmarks", "scripts"):
        (snapshot / subdir).mkdir(parents=True)
        for source_file in (ROOT / subdir).glob("*.py"):
            shutil.copy2(source_file, snapshot / subdir / source_file.name)
    inputs = []
    for name in ("ncm_root", "checkpoint_dir", "tokenizer_dir", "data_dir"):
        inputs.extend(("--" + name.replace("_", "-"), str(getattr(args, name).resolve())))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (snapshot / "src", snapshot))),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1")
    stages = []
    if "offline" in args.stages:
        stages.append(("S0-S3", "benchmarks/single_device.py", ["--output", str(folder / "S0-S3.json")]))
    if "stack" in args.stages:
        # S1/S2 / new GPU: recheck stochastic continuation and operator parity
        # on this architecture before spending time on the paired matrix.
        stages.append(("S1-S2-parity", "scripts/validate_stacks.py", ["--output", str(folder / "parity.json")]))
        stages.append(("S1-S2", "benchmarks/stack_matrix.py", ["--output", str(folder / "S1-S2.json")]))
    if "online" in args.stages:
        oracle_args = ["--historical-dir", str(args.historical_dir.resolve())] if args.historical_dir else []
        for cfg in (0, 1):
            # S0/S4 / scheduler ablation: keep both policies on the F01 stack.
            tag = f"S0-S4-cfg{cfg}"
            stages.append((tag, "benchmarks/online.py", ["--cfg", str(cfg), *oracle_args,
                           "--output-dir", str(folder / tag)]))
    progress = {"status": "running", "stages": []}
    def save():
        temp = folder / "status.tmp"
        temp.write_text(json.dumps(progress, indent=2), encoding="utf8")
        temp.replace(folder / "status.json")
    for tag, script, options in stages:
        if tag == "S1-S2" and progress["stages"][-1]["exit_code"] != 0:
            progress["stages"].append(dict(stage=tag, status="skipped", reason="failed stack parity"))
            save()
            continue
        command = [sys.executable, str(snapshot / script), *inputs, *options]
        row = dict(stage=tag, command=command, started_unix=time.time(), status="running")
        progress["stages"].append(row)
        save()
        with (folder / f"{tag}.log").open("w", encoding="utf8") as log:
            result = subprocess.run(command, cwd=snapshot, env=env, stdout=log, stderr=subprocess.STDOUT)
        row.update(ended_unix=time.time(), exit_code=result.returncode,
                   status="finished" if result.returncode == 0 else "failed")
        save()
        # S0-S4 / fault isolation: each job validates outputs independently;
        # preserve a failure while collecting evidence from the other jobs.
    success = all(row.get("exit_code") == 0 for row in progress["stages"])
    progress["status"] = "finished" if success else "failed"
    save()
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
