"""M0: measure WMT14 boundary payload sizes on CPU, independent of link speed."""
import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from ncm_serving.engine import NCMLevelExecutor
from ncm_serving.multi_gpu import short_stage
from ncm_serving.runtime import SUPPORTED_NCM_SHA, load_wmt14_runtime
from validate_prefix_kv import load_data, SEED


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ncm-root", "checkpoint-dir", "tokenizer-dir", "data-dir", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rt = load_wmt14_runtime(args.ncm_root, args.checkpoint_dir, args.tokenizer_dir, device="cpu")
    prefixes, _ = load_data(rt, args.data_dir)
    rows = []
    for cut in (1,5):
        ex = NCMLevelExecutor(rt, cut, prefix_cache=True, record_trace=False)
        for batch in (1,4,8):
            for cfg in (0,1):
                for mode in ("transfer","rebuild"):
                    # M0 / payload inventory: count actual packed tensors.
                    # CUDA RNG is absent in CPU packets. On GPU its bytes are
                    # logged by the dual-card runner as host control data.
                    packet, _ = short_stage(ex, "budget", prefixes[:batch], SEED, cfg, mode)
                    counts = packet.byte_counts
                    rows.append(dict(split=cut, batch=batch, cfg=cfg, mode=mode,
                                     fields_bytes=counts, inter_gpu_tensor_bytes=sum(
                                         counts.get(k,0) for k in ("codes","latent","kv"))))
                    packet.cancel()
    result = dict(device="cpu", torch=torch.__version__, upstream=SUPPORTED_NCM_SHA,
                  model=ex.model_id, seed=SEED, prefix_cache=True, rows=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
