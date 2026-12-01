# S1 / S2 单卡筛选

RTX 4060 上，B=1、CFG=0 时，单次 prefill 的吞吐从普通执行的 8.47 req/s 提高到 CUDA Graph 的 21.42 req/s。图中再融合 Q/K 的 RMSNorm 与 RoPE 后测得 27.19 req/s。下面每格只测 1 个窗口，每窗 8 个 WMT14 输入，先预热 2 批。B=8 每窗仅有一个计时批次。表中最快项用于选择后续复测对象，五窗验收仍待执行。

| B | CFG | 单次 prefill 普通执行 (req/s) | 单次 prefill 图重放 (req/s) | 本窗口最快且输出通过的候选 | 该候选 req/s |
|--:|--:|--:|--:|---|--:|
| 1 | 0 | 8.47 | 21.42 | 图 + 融合 QK | 27.19 |
| 1 | 1 | 8.40 | 19.44 | 图 + 融合 QK | 21.27 |
| 4 | 0 | 31.76 | 49.61 | 图 + 固定 KV | 52.78 |
| 4 | 1 | 28.41 | 32.24 | 图 + 融合 QK | 34.48 |
| 8 | 0 | 50.18 | 62.81 | 图 + 融合 QK | 65.36 |
| 8 | 1 | 33.48 | 33.98 | 图 + 融合 QK | 36.55 |

48 个变体窗口的全部 concept codes 和 final IDs 均与同批 eager 参照逐元素相等。8 项 B=2/3 图重放检查覆盖 CFG 0/1、greedy 和随机采样、交错请求、取消、未捕获形状和 RNG 延续。融合算子在 12 个 block、11 种实际长度上与 PyTorch 的 Q/K 输出最大绝对差为 1.91e-6。计时边界从 CPU 上已分词的输入到最终 IDs 回到 CPU，图捕获、权重加载和正确性比对在边界外。[原始窗口和分 level profile](S1-S2-screen.json) · [算子与交错验证](S1-S2-parity.json)

Nsight Systems 单独采集了 B=1、CFG=0 的一次预热后请求，按节点跟踪 CUDA Graph。从普通执行、图重放到图重放加融合，GPU kernel 数依次为 5460、5482、2698，主机 launch API 调用数为 5460、734、734。在该请求首个和末个 GPU 操作之间，未执行已记录 kernel、复制或 memset 的时长分别为 126.79、4.33、4.02 ms。图重放主要缩短提交间隙，融合进一步减少 kernel 数。表中吞吐使用独立、关闭 profiler 的运行。[Nsight 节点级统计](S1-S2-nsys.json)

Python API 可按指定 batch 和 CFG 提前捕获，未列出的形状走普通执行。每个 executor 使用创建时的设备和提交 stream。关闭时先等待已提交的请求完成或取消。固定 KV 通过 `fixed_kv=True` 独立启用，`double_prefill=True` 提供 S1 双次前向对照。CLI 提供 `--cuda-graph`、`--fused-qk`、`--fixed-kv`。

```python
from ncm_serving import NCMServingSystem
from ncm_serving.stack import StackOptions

options = StackOptions(graph_shapes=((1, 0), (4, 0)), fused_qk=True)
serving = NCMServingSystem(runtime, prefix_cache=True, stack_options=options)
try:
    result = serving.generate_text(["Ein Beispieltext"], seed=20261023, cfg=0)
finally:
    serving.close()
```

复现时使用项目的固定 NCM checkout、WMT14 generator/tokenizer 权重和本地 WMT14 输入。以下命令假定已安装本项目，或已将 `src` 加入 `PYTHONPATH`。

```text
python benchmarks/stack_matrix.py --ncm-root NCM --checkpoint-dir WEIGHTS --tokenizer-dir TOKENIZER --data-dir WMT14 --samples 8 --windows 1 --warmups 2 --output reports/raw/new-screen.json
python scripts/validate_stacks.py --ncm-root NCM --checkpoint-dir WEIGHTS --tokenizer-dir TOKENIZER --data-dir WMT14 --output reports/raw/new-parity.json
python benchmarks/stack_nsys.py --ncm-root NCM --checkpoint-dir WEIGHTS --tokenizer-dir TOKENIZER --data-dir WMT14 --nsys NSYS_EXECUTABLE --trace-dir reports/raw/new-node-trace --output reports/raw/new-node-trace.json
```

`stack_matrix.py` 默认覆盖 8 个变体与 6 个 B/CFG 组合，每格 5 个轮换窗口，每窗 1024 个输入。使用 `--variants` 可缩小复测范围。每窗写入原始批耗时、独立 profile、正确性结果、捕获耗时和显存。首次窗口若有输出差异，脚本保留该格失败记录并停止为该变体继续计时。
