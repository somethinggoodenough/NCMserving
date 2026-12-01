# S0 / S4 单卡在线调度短窗对照

RTX 4060 上，整请求动态组批在全部 12 个 CFG / 负载组合中都有更高的 500 ms goodput，逐层调度继续作为显式实验选项。以 CFG=0、100% 负载为例，同一条 48 请求轨迹，整请求用 7 批完成 level 0，其中 5 批是 B=8。逐层调度提前接纳了新到达请求，level 0 执行了 15 批，到最后一层仍需 12 批。每个请求都跑满 11 层，较小的批量增加了总执行次数。

每个数来自一个 48 请求窗口。WMT14、FP32、TF32 off、F01 单次 prefill、旧版复制交接、B 上限 8、主动等待上限 2 ms，GPU 为 RTX 4060 8 GiB，PyTorch 2.6.0+cu118、驱动 621.01。100% 指 32 个预先排队请求的校准速率，CFG=0/1 分别为 44.84 / 31.21 req/s。普通轨迹按指数分布生成到达间隔，突发轨迹交替使用长、短间隔。同一对照使用完全相同的到达时刻、输入和 seed。基准用高精度单调计数器计时，500 ms 从计划到达算到最终 IDs 在 CPU 上可读。goodput 分母包括排空队列的时间。

| CFG | 负载 | 整请求 goodput (req/s) | 逐层 goodput (req/s) | 整请求 p95 (ms) | 逐层 p95 (ms) |
|---:|:---|---:|---:|---:|---:|
| 0 | 25% | 11.78 | 0.45 | 288 | 900 |
| 0 | 50% | 22.19 | 0.35 | 285 | 1326 |
| 0 | 75% | 32.98 | 0.45 | 353 | 1228 |
| 0 | 100% | 28.55 | 0.49 | 589 | 1286 |
| 0 | 125% | 16.08 | 1.63 | 639 | 1232 |
| 0 | 突发 | 31.55 | 0.38 | 477 | 1552 |
| 1 | 25% | 8.38 | 5.41 | 315 | 659 |
| 1 | 50% | 15.69 | 1.23 | 304 | 979 |
| 1 | 75% | 21.94 | 0.39 | 479 | 1093 |
| 1 | 100% | 20.27 | 0.43 | 603 | 1192 |
| 1 | 125% | 8.70 | 0.47 | 767 | 1179 |
| 1 | 突发 | 19.37 | 0.31 | 621 | 1730 |

100% 负载下，整请求 / 逐层峰值 allocated 显存分别为 1444 / 1449 MiB（CFG=0）和 1501 / 1605 MiB（CFG=1）。两种 CFG 下逐层调度均有 47/48 请求超时。全部 1152 个计时请求最终完成，逐请求 313 个 concept codes 与 64 个最终 IDs 全部匹配历史 native eager，无拒绝、无残留请求。两个 CFG 还通过了入队取消、运行中取消，以及随机采样下已完成请求与独立 native eager 的输出和 RNG 状态比较。48 条的窗口不足以作 p99 或五窗稳定收益验收。[原始轨迹、延迟、逐层批量、内存和版本](S0-S4-online.json)

## 在目标 GPU 上复测

从仓库根目录运行。设置 `NCM_ROOT`、`CHECKPOINT_DIR`、`TOKENIZER_DIR` 和 `DATA_DIR` 指向固定版本的上游 checkout、本地 WMT14 权重、Qwen tokenizer 和包含 `sources.pickle`、`reference_translations.pickle` 的数据目录。脚本默认先在该卡的 native eager 路径生成比对用的 codes 和 IDs，将生成参数和参考输出哈希写入 manifest。已有历史输出时可加 `--historical-dir DIR`。

```bash
for cfg in 0 1; do
  python benchmarks/online.py --ncm-root "$NCM_ROOT" --checkpoint-dir "$CHECKPOINT_DIR" \
    --tokenizer-dir "$TOKENIZER_DIR" --data-dir "$DATA_DIR" --cfg "$cfg" \
    --output-dir "reports/raw/online-full-cfg$cfg"
done
```

默认每窗 10,000 个请求、每档 5 个窗口、每种策略 6 档负载。输出目录应为新目录。逐条结果写入各窗口 JSON，到达轨迹按输入索引与 seed 保存，`paired-summary.json` 保留配对 goodput 与 p95 变化。加入 `--requests 48 --windows 1 --calibration-batches 4` 可复现本次规模。可用 `--move-prefix-kv`、`--graph-batches 1 2 3`、`--fixed-kv` 或 `--fused-qk` 让两种调度共用在目标卡上已验证的执行路径。

服务入口为 `LevelBatchServer(runtime, policy="level")`。每个独立请求向 `submit` 传入一行 CPU prefix 和 seed，`dispatch()` 返回本次完成请求的结果，键为请求 ID。没有可立即执行的工作时，`wake_at()` 返回与 `time.perf_counter()` 同一时钟的下一个唤醒时间。运行中可在两次 dispatch 之间调用 `cancel(request_id)`。同一接口用 `policy="whole"` 可以运行整请求对照。[调度器实现](../../src/ncm_serving/level_batch.py)
