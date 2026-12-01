# 单卡和双卡实验

本轮代码使用 WMT14 的 11 个 concept level，按 FP32、TF32 off 运行。每条输入有 313 个 concept codes 和 64 个最终 IDs。RTX 4060 的短测用于筛选候选，正式长跑由另一台 GPU 主机执行。

各项优化省下的成本、逐层调度的退化原因，以及目标 GPU 上的长测判据，见[优化复盘](../reports/results/optimization-analysis.md)。

| Stage | 实验改变的部分 | 核对方法 |
|---|---|---|
| S0 | 单卡 eager 和 F01 单次 prefill，另建整请求动态组批基线 | 预分词 CPU 输入到 CPU 最终 IDs 的时间、逐 level profile、固定到达轨迹 |
| S1 | 同一组输入交叉比较一次/两次 prefill、普通执行/图重放 | 对照 eager 的 codes 和 IDs，记录捕获耗时、预留显存、稳态延迟；B=2/3 另测重排与 RNG |
| S2 | 分别切换 Q/K RMSNorm + RoPE 融合和固定 KV 缓冲区，也可与图重放组合 | 核对真实 head 形状的数值误差，以及端到端输出、耗时和显存 |
| S3 | A→B 交接时把现有 prefix KV 交给新状态 | 检查存储地址、交接期间额外 allocated 显存、旧句柄失效和请求结束时的清理 |
| S4 | 整请求动态组批与逐 level 组批，在相同 CFG 和采样设置下合并请求 | 同一输入轨迹、等待预算和 500 ms 时限，记录按时正确完成的 req/s、延迟分位数和排队 |
| M0/M1 | 两个完整副本对照固定 PD 和早晚 level 切分，比较搬运状态和在目的卡重算 | 两张同型号 GPU，用相同输入、卡数、时限，记录 goodput/GPU 和实际交接耗时 |

**在另一张 GPU 上跑正式单卡矩阵。** 把本仓库代码复制到目标主机，安装与目标 GPU 兼容的 CUDA PyTorch、上游 NCM 运行依赖和本包（`python -m pip install -e .`）。准备上游 NCM 的独立 Git checkout，签出 `c70274273f489abc73832b2b98584a8483b6b203`。checkpoint 目录需要 `generator.pt` 和 `tokenizer.pt`，tokenizer 目录需要完整的本地 Qwen tokenizer，数据目录需要 `sources.pickle` 和 `reference_translations.pickle`。输入文件采用可信的 WMT14 评估数据。

```sh
python benchmarks/run_single_suite.py --ncm-root /data/ncm --checkpoint-dir /data/wmt14-weights --tokenizer-dir /data/qwen-tokenizer --data-dir /data/wmt14 --output-dir results/gpu-run-01
```

入口在新输出目录里保存运行源码快照，串行执行离线对照、图重放与融合校验、算子矩阵和两种 CFG 的在线对照。用 `--stages offline`、`--stages stack`、`--stages online` 可分别安排不同时间段，每次使用新的输出目录。进度在 `status.json`，每项有独立日志及原始数据。检查 stack 矩阵的逐格状态，只有输出通过且完成窗口的候选才参与性能比较。离线默认 B=1/4/8 × CFG=0/1，每格 5 个配对窗口、每窗 1024 条。在线默认每种 CFG 校准自己的饱和吞吐，再跑五档负载和突发流量，整请求与逐 level 路径分别重放相同轨迹，每窗 10,000 条。换卡后重新校准，各种收益只在同一台机器、同一次配对实验内比较。具备原始 native 输出时，可加 `--historical-dir /data/f00-reference`。

**部署时的选项。** 同步 API 的 `prefix_cache=True, move_prefix_kv=True` 启用 S3。S1/S2 使用 `NCMServingSystem(..., prefix_cache=True, stack_options=StackOptions(...))`，其中 `StackOptions` 来自 `ncm_serving.stack`。例如 `graph_shapes=((1, 0.), (1, 1.))` 捕获两种 B=1 的图，`fused_qk=True` 选择融合算子，`fixed_kv=True` 选择固定缓冲区。单独测试各项后再启用组合。S4 使用 `LevelBatchServer(runtime, policy="level")`，逐个提交 CPU prefix，调用 `dispatch()` 推进一轮。它返回本轮就绪的请求 ID 及输出。

**本机短测结果。** [S0/S3 的六格吞吐与交接显存](../reports/results/S0-S3-screen.md)、[S1/S2 的六格候选比较和 Nsight 测量](../reports/results/S1-S2-screen.md)、[S0/S4 在线负载曲线](../reports/results/S0-S4-online.md)均附原始数据。完整双卡命令、打包字节数和 M2 的启动条件见[双卡实验说明](multi-gpu-benchmark.md)。
