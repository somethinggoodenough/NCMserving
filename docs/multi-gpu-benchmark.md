# M0/M1 双卡 benchmark

两张同型号、同显存的 CUDA 卡共用一份到达轨迹。M0 每卡运行一个完整副本，按运行中和排队的批次数分派。M1 的两张卡分别负责切点前后的 level。默认测 `split=1`（level 0 后交接）和 `split=5`（前五个 level 后交接）。每个切点各测两种交接方式。

| 方式 | GPU 间需要搬运 | 目标卡做的工作 |
|---|---|---|
| transfer | codes、prefix KV、非初始 latent | 从主机 token IDs 重建 embedding 和 PAD 信息，恢复 RNG，运行剩余 level |
| rebuild | codes | 另行运行 prefix prefill，并按已完成的 codes 重建 latent |

真实 WMT14 权重的 CPU 打包实测涵盖 B=1/4/8 × CFG=0/1 × 两个切点 × 两种模式。在 B=8、CFG=1 时，split=1 的 transfer 有 113,246,272 B 的 GPU 间张量，rebuild 有 64 B。split=5 分别是 114,822,080 B 和 3,008 B。两种方式还需由主机提供 6,144 B 的 token IDs，以及 RNG 和控制信息。完整字段见 [M0 字节预算](../reports/results/M0-boundary-bytes.json)。双卡 benchmark 在 CUDA 下另外记录 CUDA RNG 状态长度。

**运行。** 准备固定 revision 的上游模型 checkout、WMT14 权重、预分词器和数据，环境中应能运行 `nvidia-smi`。下面的 PowerShell 命令从 serving 仓库根目录执行。根据双卡机器的目录修改前四个参数，若使用虚拟环境先将 `python` 指向该环境。

```powershell
$inputs = @('--ncm-root','reports/raw/pinned-ncm',
            '--checkpoint-dir','../f00/artifacts/wmt14',
            '--tokenizer-dir','../f00/artifacts/qwen3-0.6b-tokenizer',
            '--data-dir','../f00/data/wmt14')
python benchmarks/multi_gpu.py @inputs --devices 0 1 --batch 1 --cfg 0 --requests 32 --windows 1 --rates 32 --output reports/raw/multi-smoke.jsonl
```

正式运行对每个 B/CFG 单独选用单卡已经验证的执行路径。用 `--stack eager`、`--stack cache` 或 `--stack graph` 设置两端执行栈。S3 通过时可加 `--move-prefix-kv`，供 M0 的同卡交接使用。双卡传输支持标准 prefix KV 格式。示例使用缓存和 S3，正式测量默认五窗、每窗 10,000 条、SLO 500 ms。

```powershell
python benchmarks/multi_gpu.py @inputs --batch 8 --cfg 1 --stack cache --move-prefix-kv --splits 1 5 --output reports/raw/multi-b8-cfg1.jsonl
```

**读结果。** 同一批的 B 个样本同时到达，默认五档到达率来自双副本饱和吞吐估计的 25%、50%、75%、100%、125%，另测每次同时到达八批的突发轨迹。部署顺序在相邻窗口中轮换。每个请求的完成时刻以最终 IDs 回到 CPU 为准，逐行核对全部 codes 和 IDs 后才计入 goodput。窗口会排空队列，允许超过 SLO 的请求完成。短跑的 p99 只作诊断。

JSONL 首条记录含源码哈希、模型指纹、输入哈希、驱动、拓扑、FP32/TF32 和传输方式。窗口记录有 goodput/GPU、p50/p95/p99、超时率、显存峰值及逐批实际到达、两端起止时间、打包、传输和重建耗时。同目录的 `.gpu.csv` 是整卡利用率采样，可以用主机时间与窗口对齐。worker busy fraction 表示线程占用时间。重叠字段比较接收端 copy 与发送端计算的墙钟区间。检查实际 DMA 引擎或链路时，可在独立诊断运行中用 Nsight Systems 采样。

`--route host` 显式经过 CPU，`--route peer` 要求双向 peer access。默认根据可访问性选择。双卡结果出来后，在同一个 B、CFG、到达率和设备数上比较 M0 与两个 M1 切点。只有 M1 暴露可消除的传输等待或负载失衡时，再开展计划中的 M2。
