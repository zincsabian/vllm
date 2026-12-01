# Qwen3.5-35B-A3B 按 vLLM PR #68283 的工作负载实测

**末层行裁剪。** 单卡上，使用原生全词表 LM head 时，Q/gate、注意力输出和 MoE 联合行裁剪使两个主表工作点的平均 TTFT 分别下降 1.42% 和 2.06%。三张卡上的 worker 计数器均确认裁剪实际命中。[三组对照、复现命令与 EP=2 支持范围](pruning.md)

## 全词表输出头融合

2026-12-01，以原生 vLLM 为基线，单独开启 `hoist`，在单卡和 EP=2 下测量输出头融合。本文以下各表均关闭末层 QKV 和 MoE 行裁剪。

EP=2 下，上游主表两个工作点的平均首 token 延迟分别下降 0.23% 和 0.39%。2048 输入、并发 1 的两轮分别变化 −0.67% 和 +0.21%。4096 输入、并发 4 的两轮分别变化 −0.44% 和 −0.34%。单卡上，这两个点的平均首 token 延迟分别增加 0.31% 和 0.43%。生成 128 token 时，EP=2 的输出吞吐在 2048 和 4096 输入下分别变化 +4.01%、−0.80%。

## 官方 HTTP 主表负载

每个实现、每个配置共 64 个计时请求。TTFT 的负数表示更快，吞吐的正数表示更快。

| 拓扑 | 输入 | 输出 | 并发 | 平均 TTFT，原生 → hoist（ms） | TTFT 变化 | 输出吞吐，原生 → hoist（token/s） | 吞吐变化 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 单卡 | 2048 | 1 | 1 | 123.71 → 124.09 | +0.31% | 8.07 → 8.05 | −0.30% |
| 单卡 | 4096 | 1 | 4 | 836.20 → 839.78 | +0.43% | 4.56 → 4.54 | −0.42% |
| EP=2 | 2048 | 1 | 1 | 117.47 → 117.20 | −0.23% | 8.50 → 8.52 | +0.24% |
| EP=2 | 4096 | 1 | 4 | 448.01 → 446.28 | −0.39% | 8.53 → 8.57 | +0.39% |

## 作者追加的三个 HTTP 工作点

每个实现、每个配置 64 个计时请求。4096 输入、并发 4、单输出复用同一负载，按照补测的预热和样本数独立计时。两个 128-token 工作点各测一轮，4.01% 的吞吐提升只在 EP=2、2048 输入这个工作点观测到。

| 拓扑 | 输入 | 输出 | 并发 | 平均 TTFT，原生 → hoist（ms） | TTFT 变化 | 输出吞吐，原生 → hoist（token/s） | 吞吐变化 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 单卡 | 4096 | 1 | 4 | 860.77 → 862.32 | +0.18% | 4.54 → 4.53 | −0.18% |
| 单卡 | 2048 | 128 | 1 | 123.30 → 126.34 | +2.47% | 101.29 → 99.29 | −1.97% |
| 单卡 | 4096 | 128 | 1 | 244.54 → 246.80 | +0.92% | 92.02 → 91.92 | −0.11% |
| EP=2 | 4096 | 1 | 4 | 451.18 → 449.41 | −0.39% | 8.67 → 8.70 | +0.38% |
| EP=2 | 2048 | 128 | 1 | 120.39 → 119.05 | −1.11% | 88.49 → 92.04 | +4.01% |
| EP=2 | 4096 | 128 | 1 | 227.17 → 227.02 | −0.07% | 84.51 → 83.83 | −0.80% |

## 单卡离线 LLM.generate

每次提交的每条请求生成 1 个 token。每个实现的均值取自两次独立启动、每次 7 个计时调用。最后一列分别给出两对原生与 hoist 的均值变化。

| 输入 token | 每次提交请求 | 原生均值 ms | hoist 均值 ms | 延迟变化 | 两次配对变化 |
|---:|---:|---:|---:|---:|---:|
| 128 | 1 | 33.02 | 32.91 | −0.34% | −4.14% / +3.63% |
| 128 | 4 | 73.15 | 70.38 | −3.79% | −5.62% / −1.86% |
| 512 | 1 | 48.24 | 48.08 | −0.34% | −1.41% / +0.73% |
| 512 | 4 | 145.05 | 145.45 | +0.27% | +0.06% / +0.48% |
| 2048 | 1 | 112.33 | 112.23 | −0.09% | −0.11% / −0.07% |
| 2048 | 4 | 434.00 | 434.10 | +0.02% | −0.09% / +0.13% |
| 4096 | 1 | 225.12 | 224.70 | −0.19% | −0.08% / −0.29% |
| 4096 | 4 | 886.53 | 887.15 | +0.07% | +0.16% / −0.02% |

共 1,280 个 HTTP 计时请求，全部成功，各批次的输入和生成 token 总数均与目标一致。单卡离线计时 224 次调用，原生和 hoist 可配对的 280 个输出 token ID 全部一致。

## 方法与复现

模型为 Qwen3.5-35B-A3B BF16。测试基于本分支的 `5d812cb5a2`。每个卡组内使用同一物理 GPU 或同一双卡对分别运行原生计算路径和 `qwen35_dense_head=hoist`，服务之间重启。单卡持有 256 个末层专家。EP=2 使用 DP=2、TP=1、PP=1 和 `allgather_reducescatter`，每个 rank 持有 128 个专家。计时前逐 rank 核对了实际模式、专家数以及 `[248320,2048]` 的完整 LM head 权重。所有组都关闭 QKV/FFN 行裁剪和 prefix cache，开启分段 CUDA Graph、关闭 torch compilation，使用原生采样。GPU 为 A100-SXM4-80GB，标准 attention 使用 FlashAttention 2。单个调度步最多 2048 token，较长 prompt 会分块处理。并发指整个服务的在途请求上限，EP=2 使用 vLLM 的默认请求路由。

HTTP 使用分支里官方 `vllm bench serve` 的参数解析器和执行函数。随机数据集 seed 42，长度波动 0，`request-rate=inf`。每个 1-token 主表工作点预热 4 个、计时 32 个请求，重复两次，表中给出两轮官方指标的算术均值。补测的每个工作点预热 16 个、计时 64 个请求，运行一次。128-token 负载显式启用 `--ignore-eos` 固定输出长度。客户端沿用服务端默认采样参数。短输出和长输出各自使用固定卡组，不同卡组在同一主机上同时运行。结果中的亚百分比差异应结合每轮记录解读。

单卡离线按原 PR 的 ABBA 顺序，依次运行 native、hoist、hoist、native，每次重建引擎。每个工作点调用 `LLM.generate` 预热 2 次、计时 7 次，生成 1 token。输入使用相同的固定 token ID，greedy 采样，加载、图捕获和预热不计入延迟。离线“每次提交 4 条”表示一次调用提交四个 prompt，表内耗时是整次调用的墙钟时间。

在仓库根目录通过以下命令复现。每个脚本实例使用服务端口 28799，同一网络命名空间下顺序执行。此处设备编号对应本次运行，权重默认挂载在 `/model`。

```bash
bench="$PWD/benchmarks/last_layer_qkv_moe/dense_head"
export PYTHONPATH="$bench:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_HOST_IP=127.0.0.1
out=$(mktemp -d)
run_http() {
    local devices=$1 topology=$2 size=$3 suite=$4
    shift 4
    for mode in "$@"; do
        CUDA_VISIBLE_DEVICES="$devices" .venv/bin/python "$bench/pr_protocol.py" \
            "$suite" "$mode" "$out/$topology-$suite/$mode" --ep "$size"
    done
}
run_http 1 single 1 short native hoist
run_http 2 single 1 long hoist native
run_http 4,5 ep2 2 short hoist native
run_http 6,7 ep2 2 long native hoist
for arm in A1 B1 B2 A2; do
    case "$arm" in A*) mode=native ;; B*) mode=hoist ;; esac
    CUDA_VISIBLE_DEVICES=3 .venv/bin/python "$bench/pr_protocol.py" \
        offline "$mode" "$out/offline/$arm"
done
```

[官方 PR 性能主表](https://github.com/vllm-project/vllm/pull/68283) · [官方 HTTP 测试命令](https://github.com/vllm-project/vllm/pull/68283#issuecomment-6998373492) · [作者的 128-token 补测](https://github.com/vllm-project/vllm/pull/68283#issuecomment-7184197944) · [HTTP 指标与逐轮变化](serving.csv) · [离线均值、中位数与 token 一致性](offline.csv) · [每轮原始测量和 rank 核对记录](measurements.jsonl.gz)
