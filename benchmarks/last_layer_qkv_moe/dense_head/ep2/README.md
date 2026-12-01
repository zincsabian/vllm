# EP=2 全词表推理：原生 vLLM 与两种 LM head 融合的端到端对照

**Qwen3.5-35B-A3B BF16 在双 A100 上，`hoist` 排第一，四种生成负载的综合端到端延迟比原生下降 1.69%。`inline` 排末位，综合延迟增加 0.38%。** 最大差异出现在 512 输入、32 输出、并发 8 的 greedy 请求。原生平均 552.69 ms，`hoist` 为 520.32 ms，`inline` 为 562.35 ms。

| 实现 | 实际执行的末层操作 | 延迟指数（原生 = 100） | 相对原生加速比 | 分别在卡对 A / B / C 的延迟下降 |
|---|---|---:|---:|---|
| `hoist` | residual add 同时计算行 RMS 并归一化，learned scale 与 BF16 转换融合进全词表投影 | 98.31 | 1.0172× | +2.41% / +1.36% / +1.29% |
| 原生 vLLM | 原生 residual add + Gemma RMSNorm，接原生 BF16 LM head | 100.00 | 1.0000× | 0 / 0 / 0 |
| `inline` | residual add 写出 FP32 状态，整个 Gemma RMSNorm 融进全词表投影，各词表 tile 重算行 RMS | 100.38 | 0.9962× | −0.48% / −0.81% / +0.16% |

## 常规生成延迟

每个实现、每个负载 192 个请求。延迟单位为 ms，指客户端发出 HTTP 请求到读完整个流式响应。表中 ms 为全部请求的算术均值。百分比先在同一物理卡对上与原生比较，再取三个卡对耗时比的几何平均。正值表示节省延迟。

| 采样 | 输入 token | 输出 token | 客户端并发 | 原生 ms | hoist ms | hoist 延迟下降 | inline ms | inline 延迟下降 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Greedy | 128 | 64 | 1 | 691.84 | 691.38 | +0.06% | 691.47 | +0.05% |
| Greedy | 512 | 32 | 8 | 552.69 | 520.32 | +5.91% | 562.35 | -1.74% |
| Top-p | 1024 | 128 | 8 | 1881.87 | 1873.55 | +0.44% | 1880.13 | +0.09% |
| Top-k + top-p | 2048 | 32 | 16 | 1376.76 | 1373.69 | +0.22% | 1375.83 | +0.07% |

512-token greedy 在三个卡对上分别测得 `hoist` 节省 10.34%、4.51%、2.68%。该负载的输出吞吐从 457.53 增至 485.98 token/s。在同一负载中，选出原生 12 次复测输出一直相同的 7 条 prompt，得到 84 个可配对的请求。`hoist` 在这 84 次中生成序列全部匹配，平均延迟按相同方法下降 6.11%。这些请求与其他 prompt 同批调度。其余三个负载的 `hoist` 平均收益均低于 0.5%。

## 全词表、采样与输出核对

- EP=2 通过 DP=2、TP=1、PP=1 实现。两个 rank 各持有末层 256 个专家中的 128 个，每个 rank 都有完整的 `[248320, 2048]` LM head。两种融合都发生在本地 rank，MoE 专家计算与跨卡通信沿用原生实现。两种 kernel 均在负责的每列上完成 2048 维累加。两边实际调用均经检查，输出为连续的 `[M, 248320]` BF16 logits，交给 vLLM 原生采样器。
- 四种常规生成负载均通过流式 completions，客户端只请求生成结果。每个实现各计时 768 次。与同卡对、同轮次的原生输出相比，`hoist` 有 619/768 条完整 token 序列相同，`inline` 有 591/768 条相同。原生同卡上相邻轮次循环配对时为 557/768。对原生 12 次都生成同一序列的 prompt，两种融合均为 420/420。该实验使用合成 token 输入，衡量输出一致性和延迟，任务准确率需要业务数据评估。
- 另测 512 输入、并发 2、生成 1 token，对所有可预测的 prompt 位置请求 top‑20 logprobs。非流式 E2E 分别为原生 288.29 ms、`hoist` 287.79 ms（下降 0.18%）、`inline` 296.57 ms（增加 2.86%），包含 JSON 回传和解析。两种融合分别有 192/192 个请求的整条 prompt 返回候选 ID 集合与原生一致。此项单列，不参与常规生成排名。

## 测量条件

2026-12-01，vLLM 分支模型代码 `66540143aa`，引擎报告 v0.34.0。NVIDIA A100-SXM4-80GB，卡对内 NVLink NV12，驱动 535.129.03，PyTorch 2.14.0+cu130，Triton 3.8.0。三组都启用同一套 PIECEWISE CUDA Graph，使用 `allgather_reducescatter` 专家通信、3 GiB KV cache、上限 16 条序列与 2048 个调度 token。各组都关闭 prefix cache、末层 QKV 裁剪和 FFN 裁剪。原生基线采用同分支、同服务参数并使用默认模型计算路径。两个候选各自仅启用对应的 `qwen35_dense_head` 配置。

三个双卡服务分别使用 GPU 2/3、4/5、6/7。每个卡对都跑原生和两个候选，三个卡对轮换实现顺序。请求按 prompt 序号交替固定到 DP rank 0、1。每次重启服务后先对每个负载预热一批，再打乱负载顺序做 4 轮计时，每轮每个负载 16 条请求。相同序号复用相同的合成 token 输入，固定生成长度，设置 `ignore_eos=true`。随机采样使用 temperature 0.8、top-p 0.9 和每条请求固定 seed，组合采样再加 top-k 50。四种常规生成负载等权，三个卡对等权。卡对之间共享主机资源，表中的波动范围为实测范围。

## 复现

从该 vLLM 分支的仓库根目录执行，BF16 权重放在 `/model`。三个命令各自启动双卡服务。在同一网络命名空间复现时依次运行即可。本次测试的三个卡对在同一台机器的独立容器里并行运行，每个容器有自己的 loopback 端口。卡对内切换实现时重启服务并重新预热。

```bash
bench="$PWD/benchmarks/last_layer_qkv_moe/dense_head"
export PYTHONPATH="$bench:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_HOST_IP=127.0.0.1
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=2,3 .venv/bin/python "$bench/serve_compare.py" "$out/A" ep2 native inline hoist --requests 16 --repeats 4
CUDA_VISIBLE_DEVICES=4,5 .venv/bin/python "$bench/serve_compare.py" "$out/B" ep2 inline hoist native --requests 16 --repeats 4
CUDA_VISIBLE_DEVICES=6,7 .venv/bin/python "$bench/serve_compare.py" "$out/C" ep2 hoist native inline --requests 16 --repeats 4
.venv/bin/python "$bench/summarize_ep2.py" "$out" "$out/report"
```

[综合排名](ranking.csv) · [逐负载延迟、P95、TTFT、吞吐与输出对照](workloads.csv) · [双 rank 拓扑与实际 head 调用计数](ranks.json) · [逐请求延迟与完整生成 token ID](rounds.jsonl.gz)
