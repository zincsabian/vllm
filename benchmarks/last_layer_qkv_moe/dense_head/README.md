# 全词表 LM head 融合与 vLLM 原生采样实测

两卡专家并行的原生推理基线、融合策略排名和逐负载延迟见 [EP=2 端到端对照](ep2/README.md)。

按上游 PR #68283 的负载在本模型重测的首 token 延迟、输出吞吐和单卡离线延迟见 [同口径 MoE 测试](pr68283/README.md)。

2026-12-01，在 A100-SXM4-80GB 上运行 Qwen3.5-35B-A3B BF16，TP=1、PP=1、EP 关闭。三组均关闭上一轮的 QKV 和 MoE 行裁剪。每次 head 调用都产生形状为 `[M, 248320]` 的连续 BF16 logits，然后进入 vLLM 的正常采样或 prompt 打分流程。M 等于本次 vLLM 需要投影的位置数。客户端另外向每个实现请求了两次全部 248,320 项 logprob，并逐 ID 检查返回值。

| 实现 | residual 与 RMSNorm | 全词表投影 |
|---|---|---|
| native | 原生 fused residual add + Gemma RMSNorm | 原生 BF16 LM head |
| inline | 先写出 FP32 residual sum | 一次 Triton kernel 内做完整 RMSNorm、learned scale、BF16 cast 和全词表 GEMM |
| hoist | residual add 时计算行 RMS，并以 FP32 写出归一化激活 | 一次 Triton kernel 内做 learned scale、BF16 cast 和全词表 GEMM |

所有投影线程块都完成整个 2048 维 hidden 累加，并写出负责的全部词表列。两个候选都保留标准 logits 接口，测试未使用指定 token gather、top‑N 专用 head 或 split‑K。调优覆盖单行向量点积、Tensor Core tile 尺寸、warp 数、流水级数及多行时的 tile 访问顺序。候选打开时，模型和输出头之间使用私有 FP32 状态。生产默认仍为原生路径。

**结论。** 当 head 只处理 1–16 行时，hoist 的整段 GPU 算子耗时在本次测量中较低。服务端收益取决于采样、并发和输出长度。1024-token prompt、并发 8、top-k + top-p 生成 128 token 的完整请求在 native 与 hoist 下分别为 2498.27 和 2493.40 ms，同卡耗时下降范围是 +0.13% 至 +0.26%。逐 prompt 位置返回 top‑20 时，原生路径在四个长度均最快。

## 端到端生成

单位为 ms。E2E 从取得客户端并发槽、发起 HTTP 请求开始，到读取完成整个响应结束。TTFT 到首个流式 token。吞吐按总输出 token 数除以所有对应测试轮的实际用时计算。表中“下降”为 `(1 − 候选 / native) × 100%`。末两列依次为 native / hoist。top20 指 greedy 并返回 top‑20 logprobs。

| 采样 | Prompt | 并发 | 生成 token | 原生 E2E | inline E2E | hoist E2E | hoist 耗时下降 | TTFT ms | 输出 token/s |
|---|---|---|---|---|---|---|---|---|---|
| top20 | 128 | 1 | 1 | 35.65 | 35.90 | 35.84 | -0.52% | 35.55 / 35.74 | 28.02 / 27.87 |
| top20 | 256 | 4 | 1 | 102.15 | 102.50 | 101.67 | +0.46% | 102.08 / 101.60 | 38.41 / 38.56 |
| top20 | 512 | 4 | 1 | 145.40 | 145.63 | 145.51 | -0.07% | 145.33 / 145.43 | 26.71 / 26.68 |
| top20 | 1024 | 4 | 1 | 233.84 | 234.20 | 233.81 | +0.01% | 233.76 / 233.74 | 16.01 / 16.02 |
| top20 | 1024 | 16 | 1 | 588.87 | 590.66 | 589.15 | -0.05% | 588.79 / 589.09 | 17.64 / 17.63 |
| top20 | 2048 | 1 | 1 | 116.82 | 117.11 | 116.76 | +0.05% | 116.71 / 116.68 | 8.55 / 8.56 |
| top20 | 4096 | 4 | 1 | 831.91 | 833.13 | 831.42 | +0.06% | 831.77 / 831.28 | 4.45 / 4.45 |
| top20 | 128 | 1 | 16 | 181.60 | 178.42 | 179.06 | +1.40% | 45.70 / 45.39 | 88.09 / 89.34 |
| top20 | 512 | 8 | 16 | 452.62 | 453.15 | 452.18 | +0.10% | 187.34 / 187.49 | 251.49 / 251.84 |
| greedy | 128 | 1 | 64 | 631.78 | 614.62 | 624.39 | +1.17% | 44.93 / 44.71 | 101.29 / 102.49 |
| topp | 512 | 4 | 64 | 853.13 | 856.65 | 851.43 | +0.20% | 133.61 / 133.44 | 299.50 / 300.10 |
| random_fast | 512 | 8 | 64 | 1230.94 | 1234.02 | 1229.41 | +0.12% | 204.55 / 205.16 | 413.24 / 413.73 |
| topk_topp | 1024 | 8 | 128 | 2498.27 | 2498.36 | 2493.40 | +0.20% | 340.48 / 339.77 | 406.91 / 407.75 |

## 不同 sampler

每条 prompt 256 token，生成 8 token。temperature 为 0.8，top‑k 为 50，top‑p 为 0.9，min‑p 为 0.10。penalty 使用 presence/frequency 0.5、repetition 1.15。bias 为两个 token 施加 +8 和 −8。allowed 限制为 5 个 ID。此组逐 token 校验白名单。mixed 将八种策略混在同一并发负载。random_fast 启用 top‑k 和 top‑p、关闭 seed 和 logprobs。greedy100 返回 100 个候选，其他有分数的生成负载要求至少返回 20 个候选。

| 采样 | 并发 | 原生 E2E ms | inline ms | hoist ms | hoist 耗时下降 | hoist 完整序列匹配 |
|---|---|---|---|---|---|---|
| greedy | 4 | 178.03 | 176.28 | 176.38 | +0.93% | 72/72 |
| temperature | 4 | 180.83 | 179.95 | 179.96 | +0.48% | 72/72 |
| topk | 4 | 181.50 | 180.29 | 180.11 | +0.76% | 72/72 |
| topp | 4 | 180.78 | 179.81 | 179.40 | +0.76% | 72/72 |
| topk_topp | 4 | 181.58 | 180.95 | 181.15 | +0.24% | 72/72 |
| minp | 4 | 191.26 | 192.31 | 191.12 | +0.08% | 72/72 |
| penalty | 4 | 181.19 | 180.26 | 180.08 | +0.61% | 72/72 |
| bias | 4 | 175.11 | 175.05 | 175.27 | -0.09% | 72/72 |
| allowed | 4 | 188.38 | 184.35 | 182.29 | +3.23% | 48/48 |
| mixed | 8 | 262.60 | 259.97 | 263.60 | -0.38% | 48/48 |
| random_fast | 4 | 176.19 | 175.65 | 175.22 | +0.55% | 未设种子 |
| greedy100 | 4 | 178.89 | 178.98 | 177.90 | +0.55% | 72/72 |

## 每个 prompt 位置都打分

调用 `prompt_logprobs=20`，每一个可预测的 prompt 位置都实际返回至少 20 个候选。接口使用非流式响应。表内延迟包含整段 prompt 的 head 计算、原生打分、JSON 编码、传输和客户端解析。

| Prompt | 原生 E2E ms | inline ms | hoist ms | hoist 耗时下降 | hoist 整条 prompt 候选集合匹配 |
|---|---|---|---|---|---|
| 32 | 46.37 | 46.82 | 47.24 | -1.87% | 36/36 |
| 128 | 70.77 | 73.40 | 72.07 | -1.84% | 36/36 |
| 512 | 185.64 | 192.88 | 188.70 | -1.65% | 36/36 |
| 1024 | 344.34 | 363.48 | 350.95 | -1.92% | 30/36 |

## 完整算子与数值对照

CUDA event 实测从末层 MoE 输出和 residual 起算，包括准备状态、RMSNorm 和完整 dense head。使用一张独占 GPU，三个实现交错测量，7 轮、每轮 5 次图回放，取轮中位数。为重用原生算子会就地写入的输入，三个实现支付相同的拷贝成本。512 行以内取自同一次未裁剪的真实 forward。1024 行算子测试重复该 512 行输入。1024-token HTTP 测试使用真实长度的 prompt。

| 投影行数 M | 原生 µs | inline µs | hoist µs | hoist 耗时下降 |
|---|---|---|---|---|
| 1 | 587 | 561 | 556 | +5.17% |
| 2 | 591 | 597 | 574 | +2.91% |
| 3 | 595 | 601 | 577 | +3.03% |
| 4 | 598 | 604 | 579 | +3.12% |
| 8 | 608 | 616 | 587 | +3.40% |
| 16 | 620 | 639 | 599 | +3.34% |
| 32 | 666 | 779 | 656 | +1.45% |
| 64 | 686 | 1510 | 689 | -0.42% |
| 128 | 712 | 3033 | 1064 | -49.42% |
| 256 | 1019 | 6045 | 1894 | -85.79% |
| 512 | 1967 | 12081 | 3740 | -90.15% |
| 1024 | 3941 | 23482 | 7595 | -92.74% |

- 全词表 HTTP 回传使用 `logprobs=248320`，三组均返回 0–248319 全部 ID。两条 prompt 上两种候选与原生的 top‑1 均相同。最大绝对 logprob 差为 0.031246，重新归一化后最大总变差距离为 3.58e-06。这两条人造输入不能代表任务准确率。
- 完整算子逐列对照包括 BF16 cast 和 dot reduction 顺序。两种候选在本次真实输入的全部测试 shape 中各出现 0 个 top‑1 差异，最大 logits 绝对差为 0.03125。完整精度明细保存在逐元素检查结果中。
- HTTP 性能矩阵共 7776 个计时请求，输入是固定 token ID 构造的不同 prompt。按相同物理卡、重复轮次和输入逐条对齐，inline 完整序列匹配 2472/2472，hoist 匹配 2472/2472。这里包括 greedy 和显式固定种子的请求。无固定 seed 的随机采样检查服务、长度及耗时。所有带 logprobs 的请求都检查每个返回 token 的候选数量。首个输出 token 的共有候选分数差记录在全表。
- 1024-token prompt 候选集合差异另用 6 条 prompt 逐位置复测。每个候选共检查 6138 个位置，inline 有 1 处、hoist 有 1 处返回的候选 ID 集合发生变化。改变的是 prompt 2 的位置 218，原生包含 ID 264，候选实现包含 ID 321。原始排名与分数见[逐位置核查](results/prompt-rank-audit.json)。

## 实验范围与复现

运行 vLLM V1 HTTP 服务，PyTorch 2.14.0+cu130，Triton 3.8.0。关闭 prefix caching，最大调度 token 数 2048、最大并发序列 16，使用 PIECEWISE CUDA Graph 和相同 KV cache 配置。每个服务独占一张 A100。延迟、采样及 prompt 主测试各用两张卡，每张卡顺序运行完整的原生及候选服务。延迟和长输出按 native → inline → hoist 与反向顺序。采样和 prompt 测试分别轮换首尾组，allowed 和 mixed 只用一张卡。均先预热。主延迟每卡每格 4×20 请求，sampler 3×12，prompt 3×6，长输出 3×8，allowed/mixed 3×16。均值等权于对应计时请求。完整表含两块卡各自的耗时变化范围、小于零表示退化。多卡阶段共享宿主机，框架调度和 HTTP 波动会影响小幅差异。

候选已集成在该分支的 NVIDIA Qwen3.5 模型实现中。普通 vLLM 入口可以启用，无需 benchmark worker。worker extension 在测量时记录 head 行数、宽度和 dtype。以下示例重现 inline 模式，切换为 `hoist` 即可测试另一候选，移除 `--additional-config` 即为原生对照。

```bash
export VLLM_ENABLE_LAST_LAYER_FFN_PRUNING=0 VLLM_ENABLE_LAST_LAYER_QKV_PRUNING=0
export VLLM_USE_BREAKABLE_CUDAGRAPH=1
.venv/bin/vllm serve /model --served-model-name bench --language-model-only \
  --dtype bfloat16 --tensor-parallel-size 1 --max-num-seqs 16 \
  --max-model-len 4128 --max-num-batched-tokens 2048 --no-enable-prefix-caching \
  --compilation-config '{"mode":0,"cudagraph_mode":"PIECEWISE","prefill_cudagraph_capture_token_sizes":[1,2,4,8,16,32,128,256,512,1024,2048]}' \
  --additional-config '{"qwen35_dense_head":"inline"}' --max-logprobs 100
```

完整词表回传需要将服务的 `--max-logprobs` 改为 `248320`，请求设置 `logprobs=248320` 与 `return_tokens_as_token_ids=true`。日常采样继续按请求选取返回候选数。复现性能时可在隔离的 loopback 环境按下面的入口运行。模型挂载至 `/model`，每次运行设置可见 GPU。

```bash
bench="$PWD/benchmarks/last_layer_qkv_moe/dense_head"
export PYTHONPATH="$bench:$PWD${PYTHONPATH:+:$PYTHONPATH}"
out=$(mktemp -d)
.venv/bin/python "$bench/capture_dense.py" "$out/weights"
.venv/bin/python "$bench/tune.py" "$out/weights" "$out/tuned" 1 2 3 4 8 16 32 64 128 256 512
.venv/bin/python "$bench/verify_dense.py" "$out/weights" "$out/full-op.json"
.venv/bin/python "$bench/serve_compare.py" "$out/latA" latency native inline hoist --requests 20 --repeats 4
.venv/bin/python "$bench/serve_compare.py" "$out/sampleA" sampling native hoist inline --requests 12 --repeats 3
.venv/bin/python "$bench/serve_compare.py" "$out/decodeA" decode native inline hoist --requests 8 --repeats 3
.venv/bin/python "$bench/serve_compare.py" "$out/promptA" prompt native inline hoist --requests 6 --repeats 3
.venv/bin/python "$bench/serve_compare.py" "$out/allV" vocabulary native inline hoist --requests 2 --repeats 1
.venv/bin/python -m pytest -q tests/kernels/models/test_qwen35_dense_head.py
```

完整矩阵的配对服务按下表运行。将每个目录作为 `serve_compare.py` 的第一个参数，将套件和模式顺序依次作为其余位置参数。每对服务分别固定在两张物理卡上，同一目录内的三个模式依次使用同一张卡。

| 套件 | 输出目录与模式顺序 | 每格每轮请求 × 轮数 |
|---|---|---|
| latency | latA · native inline hoist，latB · hoist inline native | 20 × 4 |
| decode | decodeA · native inline hoist，decodeB · hoist inline native | 8 × 3 |
| sampling | sampleA · native hoist inline，sampleB · inline hoist native | 12 × 3 |
| prompt | promptA · native inline hoist，promptB · hoist inline native | 6 × 3 |
| mixed | mixed · native inline hoist | 16 × 3 |
| vocabulary | allV · native inline hoist | 2 × 1 |
| prompt_audit | rankAudit · native inline hoist | 6 × 1 |

收集上述目录后运行 `.venv/bin/python "$bench/summarize.py" "$out" "$out/results"`。该命令读取 `tuned/` 的配置扫描结果，并把历史首次扫描的 `tune/`（如有）一并归档。`verify_dense.py` 输出的 `full-op.json` 单独保留。

[HTTP 全表，含 P95、吞吐和实测 head 行数](results/http.csv) · [各轮的逐请求记录](results/http-rounds.jsonl.gz) · [完整词表的概率对照](results/vocabulary.csv) · [完整算子回放及逐元素核查](results/full-op.json) · [GEMM 配置扫描原始记录](results/tuning.jsonl.gz) · [各行数的投影时间](results/kernel.csv)。

专用 kernel 测试覆盖空输入、非连续输入、词表尾列掩码和跨 tile 的行数，结果为 `14 passed`。与现有末层回归测试一起使用本地 Qwen 权重重跑，结果为 `25 passed, 1 deselected, 17 warnings in 177.89s (0:02:57)`。离线机上缺少 Llama-3.2-1B-Instruct 权重，该项未验证。
