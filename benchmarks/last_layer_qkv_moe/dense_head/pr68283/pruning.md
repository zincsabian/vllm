# 末层行裁剪与输出头融合的实测范围

单卡上，末层 QKV + MoE 联合行裁剪在原 PR 的两个 HTTP 工作点使 TTFT 分别下降 1.42% 和 2.06%。三张卡的方向一致。EP=2 尚未接入这条裁剪路径。

上一轮官方工作负载跑的是 hoist 输出头。两个末层行裁剪开关均为 0，正常生成时仍计算 40 个 MoE block。服务日志中的 MoE backend 为 TritonExperts，共 40 层。hoist 用两个 Triton kernel 完成残差相加与 RMS 归一化，以及 learned scale、BF16 转换与完整词表投影。

## 按 PR 的工作点补测单卡末层裁剪

Qwen3.5-35B-A3B BF16，A100-SXM4-80GB，TP=DP=PP=1。三种模式都使用原生完整 LM head 和采样器。原生组关闭裁剪，MoE 组在末层 router 与专家前选行，联合组再将 Q/gate、注意力输出与 O 投影限制到选中行，全量 KV 仍写入缓存。三张 GPU 独立轮换运行三种实现。每条请求生成 1 个 token。表中为平均 TTFT（ms），括号为相对原生节省的时间百分比，正数表示加快。

| 输入 token | 并发 | 每卡预热 / 计时 × 轮数 | 原生 | 仅 MoE | QKV + MoE | 联合在三张卡上分别节省 |
|---:|---:|---|---:|---:|---:|---|
| 2048 | 1 | 4 / 32 × 2 | 123.31 | 122.26 (+0.85%) | 121.56 (+1.42%) | +1.35% / +1.37% / +1.54% |
| 4096 | 4 | 4 / 32 × 2 | 837.03 | 828.70 (+0.99%) | 819.80 (+2.06%) | +2.02% / +2.05% / +2.10% |
| 4096 | 4 | 16 / 64 × 1 | 859.98 | 852.20 (+0.90%) | 842.68 (+2.01%) | +2.35% / +2.06% / +1.63% |

每个工作点、每种实现有 192 个计时请求，共 1,728 个，全部成功。测试读取 worker 的实际裁剪计数器。原生组累计跳过 0 行。联合组中，2048 输入、并发 1 的累计裁剪 forward 为 216，跳过 442,152 行。4096 输入、并发 4 的累计裁剪 forward 为 432，跳过 884,304 行。计数器包含官方 benchmark 的探活推理与预热。TTFT 只使用正式计时请求。

## 40 层与端到端收益

模型配置包含 30 层 linear attention 和 10 层 full attention，最后一层为 full attention。若 40 层成本相同，且整个 prefill 只含这 40 层的计算，完整消去一层对应 2.5% 耗时。真实请求中，最后一层仍需生成全部 KV、处理选中位置并输出 logits。端到端还包含驱动、调度、采样和传输。普通 decode 中每条活跃请求的当前 token 都需要计算。

先前单卡独立 Nsight 测量中，2048 行进、1 行输出时，原生末层 GPU 工作量（各 kernel 等耗时之和）为 2.321 ms，联合裁剪为 0.259 ms，减少 88.82%。同一区间记录的 GPU 活动次数反而由 23 增至 26。这里省下的是大矩阵中的绝大多数行。这个 eager profile 与 Graph HTTP 属于不同测量。[末层 profile](../../tail-profile.csv)

## 已接入的范围

| 部分 | 上一轮双卡 hoist 服务的实际路径 |
|---|---|
| F1、F3、C2 | 自定义 gate/up + 激活、expert/shared combine + residual + final norm、router GEMM + top-k 位于 benchmark 专用 worker。该服务使用原生 MoE。 |
| F2、C1 | 原生路径已有路由权重乘法和 softmax/top-k/归一化，原生与 hoist 共用。 |
| F4、C3 | 该服务写出完整 248,320 项 logits 并用普通采样器，未启用 F4 的打分/归约头。hoist 将 RMS 移到 residual add，再把 learned scale 和 cast 融进全词表投影。完整 RMSNorm 在投影内做的是 inline。 |
| EP=2 行裁剪 | runner 显式在 EP 开启或 DP 大于 1 时跳过裁剪，模型初始化也禁止 hoist 和行裁剪同时启用。要支持组合，末层两侧的 dispatch/combine 需要使用各 rank 选中后的行数，同时处理空闲 rank 与图回放。 |

[EP/DP 裁剪条件](../../../../vllm/v1/worker/gpu/last_layer_ffn.py) · [head 配置条件](../../../../vllm/models/qwen3_5/nvidia/model.py) · [专家通信的行数来源](../../../../vllm/distributed/device_communicators/all2all.py) · [融合原型与测量](../../fusion/README.md)

三张 GPU 的顺序依次为 native → moe → joint、moe → joint → native、joint → native → moe。复现时沿用同目录报告的 PR 环境设置，将测试入口参数设为 `pr_protocol.py short MODE OUT --ep 1`，替换 MODE 为各组模式。每个臂都重新启动服务并预热。

[各卡、各轮收益与实际跳过行数](pruning.csv) · [每轮官方输出与 worker 计数](pruning-runs.jsonl.gz)
