# Last-layer FFN row pruning

`VLLM_ENABLE_LAST_LAYER_FFN_PRUNING=1` skips unused final-layer FFN rows during
prefill for native dense Qwen3, native Qwen3.5 MoE on NVIDIA GPUs, and eligible
dense Transformers-backend causal models. The shared causal mixin identifies a
fused token-wise GLU FFN in the last decoder block; no model-name allowlist is
used. Unrecognized layouts retain
the original path. Llama uses the Transformers backend (`--model-impl transformers`). It is
disabled by default. Attention and KV writes stay intact, weights do not change,
and the required token outputs stay mathematically equivalent. BF16 GEMM rounding
can still differ.

The original path remains for quantization, multimodal inputs, speculative
decoding, prompt logprobs, pooling, KV transfer, data/context parallelism,
microbatching, full CUDA graphs, and torch compilation. Prefill batches are
limited to 16 requests. LoRA, cached prefixes, chunked prefill, and TP/PP stay
supported; pipeline parallelism prunes only on the last stage.

Native Qwen3.5 MoE supports BF16 text generation with expert parallelism and
LoRA disabled. Use `--language-model-only` with conditional-generation
checkpoints. The final decoder layer gathers hidden and residual rows after the
attention cache update. Its router, shared expert, and routed experts process
the selected rows. The model restores the packed layout after the final norm.

Breakable graphs are keyed by the selected row count. For native Qwen3.5 MoE,
startup captures eligible combinations of prefill token count and 1, 2, 4, 8,
or 16 output rows on dummy data. A matching graph reads the current packed
indices from a persistent device buffer. Other output counts use the original
prefill graph. Dense models use the existing side-stream capture path.

For the NVIDIA Qwen3.5-35B-A3B BF16 text model, additionally setting
`VLLM_ENABLE_LAST_LAYER_QKV_PRUNING=1` enables experimental last-layer attention
pruning on SM80 with TP1 and FlashAttention 2. A grouped projection computes
K/V for every packed input row and Q/gate for the selected rows. Each query
uses its original RoPE position and reads the full visible KV prefix for its
request. Output projection, residual selection and MoE use the same selected
rows. This path uses the existing FFN pruning eligibility and graph variants.
The changed GEMM and attention reduction order can affect BF16 values and
greedy generation at small logit margins.

## Full-vocabulary output head experiment

On the A100 BF16 Qwen3.5-35B-A3B text generation path, set
`--additional-config '{"qwen35_dense_head":"inline"}'` to compute final Gemma
RMSNorm and the full LM head in a single projection kernel after the FP32
residual add. The `hoist` setting computes the row RMS scaling with the
residual add and fuses the learned scale and BF16 conversion with the full
projection. Omit this additional configuration to use the native head.

Both variants produce a contiguous BF16 matrix with 248,320 columns for the
standard vLLM sampler and prompt logprobs worker. The internal model-to-head
state is FP32. These options target unquantized single-GPU generation without
row pruning, LoRA, KV transfer or speculative decoding. Start with both
last-layer pruning switches disabled. See the [benchmark and sampling
results](https://github.com/zincsabian/vllm/tree/codex/qwen35-tail-fusion-bench/benchmarks/last_layer_qkv_moe/dense_head)
for the tested CLI settings, workloads, accuracy and latency.
