# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Selected last-layer Q/gate and full KV for BF16 Qwen3.5 MoE on SM80."""

from dataclasses import replace

import torch

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.kernels.triton.fused_sigmoid_gate_mul import fused_sigmoid_gate_mul
from vllm.model_executor.layers.attention.attention import (
    get_attention_context,
    unified_kv_cache_update,
)
from vllm.model_executor.layers.fused_qk_norm_rope import fused_qk_rmsnorm_rope_gate
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
from vllm.triton_utils import tl, triton


@triton.jit
def _projection_tile(
    x,
    weight,
    indices,
    out,
    pid,
    rows: tl.constexpr,
    width: tl.constexpr,
    bm: tl.constexpr,
    bn: tl.constexpr,
    bk: tl.constexpr,
    selected: tl.constexpr,
):
    cols = pid % (width // bn) * bn + tl.arange(0, bn)
    out_rows = pid // (width // bn) * bm + tl.arange(0, bm)
    in_rows = out_rows
    if selected:
        in_rows = tl.load(indices + out_rows, out_rows < rows, other=0).to(tl.int32)
    acc = tl.full((bm, bn), 0, tl.float32)
    for block in range(2048 // bk):
        k = block * bk + tl.arange(0, bk)
        a = tl.load(
            x + in_rows[:, None] * 2048 + k[None, :],
            mask=out_rows[:, None] < rows,
            other=0,
        )
        b = tl.load(weight + k[:, None] + cols[None, :] * 2048)
        acc = tl.dot(a, b, acc)
    tl.store(
        out + out_rows[:, None] * width + cols[None, :],
        acc.to(tl.bfloat16),
        mask=out_rows[:, None] < rows,
    )


@triton.jit
def _grouped_projection(
    x,
    weight,
    indices,
    kv,
    q_gate,
    n: tl.constexpr,
    m: tl.constexpr,
    bn: tl.constexpr,
    bk: tl.constexpr,
):
    pid = tl.program_id(0)
    kv_tiles = tl.cdiv(n, 64) * (1024 // bn)
    if pid < kv_tiles:
        _projection_tile(
            x, weight + 8192 * 2048, indices, kv, pid, n, 1024, 64, bn, bk, False
        )
    else:
        _projection_tile(
            x, weight, indices, q_gate, pid - kv_tiles, m, 8192, 16, bn, bk, True
        )


@eager_break_during_capture
def _attend_selected(
    layer_name: str,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_query: torch.Tensor,
    output: torch.Tensor,
) -> None:
    # Metadata and block tables belong to the current replay, not the capture.
    metadata, layer, cache, _ = get_attention_context(layer_name)
    if metadata is None:
        output.zero_()
        return
    m = q.shape[0]
    # The pruning runner supplies one final scheduled row per request. Its
    # visible KV length includes the cached prefix and the entire current chunk.
    selected = replace(
        metadata,
        num_actual_tokens=m,
        max_query_len=1,
        query_start_loc=cu_query,
        seq_lens=metadata.seq_lens[:m],
        block_table=metadata.block_table[:m],
        scheduler_metadata=None,
    )
    layer.impl.forward(layer, q, k, v, cache, selected, output=output)


def selected_attention(
    attn: Qwen3NextAttention,
    x: torch.Tensor,
    positions: torch.Tensor,
    indices: torch.Tensor,
    cu_query: torch.Tensor,
) -> torch.Tensor:
    n, m = x.shape[0], indices.numel()
    kv = x.new_empty((n, 1024))
    q_gate = x.new_empty((m, 8192))
    bn, bk = (128, 32) if n >= 2048 else (64, 64)
    tiles = triton.cdiv(n, 64) * (1024 // bn) + triton.cdiv(m, 16) * (8192 // bn)
    _grouped_projection[(tiles,)](
        x,
        attn.qkv_proj.weight,
        indices,
        kv,
        q_gate,
        n,
        m,
        bn,
        bk,
        num_warps=4,
        num_stages=3,
    )
    k, v = kv.chunk(2, dim=-1)
    section = getattr(attn.rotary_emb, "mrope_section", None)
    if positions.ndim == 2 and not section:
        positions = positions[0]
    q, k, gate = fused_qk_rmsnorm_rope_gate(
        q_gate,
        k,
        attn.q_norm.weight,
        attn.k_norm.weight,
        attn.rotary_emb.cos_sin_cache,
        positions,
        attn.q_norm.variance_epsilon,
        attn.num_heads,
        attn.num_kv_heads,
        attn.head_dim,
        attn.rotary_emb.rotary_dim,
        mrope_section=section if positions.ndim == 2 else None,
        norm_beta=1.0,
        selected_q_rows=indices,
    )
    q = q.view(m, attn.num_heads, attn.head_dim)
    k = k.view(n, attn.num_kv_heads, attn.head_dim)
    v = v.view(n, attn.num_kv_heads, attn.head_dim)
    unified_kv_cache_update(k, v, attn.attn.layer_name)
    output = torch.empty_like(q)
    _attend_selected(attn.attn.layer_name, q, k, v, cu_query[: m + 1], output)
    return attn.o_proj(fused_sigmoid_gate_mul(output.view(m, -1), gate))[0]
