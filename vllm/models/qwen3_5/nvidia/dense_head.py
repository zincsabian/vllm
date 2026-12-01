# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental dense Gemma RMSNorm + vocabulary projection for A100 BF16."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _residual(
    x,
    residual,
    output,
    H: tl.constexpr,
    EPS: tl.constexpr,
    HOIST: tl.constexpr,
    X0: tl.constexpr,
    X1: tl.constexpr,
    R0: tl.constexpr,
    R1: tl.constexpr,
):
    row = tl.program_id(0)
    k = tl.arange(0, H)
    value = tl.load(x + row * X0 + k * X1).to(tl.float32)
    value += tl.load(residual + row * R0 + k * R1).to(tl.float32)
    if HOIST:
        value *= tl.rsqrt(tl.sum(value * value, 0) / H + EPS)
    tl.store(output + row * H + k, value)


def prepare(x, residual, eps, mode):
    state = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    if len(x):
        _residual[(len(x),)](
            x,
            residual,
            state,
            x.shape[1],
            eps,
            mode == "hoist",
            *x.stride(),
            *residual.stride(),
            enable_fp_fusion=False,
        )
    return state


@triton.jit
def _project(
    state,
    gamma,
    weights,
    logits,
    M,
    H: tl.constexpr,
    V: tl.constexpr,
    INLINE: tl.constexpr,
    EPS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SINGLE: tl.constexpr,
):
    # Each CTA sums the entire hidden dimension. No split-K workspace or
    # reduction kernel, and every vocabulary column is written.
    pid = tl.program_id(0)
    row_tiles = tl.cdiv(M, BM)
    rows = (pid % row_tiles) * BM + tl.arange(0, BM)
    cols = (pid // row_tiles) * BN + tl.arange(0, BN)
    if INLINE:
        all_k = tl.arange(0, H)
        if SINGLE:
            a = tl.load(state + all_k)
            inv = tl.rsqrt(tl.sum(a * a, 0) / H + EPS)
        else:
            a = tl.load(
                state + rows[:, None] * H + all_k[None, :], rows[:, None] < M, 0.0
            )
            invs = tl.rsqrt(tl.sum(a * a, 1) / H + EPS)
    if SINGLE:
        sums = tl.full((BN,), 0, tl.float32)
    else:
        acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(H // BK):
        k = start * BK + tl.arange(0, BK)
        scale = tl.load(gamma + k).to(tl.float32) + 1.0
        if SINGLE:
            x = tl.load(state + k)
            if INLINE:
                x *= inv
            x = (x * scale).to(tl.bfloat16).to(tl.float32)
            w = tl.load(
                weights + cols[:, None] * H + k[None, :], cols[:, None] < V, 0.0
            )
            sums += tl.sum(x[None, :] * w.to(tl.float32), 1)
        else:
            x = tl.load(state + rows[:, None] * H + k[None, :], rows[:, None] < M, 0.0)
            if INLINE:
                x *= invs[:, None]
            x = (x * scale[None, :]).to(tl.bfloat16)
            w = tl.load(
                weights + cols[:, None] * H + k[None, :], cols[:, None] < V, 0.0
            )
            acc = tl.dot(x, tl.trans(w), acc)
    if SINGLE:
        tl.store(logits + cols, sums, cols < V)
    else:
        tl.store(
            logits + rows[:, None] * V + cols[None, :],
            acc,
            (rows[:, None] < M) & (cols[None, :] < V),
        )


def project(state, gamma, weight, eps, mode, config):
    m, h = state.shape
    vocab = weight.shape[0]
    bm, bn, bk, warps, stages, single = config
    assert not single or m == 1
    out = torch.empty((m, vocab), dtype=weight.dtype, device=weight.device)
    if m:
        _project[(triton.cdiv(vocab, bn) * triton.cdiv(m, bm),)](
            state,
            gamma,
            weight,
            out,
            m,
            h,
            vocab,
            mode == "inline",
            eps,
            bm,
            bn,
            bk,
            single,
            num_warps=warps,
            num_stages=stages,
        )
    return out


def config_for(rows, mode):
    if rows == 1:
        return (1, 16, 256, 4, 1, True)
    if mode == "inline":
        return (16, 128, 64, 4, 3, False)
    if rows <= 16:
        return (16, 64, 128, 4, 2, False)
    if rows <= 32:
        return (32, 128, 64, 8, 3, False)
    if rows <= 128:
        return (64, 128, 64, 8, 3, False)
    return (64, 128, 32, 4, 3, False)
