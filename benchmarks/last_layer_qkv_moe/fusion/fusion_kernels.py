"""Experimental TP1 BF16 kernels for the 2048-wide Qwen3.5-35B-A3B tail."""

import torch
import triton
import triton.language as tl


@triton.jit
def _gate_up(
    x,
    w,
    ids,
    out,
    H: tl.constexpr,
    INTERMEDIATE: tl.constexpr,
    TOP: tl.constexpr,
    B: tl.constexpr,
    K: tl.constexpr,
):
    route = tl.program_id(0)
    expert = tl.load(ids + route).to(tl.int64)
    cols = tl.program_id(1) * B + tl.arange(0, B)
    offs = tl.arange(0, K)
    gate = tl.full((B,), 0, tl.float32)
    up = tl.full((B,), 0, tl.float32)
    for start in range(H // K):
        k = start * K + offs
        a = tl.load(x + route // TOP * H + k).to(tl.float32)
        p = w + expert * (2 * INTERMEDIATE * H) + cols[:, None] * H + k[None, :]
        gate += tl.sum(tl.load(p).to(tl.float32) * a[None, :], 1)
        up += tl.sum(tl.load(p + INTERMEDIATE * H).to(tl.float32) * a[None, :], 1)
    gate = gate.to(tl.bfloat16).to(tl.float32)
    up = up.to(tl.bfloat16).to(tl.float32)
    result = (gate * tl.sigmoid(gate)) * up
    tl.store(out + route * INTERMEDIATE + cols, result)


def gate_up(x, w, ids):
    out = x.new_empty((ids.numel(), 512))
    _gate_up[(ids.numel(), 512 // 8)](x, w, ids, out, 2048, 512, 8, 8, 256)
    return out


@triton.jit
def _router(x, w, weights, ids, H: tl.constexpr, E: tl.constexpr, TOP: tl.constexpr):
    row = tl.program_id(0)
    experts = tl.arange(0, E)
    k = tl.arange(0, 32)
    acc = tl.full((E,), 0, tl.float32)
    for start in range(H // 32):
        cols = start * 32 + k
        a = tl.load(x + row * H + cols).to(tl.float32)
        b = tl.load(w + experts[:, None] * H + cols[None, :]).to(tl.float32)
        acc += tl.sum(b * a[None, :], 1)
    scores = acc.to(tl.bfloat16).to(tl.float32)
    probs = tl.exp(scores - tl.max(scores, 0))
    probs = probs / tl.sum(probs, 0)
    ranked = probs
    total = 0.0
    # Capture warmups may contain NaNs. Keep the fallback expert ID in bounds.
    for i in tl.static_range(TOP):
        value = tl.max(ranked, 0)
        idx = tl.min(tl.where(ranked == value, experts, E - 1), 0)
        tl.store(ids + row * TOP + i, idx)
        ranked = tl.where(experts == idx, -float("inf"), ranked)
        total += value
    ranked = probs
    for i in tl.static_range(TOP):
        value = tl.max(ranked, 0)
        idx = tl.min(tl.where(ranked == value, experts, E - 1), 0)
        tl.store(weights + row * TOP + i, value / total)
        ranked = tl.where(experts == idx, -float("inf"), ranked)


def router(x, w):
    weights = x.new_empty((len(x), 8), dtype=torch.float32)
    ids = torch.empty_like(weights, dtype=torch.int32)
    _router[(len(x),)](x, w, weights, ids, 2048, 256, 8, num_warps=8)
    return weights, ids


@triton.jit
def _combine(
    routes, shared, gate, residual, norm, out, H: tl.constexpr, TOP: tl.constexpr
):
    row = tl.program_id(0)
    h = tl.arange(0, H)
    acc = tl.full((H,), 0, tl.float32)
    for i in tl.static_range(TOP):
        acc += tl.load(routes + (row * TOP + i) * H + h).to(tl.float32)
    scale = (
        tl.sigmoid(tl.load(gate + row).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    )
    shared_out = (tl.load(shared + row * H + h).to(tl.float32) * scale).to(tl.bfloat16)
    moe = (acc.to(tl.bfloat16).to(tl.float32) + shared_out.to(tl.float32)).to(
        tl.bfloat16
    )
    a = moe.to(tl.float32) + tl.load(residual + row * H + h).to(tl.float32)
    inv = tl.rsqrt(tl.sum(a * a, 0) / H + 1.0e-6)
    gamma = tl.load(norm + h).to(tl.float32) + 1.0
    tl.store(out + row * H + h, (a * inv) * gamma)


def combine(routes, shared, gate, residual, norm):
    out = torch.empty_like(residual)
    # Preserve the BF16 rounding between the gated shared multiply and the add.
    _combine[(len(out),)](
        routes,
        shared,
        gate,
        residual,
        norm,
        out,
        2048,
        8,
        num_warps=8,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _head(
    x,
    residual,
    gamma,
    weight,
    dense,
    maxima,
    ids,
    sums,
    ties,
    selected,
    selected_stride,
    gathered,
    M: tl.constexpr,
    H: tl.constexpr,
    V: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    NORM: tl.constexpr,
    STATS: tl.constexpr,
    SCORE: tl.constexpr,
):
    tile = tl.program_id(0)
    rows = tl.arange(0, 16)
    vs = tile * BN + tl.arange(0, BN)
    if NORM:
        hs = tl.arange(0, H)
        all_offsets = rows[:, None] * H + hs[None, :]
        full_x = tl.load(x + all_offsets, rows[:, None] < M, 0).to(tl.float32)
        full_x += tl.load(residual + all_offsets, rows[:, None] < M, 0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(full_x * full_x, 1) / H + 1.0e-6)
    acc = tl.full((16, BN), 0, tl.float32)
    for start in range(H // BK):
        k = start * BK + tl.arange(0, BK)
        p = rows[:, None] * H + k[None, :]
        a = tl.load(x + p, rows[:, None] < M, 0)
        if NORM:
            g = tl.load(gamma + k).to(tl.float32) + 1.0
            a = a.to(tl.float32) + tl.load(residual + p, rows[:, None] < M, 0).to(
                tl.float32
            )
            a = ((a * inv[:, None]) * g[None, :]).to(tl.bfloat16)
        b = tl.load(weight + vs[None, :] * H + k[:, None], vs[None, :] < V, 0)
        acc = tl.dot(a, b, acc)
    logits = acc.to(tl.bfloat16)
    if not STATS:
        tl.store(
            dense + rows[:, None] * V + vs[None, :],
            logits,
            (rows[:, None] < M) & (vs[None, :] < V),
        )
    else:
        values = tl.where(vs[None, :] < V, logits.to(tl.float32), -float("inf"))
        mx = tl.max(values, 1)
        arg = tl.min(tl.where(values == mx[:, None], vs[None, :], V), 1)
        addr = rows * tl.cdiv(V, BN) + tile
        tl.store(maxima + addr, mx, rows < M)
        tl.store(ids + addr, arg, rows < M)
        if SCORE:
            tl.store(sums + addr, tl.sum(tl.exp(values - mx[:, None]), 1), rows < M)
            tl.store(
                ties + addr, tl.sum((values == mx[:, None]).to(tl.int32), 1), rows < M
            )
            for i in tl.static_range(2):
                target = tl.load(selected + rows * selected_stride + i, rows < M, 0)
                val = tl.sum(tl.where(vs[None, :] == target[:, None], values, 0.0), 1)
                tl.store(
                    gathered + rows * 2 + i, val, (rows < M) & (target // BN == tile)
                )


@triton.jit
def _merge(
    maxima,
    ids,
    sums,
    ties,
    gathered,
    best,
    lp,
    ranks,
    T: tl.constexpr,
    B: tl.constexpr,
    SCORE: tl.constexpr,
):
    row = tl.program_id(0)
    i = tl.arange(0, B)
    v = tl.load(maxima + row * T + i, i < T, -float("inf"))
    mx = tl.max(v, 0)
    idx = tl.load(ids + row * T + i, i < T, 2147483647)
    tl.store(best + row, tl.min(tl.where(v == mx, idx, 2147483647), 0))
    if SCORE:
        s = tl.load(sums + row * T + i, i < T, 0.0)
        log_partition = tl.log(tl.sum(s * tl.exp(v - mx), 0))
        n = tl.load(ties + row * T + i, i < T, 0)
        tl.store(ranks + row, tl.sum(tl.where(v == mx, n, 0), 0))
        tl.store(lp + row * 3, -log_partition)
        for j in tl.static_range(2):
            tl.store(
                lp + row * 3 + j + 1,
                (tl.load(gathered + row * 2 + j) - mx) - log_partition,
            )


def full_head(x, residual, gamma, weight, *, norm, stats, selected=None):
    m = len(x)
    v, h = weight.shape
    bn = 64
    nt = triton.cdiv(v, bn)
    assert h == 2048 and 0 < m <= 16
    score = selected is not None
    dense = x if stats else x.new_empty((m, v))
    mx = x.new_empty((m, nt), dtype=torch.float32) if stats else x
    ids = torch.empty_like(mx, dtype=torch.int32) if stats else x
    sums = torch.empty_like(mx) if score else x
    ties = torch.empty_like(ids) if score else x
    gather = x.new_empty((m, 2), dtype=torch.float32) if score else x
    _head[(nt,)](
        x,
        residual,
        gamma,
        weight,
        dense,
        mx,
        ids,
        sums,
        ties,
        selected if score else x,
        selected.stride(0) if score else 0,
        gather,
        m,
        h,
        v,
        bn,
        64,
        norm,
        stats,
        score,
        num_warps=4,
    )
    if not stats:
        return dense
    best = x.new_empty((m,), dtype=torch.int64)
    lp = x.new_empty((m, 3), dtype=torch.float32) if score else x
    ranks = x.new_empty((m,), dtype=torch.int64) if score else best
    _merge[(m,)](
        mx,
        ids,
        sums,
        ties,
        gather,
        best,
        lp,
        ranks,
        nt,
        triton.next_power_of_2(nt),
        score,
    )
    return best, lp, ranks
