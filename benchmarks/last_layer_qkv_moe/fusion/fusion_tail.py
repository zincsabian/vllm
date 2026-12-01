"""A matched tail harness. F2 and C1 are present in the reference path."""

from functools import lru_cache

import torch
import torch.nn.functional as F
import triton.language as tl
from flashinfer.norm import gemma_fused_add_rmsnorm
from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.fused_moe import (
    _prepare_expert_assignment,
    invoke_fused_moe_triton_kernel,
    try_get_optimal_moe_config,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk
from vllm.v1.worker.gpu.sample.logprob import _ranks_kernel, compute_token_logprobs

import fusion_kernels as kernels


@lru_cache
def config(m):
    return try_get_optimal_moe_config((256, 1024, 2048), (256, 2048, 512), 8, None, m)


def get_routes(x, w, flags):
    if "C2" in flags:
        return kernels.router(x, w)
    weights, ids, _ = fused_topk(x, F.linear(x, w), 8, True)
    return weights, ids


def tail(x, res, w, flags):
    m = len(x)
    route, ids = get_routes(x, w["router"], flags)
    cfg = config(m)
    sorted_ids, expert, padded = _prepare_expert_assignment(ids, cfg, m, 8, 256, None)
    if "F1" in flags:
        act = kernels.gate_up(x, w["up"], ids)
    else:
        gu = x.new_empty((m, 8, 1024))
        invoke_fused_moe_triton_kernel(
            x,
            w["up"],
            gu,
            None,
            None,
            None,
            sorted_ids,
            expert,
            padded,
            False,
            8,
            cfg,
            tl.bfloat16,
            False,
            False,
            False,
            False,
            False,
        )
        act = x.new_empty((m * 8, 512))
        torch.ops._C.silu_and_mul(act, gu.view(-1, 1024))
    routes = x.new_empty((m, 8, 2048))
    invoke_fused_moe_triton_kernel(
        act,
        w["down"],
        routes,
        None,
        None,
        route,
        sorted_ids,
        expert,
        padded,
        True,
        1,
        cfg,
        tl.bfloat16,
        False,
        False,
        False,
        False,
        False,
    )
    gu = F.linear(x, w["shared_up"])
    act = x.new_empty((m, 512))
    torch.ops._C.silu_and_mul(act, gu)
    shared = F.linear(act, w["shared_down"])
    gate = F.linear(x, w["shared_gate"])
    if "F3" in flags:
        return kernels.combine(routes, shared, gate, res, w["norm"])
    routed = torch.empty_like(x)
    ops.moe_sum(routes, routed)
    return routed + shared * torch.sigmoid(gate)


def normalized(moe, res, norm):
    gemma_fused_add_rmsnorm(moe, res, norm, 1.0e-6)
    return moe


def output(x, res, w, flags, selected=None):
    if "F3" not in flags and "C3" not in flags:
        x = normalized(x, res, w["norm"])
    if "F4" in flags or "C3" in flags:
        result = kernels.full_head(
            x,
            res,
            w["norm"],
            w["head"],
            norm="C3" in flags,
            stats="F4" in flags,
            selected=selected if "F4" in flags else None,
        )
        if "F4" in flags:
            return result
        logits = result
    else:
        logits = F.linear(x, w["head"])
    best = logits.argmax(-1)
    if selected is None:
        return best, None, None
    target = torch.cat((best[:, None], selected), 1)
    lp = compute_token_logprobs(logits, target)
    ranks = torch.empty_like(best)
    _ranks_kernel[(len(best),)](
        ranks, logits, logits.stride(0), best, logits.shape[1], BLOCK_SIZE=8192
    )
    return best, lp, ranks


def run(sample, w, flags, selected):
    # FlashInfer updates the residual. Give every timed variant the same copy.
    x, res = sample["x"], sample["residual"].clone()
    return output(tail(x, res, w, flags), res, w, flags, selected)
