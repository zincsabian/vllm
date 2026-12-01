"""Time full-vocabulary projections and compare every returned BF16 value."""

import argparse
import json
import random
from pathlib import Path
from statistics import median

import torch
from flashinfer.norm import gemma_fused_add_rmsnorm

from vllm.models.qwen3_5.nvidia.dense_head import prepare, project


def elapsed(fn, n):
    fn()
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    for _ in range(n):
        fn()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) * 1000 / n


def quality(actual, ref):
    assert actual.shape == ref.shape and actual.dtype == ref.dtype
    top = arg = unequal = nonfinite = outside = 0
    max_diff = sq = total = 0.0
    for a, b in zip(actual.split(16), ref.split(16)):
        df = (a.float() - b.float()).abs()
        unequal += torch.count_nonzero(df).item()
        nonfinite += (~torch.isfinite(df)).sum().item()
        outside += (df > 0.125 + 0.01 * b.float().abs()).sum().item()
        sq += df.square().sum().item()
        total += b.float().square().sum().item()
        max_diff = max(max_diff, df.max().item())
        arg += (a.argmax(1) != b.argmax(1)).sum().item()
        ai, bi = a.topk(20).indices, b.topk(20).indices
        top += (ai[:, :, None] == bi[:, None, :]).any(-1).sum().item()
    return dict(
        values=ref.numel(),
        unequal=unequal,
        nonfinite=nonfinite,
        outside=outside,
        max_abs=max_diff,
        relative_rms=(sq / total) ** 0.5,
        top1_diff=arg,
        top20_common=top,
        top20_total=20 * len(ref),
    )


def configs(m):
    out = [
        (16, 32, 64, 4, 2, False),
        (16, 64, 64, 4, 2, False),
        (16, 128, 64, 4, 3, False),
        (16, 128, 64, 8, 3, False),
        (16, 128, 32, 4, 3, False),
        (16, 64, 128, 4, 2, False),
        (16, 256, 32, 8, 3, False),
    ]
    if m >= 32:
        out += [
            (32, 64, 64, 4, 3, False),
            (32, 128, 32, 4, 3, False),
            (32, 128, 64, 8, 3, False),
            (64, 128, 32, 4, 3, False),
            (64, 128, 64, 8, 3, False),
            (128, 128, 32, 8, 3, False),
            (128, 128, 64, 8, 2, False),
            (64, 256, 32, 8, 3, False),
            (128, 64, 32, 4, 3, False),
        ]
    if m == 1:
        out += [
            (1, 8, 256, 4, 1, True),
            (1, 16, 256, 4, 1, True),
            (1, 32, 256, 8, 1, True),
        ]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("rows", nargs="+", type=int)
    a = p.parse_args()
    weights = torch.load(a.weights / "head.pt", map_location="cuda")
    gamma = torch.load(a.weights / "gamma.pt", map_location="cuda")
    xs, rs = torch.load(a.weights / "inputs.pt", map_location="cuda")
    a.out.mkdir(exist_ok=True, parents=True)
    for m in a.rows:
        x, r = xs[:m], rs[:m]

        def inputs(x, r):
            native = x.clone()
            gemma_fused_add_rmsnorm(native, r.clone(), gamma, 1e-6)
            return native, {
                mode: prepare(x, r, 1e-6, mode) for mode in ("inline", "hoist")
            }

        native, states = inputs(x, r)
        funcs = {
            ("native", ()): lambda x=native: torch.nn.functional.linear(x, weights)
        }
        for mode, state in states.items():
            for cfg in configs(m):
                funcs[mode, cfg] = lambda z=state, md=mode, k=cfg: project(
                    z, gamma, weights, 1e-6, md, k
                )
        for fn in funcs.values():
            fn()
        timings = {k: [] for k in funcs}
        rng = random.Random(87)
        for _ in range(5):
            order = list(funcs)
            rng.shuffle(order)
            for key in order:
                timings[key].append(elapsed(funcs[key], 3))
        rows = [
            dict(mode=mode, config=cfg, us=median(v), repeats_us=v)
            for (mode, cfg), v in timings.items()
        ]
        # Validate another slice, including all vocabulary columns.
        native, states = inputs(xs[-m:], rs[-m:])
        ref = torch.nn.functional.linear(native, weights)
        for mode in states:
            best = min((r for r in rows if r["mode"] == mode), key=lambda r: r["us"])
            best["quality"] = quality(
                project(states[mode], gamma, weights, 1e-6, mode, best["config"]), ref
            )
        (a.out / f"{m}.json").write_text(json.dumps(rows, allow_nan=False))
        print(
            m,
            [
                (md, round(min(r["us"] for r in rows if r["mode"] == md)))
                for md in ("native", "inline", "hoist")
            ],
            flush=True,
        )


if __name__ == "__main__":
    with torch.inference_mode():
        main()
