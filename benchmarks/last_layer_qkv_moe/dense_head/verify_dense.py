"""Matched residual + final norm + complete dense GEMM on captured model inputs."""

import argparse
import json
import random
from pathlib import Path
from statistics import median

import torch
from flashinfer.norm import gemma_fused_add_rmsnorm
from tune import quality

from vllm.models.qwen3_5.nvidia import dense_head


def main():
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    gamma = torch.load(a.weights / "gamma.pt", map_location="cuda")
    weight = torch.load(a.weights / "head.pt", map_location="cuda")
    all_x, all_res = torch.load(a.weights / "inputs.pt", map_location="cuda")
    result = []
    for m in (1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512, 1024):
        if m > len(all_x):
            x = all_x.repeat(2, 1)
            res = all_res.repeat(2, 1)
        else:
            x = all_x[-m:]
            res = all_res[-m:]

        def go(mode, x=x, res=res, m=m):
            # Native add+norm mutates its inputs. Charge each arm for the same copies.
            z, r = x.clone(), res.clone()
            if mode == "native":
                gemma_fused_add_rmsnorm(z, r, gamma, 1e-6)
                return torch.nn.functional.linear(z, weight)
            st = dense_head.prepare(z, r, 1e-6, mode)
            return dense_head.project(
                st, gamma, weight, 1e-6, mode, dense_head.config_for(m, mode)
            )

        native = go("native")
        graphs = {}
        times = {}
        errors = {}
        for mode in ("native", "inline", "hoist"):
            z = go(mode)
            errors[mode] = quality(z, native) if mode != "native" else {}
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                z = go(mode)
            graphs[mode] = (graph, z)
            times[mode] = []
        rng = random.Random(361)
        for _ in range(7):
            order = list(graphs)
            rng.shuffle(order)
            for mode in order:
                g = graphs[mode][0]
                g.replay()
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                for _ in range(5):
                    g.replay()
                end.record()
                end.synchronize()
                times[mode].append(start.elapsed_time(end) * 200)
        for mode in times:
            result.append(
                dict(
                    rows=m,
                    mode=mode,
                    median_us=median(times[mode]),
                    repeat_us=times[mode],
                    quality=errors[mode],
                )
            )
        print(m, [round(median(t)) for t in times.values()], flush=True)
        del graphs, graph, z, g, native
        torch.cuda.empty_cache()
    a.out.write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
