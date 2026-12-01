"""Replay each feasible tail combination on identical real prefill rows."""

import argparse
import itertools
import json
import random
from pathlib import Path
from statistics import median

import torch
from vllm.config import VllmConfig, set_current_vllm_config

from fusion_tail import get_routes, normalized, output, run, tail


def error(x, y):
    x, y = x.float(), y.float()
    d = (x - y).abs()
    return {
        "max_abs": d.max().item(),
        "rel_rms": (d.square().sum() / y.square().sum().clamp_min(1e-20)).sqrt().item(),
        "nonfinite": int((~d.isfinite()).sum()),
        "outside": int((d > 0.125 + 0.01 * y.abs()).sum()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--shapes", nargs="+", required=True)
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--iterations", type=int, default=8)
    a = p.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    w = {
        k: torch.load(a.weights / (k + ".pt"), map_location="cuda")
        for k in (
            "up",
            "down",
            "router",
            "shared_up",
            "shared_down",
            "shared_gate",
            "norm",
            "head",
        )
    }
    variants = [
        tuple(v for v in (f1, c2, norm, f4) if v)
        for f1, c2, norm, f4 in itertools.product(
            ("", "F1"), ("", "C2"), ("", "F3", "C3"), ("", "F4")
        )
    ]
    with torch.inference_mode(), set_current_vllm_config(VllmConfig()):
        for shape in a.shapes:
            sample = torch.load(
                a.weights / ("rows-" + shape + ".pt"), map_location="cuda"
            )
            x, res = sample["x"], sample["residual"]
            assert len(x) == int(shape.split("-")[-1])
            weights0, id0 = get_routes(x, w["router"], ())
            weights1, id1 = get_routes(x, w["router"], ("C2",))
            aligned = normalized(tail(x, res, w, ()), res.clone(), w["norm"])
            diag = {
                "native_norm": error(aligned, sample["normed"]),
                "router_weights": error(weights1, weights0),
                "router_id_mismatches": int((id0 != id1).sum()),
                "router_ids": id0.numel(),
            }
            for score in (False, True):
                selected = (
                    (
                        torch.arange(len(x), device="cuda")[:, None]
                        + torch.tensor([101, 202], device="cuda")
                    )
                    if score
                    else None
                )
                stock = output(sample["normed"], res, w, ("F3",), selected)
                graphs = {}
                rows = []
                for flags in variants:
                    label = "+".join(flags) or "control"
                    for _ in range(2):
                        actual = run(sample, w, flags, selected)
                    torch.cuda.synchronize()
                    row = {
                        "shape": shape,
                        "mode": "selected-logprob" if score else "greedy",
                        "variant": label,
                        "argmax_diff": int((actual[0] != stock[0]).sum()),
                        "rows": len(x),
                        "diagnostic": diag,
                    }
                    if score:
                        row["logprobs"] = error(actual[1], stock[1])
                        row["rank_diff"] = int((actual[2] != stock[2]).sum())
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        out = run(sample, w, flags, selected)
                    graphs[label] = (g, out)
                    row["repeat_us"] = []
                    rows.append(row)
                randomizer = random.Random(123)
                for _ in range(a.rounds):
                    order = list(range(len(rows)))
                    randomizer.shuffle(order)
                    for i in order:
                        row = rows[i]
                        g = graphs[row["variant"]][0]
                        g.replay()
                        t0, t1 = (
                            torch.cuda.Event(enable_timing=True) for _ in range(2)
                        )
                        t0.record()
                        for _ in range(a.iterations):
                            g.replay()
                        t1.record()
                        t1.synchronize()
                        row["repeat_us"].append(
                            t0.elapsed_time(t1) * 1000 / a.iterations
                        )
                for row in rows:
                    row["median_us"] = median(row["repeat_us"])
                (
                    a.output / (shape + ("-score" if score else "-greedy") + ".json")
                ).write_text(json.dumps(rows))
                print(shape, score, len(rows), diag, flush=True)
                del graphs, g, out
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
