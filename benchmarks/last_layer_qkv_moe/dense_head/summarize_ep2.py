"""Rank full-vocabulary head variants using paired EP2 HTTP runs."""

import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import geometric_mean, mean

from serve_compare import cases

PAIRS = ("A", "B", "C")
MODES = ("native", "inline", "hoist")


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_worker(path, pair, mode, rank, num_cases, num_rounds):
    meta = json.loads((path / f"topology-{rank}.json").read_text())
    assert meta == dict(
        ep_rank=rank,
        ep_size=2,
        local_experts=128,
        global_experts=256,
        lm_head=[248320, 2048],
        head=mode,
    ), (path, meta)
    snapshots = (path / f"calls-{rank}.jsonl").read_text().splitlines()
    # The server drains before and after each batch, starting with a warmup round.
    assert len(snapshots) == 2 * num_cases * (1 + num_rounds), (path, rank)
    hist = Counter()
    for line in snapshots[2 * num_cases + 1 :: 2]:
        delta = json.loads(line)
        assert delta and all(s.endswith("/torch.bfloat16") for s in delta)
        hist.update(delta)
    return dict(pair=pair, **meta, timed_head_calls=hist.total(), row_counts=dict(hist))


def read_arm(path, pair, mode, schedule, archive):
    runs = defaultdict(dict)
    for f in sorted(path.glob("*.json")):
        if f.name.startswith("topology-"):
            continue
        r = json.loads(f.read_text())
        case = tuple(r["case"])
        rep = r["rep"]
        assert r["variant"] == mode and r["rows"] and rep not in runs[case]
        runs[case][rep] = r
        print(json.dumps(dict(pair=pair, **r), separators=(",", ":")), file=archive)
    assert set(runs) == set(schedule), path
    num_rounds = len(runs[schedule[0]])
    assert all(set(rounds) == set(range(num_rounds)) for rounds in runs.values())
    workers = [
        read_worker(path, pair, mode, rank, len(schedule), num_rounds)
        for rank in range(2)
    ]
    return runs, workers


def compare_case(case, mode, runs):
    sampler, n, concurrency, output = case
    # Compare against the same ordinal synthetic prompt, even for seeded sampling.
    native_ids = defaultdict(set)
    for pair in PAIRS:
        for r in runs[pair, "native"][case].values():
            for i, row in enumerate(r["rows"]):
                native_ids[i].add(tuple(row["ids"]))

    times = []
    first = []
    native_times = []
    pair_ratios = {}
    wall = 0.0
    seq_matches = stable_matches = stable_tests = rank_matches = rank_tests = 0
    for pair in PAIRS:
        arm = runs[pair, mode][case]
        ref = runs[pair, "native"][case]
        assert arm.keys() == ref.keys()
        observed = []
        baseline = []
        for rep, trial in arm.items():
            wall += trial["wall"]
            for i, (x, y) in enumerate(
                zip(trial["rows"], ref[rep]["rows"], strict=True)
            ):
                assert len(x["ids"]) == len(y["ids"]) == output
                observed.append(x["e2e_ms"])
                baseline.append(y["e2e_ms"])
                if x["ttft_ms"] is not None:
                    first.append(x["ttft_ms"])
                match = x["ids"] == y["ids"]
                seq_matches += match
                if len(native_ids[i]) == 1:
                    stable_tests += 1
                    stable_matches += match
                if sampler == "prompt20":
                    rank_tests += 1
                    rank_matches += x["prompt_ranks"] == y["prompt_ranks"]
        pair_ratios[pair] = sum(observed) / sum(baseline)
        times.extend(observed)
        native_times.extend(baseline)
    times.sort()
    row = dict(
        sampler=sampler,
        input=n,
        concurrency=concurrency,
        output=output,
        variant=mode,
        requests=len(times),
        native_mean_ms=mean(native_times),
        mean_e2e_ms=mean(times),
        mean_ttft_ms=mean(first) if first else "",
        p95_e2e_ms=times[math.ceil(0.95 * len(times)) - 1],
        output_tokens_s=len(times) * output / wall,
        saved_pct=100 * (1 - geometric_mean(pair_ratios.values())),
        pair_saved_pct=[100 * (1 - v) for v in pair_ratios.values()],
        seq_match=seq_matches,
        stable_ref_match=stable_matches,
        stable_ref_tests=stable_tests,
        prompt_rank_set_match=rank_matches,
        prompt_rank_set_tests=rank_tests,
    )
    return row, pair_ratios


def main():
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    schedule = cases("ep2")
    runs = {}
    ranks = []
    with gzip.open(a.output / "rounds.jsonl.gz", "wt") as fd:
        for pair in PAIRS:
            for mode in MODES:
                arm, workers = read_arm(a.raw / pair / mode, pair, mode, schedule, fd)
                runs[pair, mode] = arm
                ranks.extend(workers)
    (a.output / "ranks.json").write_text(json.dumps(ranks, indent=2) + "\n")
    workloads = []
    ranking = []
    for mode in MODES:
        generation_ratios = defaultdict(list)
        for case in schedule:
            workload, ratios = compare_case(case, mode, runs)
            workloads.append(workload)
            if case[0] != "prompt20":
                for pair, ratio in ratios.items():
                    generation_ratios[pair].append(ratio)
        by_pair = [geometric_mean(generation_ratios[p]) for p in PAIRS]
        ratio = geometric_mean(by_pair)
        ranking.append(
            dict(
                variant=mode,
                latency_index=ratio * 100,
                latency_saved_pct=(1 - ratio) * 100,
                speedup=1 / ratio,
                pair_saved_pct=[100 * (1 - x) for x in by_pair],
            )
        )
    write_csv(a.output / "workloads.csv", workloads)
    write_csv(
        a.output / "ranking.csv", sorted(ranking, key=lambda x: x["latency_index"])
    )


if __name__ == "__main__":
    main()
