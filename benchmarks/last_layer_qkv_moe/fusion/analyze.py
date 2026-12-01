"""Flatten raw measurements and compute same-card reference comparisons."""

import argparse
import csv
import gzip
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def dump_csv(path, rows):
    with path.open("w", newline="") as fd:
        writer = csv.DictWriter(fd, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def percentile(values, p):
    ordered = sorted(values)
    position = (len(ordered) - 1) * p
    lower = math.floor(position)
    return ordered[lower] + (ordered[math.ceil(position)] - ordered[lower]) * (
        position - lower
    )


def archive(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def tails(raw, dest):
    records = [
        row for f in sorted(raw.glob("*.json")) for row in json.loads(f.read_text())
    ]
    assert len(records) == 9 * 2 * 24
    archive(dest / "tail-runs.jsonl.gz", records)
    controls = {
        (r["shape"], r["mode"]): r["median_us"]
        for r in records
        if r["variant"] == "control"
    }
    out = []
    for r in records:
        n, m = map(int, r["shape"].split("-"))
        ref = controls[r["shape"], r["mode"]]
        lp = r.get("logprobs", {})
        diag = r["diagnostic"]
        out.append(
            dict(
                scheduled_tokens=n,
                selected_rows=m,
                mode=r["mode"],
                variant=r["variant"],
                median_us=r["median_us"],
                control_us=ref,
                time_saved_pct=100 * (1 - r["median_us"] / ref),
                min_repeat_us=min(r["repeat_us"]),
                max_repeat_us=max(r["repeat_us"]),
                top1_diff=r["argmax_diff"],
                rank_diff=r.get("rank_diff", ""),
                max_abs_lp=lp.get("max_abs", ""),
                nonfinite_lp=lp.get("nonfinite", ""),
                native_norm_max_abs=diag["native_norm"]["max_abs"],
                router_id_diff=diag["router_id_mismatches"],
                router_weight_max_abs=diag["router_weights"]["max_abs"],
            )
        )
    dump_csv(dest / "tail.csv", out)


def service(raw, dest):
    records = []
    for f in sorted(raw.glob("gpu*/*/*/*.json")):
        r = json.loads(f.read_text())
        r["gpu"] = f.relative_to(raw).parts[0]
        records.append(r)
    assert records
    archive(dest / "http-runs.jsonl.gz", records)
    groups = defaultdict(list)
    consensus = defaultdict(set)
    for r in records:
        groups[
            r["gpu"],
            r["mode"],
            r["variant"],
            r["f4"],
            r["score"],
            r["length"],
            r["concurrency"],
        ].append(r)
        if r["variant"] == "stock" and not r["f4"]:
            for i, req in enumerate(r["requests"]):
                consensus[r["mode"], r["score"], r["length"], r["concurrency"], i].add(
                    req[1]
                )
    out = []
    for key, rr in sorted(groups.items()):
        gpu, mode, variant, f4, score, length, conc = key
        refs = groups[gpu, mode, "stock", False, score, length, conc]
        rr.sort(key=lambda r: r["rep"])
        refs.sort(key=lambda r: r["rep"])
        assert len(rr) == len(refs) == 3
        median_means = lambda runs: median(
            mean(x[0] for x in r["requests"]) for r in runs
        )
        ref_ms, ms = median_means(refs), median_means(rr)
        elapsed = [v[0] for r in rr for v in r["requests"]]
        paired, stable, tested, unstable = 0, 0, 0, 0
        max_lp, eligible, used, batches, caps, replays = 0, 0, 0, 0, 0, 0
        for r, ref in zip(rr, refs, strict=True):
            assert r["rep"] == ref["rep"] and len(r["requests"]) == len(ref["requests"])
            for i, (v, w) in enumerate(
                zip(r["requests"], ref["requests"], strict=True)
            ):
                paired += v[1] != w[1]
                ids = consensus[mode, score, length, conc, i]
                if len(ids) == 1:
                    tested += 1
                    stable += v[1] not in ids
                else:
                    unstable += 1
                if score:
                    assert len(v) == len(w) == 4 and all(
                        math.isfinite(x) for x in v[2:] + w[2:]
                    )
                    max_lp = max(
                        max_lp, *(abs(a - b) for a, b in zip(v[2:], w[2:], strict=True))
                    )
            x, y = r["hits"]
            eligible += x
            used += y
            counters = r["counters"]
            batches += sum(counters["batches"].values())
            caps += counters["graph"].get("_capture", 0)
            replays += counters["graph"].get("_replay", 0)
        wins = sum(
            mean(v[0] for v in r["requests"]) < mean(v[0] for v in t["requests"])
            for r, t in zip(rr, refs)
        )
        assert not caps and (not f4 or used == eligible)
        out.append(
            dict(
                gpu=gpu,
                mode=mode,
                variant=variant,
                f4=int(f4),
                score=int(score),
                length=length,
                concurrency=conc,
                requests=len(elapsed),
                baseline_mean_ttft_ms=ref_ms,
                mean_ttft_ms=ms,
                time_saved_pct=(1 - ms / ref_ms) * 100,
                p50_ms=median(elapsed),
                p95_ms=percentile(elapsed, 0.95),
                p99_ms=percentile(elapsed, 0.99),
                median_requests_per_s=median(
                    len(r["requests"]) / r["wall_s"] for r in rr
                ),
                median_prompt_tokens_per_s=median(
                    length * len(r["requests"]) / r["wall_s"] for r in rr
                ),
                faster_rounds=wins,
                pair_top1_diff=paired,
                stable_top1_diff=stable,
                stable_tests=tested,
                unstable_native_tests=unstable,
                max_abs_requested_lp=max_lp if score else "",
                batches=batches,
                eligible_sample_batches=eligible,
                f4_sample_batches=used,
                graph_replays=replays,
                graph_captures=caps,
            )
        )
    dump_csv(dest / "http.csv", out)


def paired_f4(raw, dest):
    records = [
        json.loads(f.read_text()) for f in sorted(raw.glob("gpu*/*/stock/*.json"))
    ]
    archive(dest / "paired-runs.jsonl.gz", records)
    groups = defaultdict(dict)
    for row in records:
        assert row["hits"][0] > 0 and not row["counters"]["graph"].get("_capture", 0)
        assert row["hits"][1] == (row["hits"][0] if row["f4"] else 0)
        key = row["length"], row["concurrency"], row["score"]
        groups[key][row["rep"], row["f4"]] = row
    out = []
    rng = random.Random(714)
    for (length, concurrency, score), table in sorted(groups.items()):
        rounds = sorted({rep for rep, _ in table})
        assert len(rounds) == 12
        timings = []
        id_diff = 0
        max_lp = 0
        for rep in rounds:
            off, on = (table[rep, flag]["requests"] for flag in (False, True))
            timings.append((mean(v[0] for v in off), mean(v[0] for v in on)))
            for a, b in zip(off, on, strict=True):
                id_diff += a[1] != b[1]
                if score:
                    max_lp = max(max_lp, abs(a[2] - b[2]), abs(a[3] - b[3]))

        def savings(blocks):
            return 100 * (
                1 - sum(on for _, on in blocks) / sum(off for off, _ in blocks)
            )

        boot = [savings(rng.choices(timings, k=len(timings))) for _ in range(20000)]
        out.append(
            dict(
                length=length,
                concurrency=concurrency,
                score=int(score),
                paired_rounds=len(rounds),
                requests_per_arm=sum(
                    len(table[rep, False]["requests"]) for rep in rounds
                ),
                off_ms=mean(off for off, _ in timings),
                on_ms=mean(on for _, on in timings),
                saved_pct=savings(timings),
                low95_pct=percentile(boot, 0.025),
                high95_pct=percentile(boot, 0.975),
                faster_rounds=sum(on < off for off, on in timings),
                top1_diff=id_diff,
                max_abs_requested_lp=max_lp if score else "",
            )
        )
    assert len(out) == 4
    dump_csv(dest / "paired.csv", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tail", type=Path, required=True)
    parser.add_argument("--http", type=Path, required=True)
    parser.add_argument("--paired", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    tails(args.tail, args.output)
    service(args.http, args.output)
    if args.paired:
        paired_f4(args.paired, args.output)
