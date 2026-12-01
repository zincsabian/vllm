"""Summarize matched service runs; keep per-round and token-level evidence."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np


def csv_file(out, name, rows):
    with (out / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    runs = {}
    by_case = defaultdict(list)
    with gzip.open(a.out / "http-rounds.jsonl.gz", "wt") as log:
        for arm in (
            "latA",
            "latB",
            "decodeA",
            "decodeB",
            "sampleA",
            "sampleB",
            "promptA",
            "promptB",
            "mixed",
        ):
            for f in sorted((a.data / arm).glob("*/*.json")):
                r = json.loads(f.read_text())
                r["arm"] = arm
                k = (arm, r["variant"], tuple(r["case"]), r["rep"])
                runs[k] = r
                by_case[r["variant"], tuple(r["case"])].append(r)
                print(json.dumps(r, separators=(",", ":")), file=log)
    rows = []
    modes = ("native", "inline", "hoist")
    for (v, case), rr in sorted(by_case.items()):
        name, n, c, o = case
        rows_by = []
        base_by = []
        paired = agree = positions = tokens_agree = 0
        common = den = 0
        max_score = 0.0
        prompt_eq = prompt_count = 0
        shapes = Counter()
        differences = defaultdict(list)
        for r in rr:
            base = runs[r["arm"], "native", case, r["rep"]]
            shapes.update(r["shapes"])
            assert len(r["rows"]) == len(base["rows"])
            rows_by.extend(r["rows"])
            base_by.extend(base["rows"])
            differences[r["arm"]].append(
                (
                    sum(x["e2e_ms"] for x in base["rows"]),
                    sum(x["e2e_ms"] for x in r["rows"]),
                )
            )
            for u, b in zip(r["rows"], base["rows"]):
                if name != "random_fast":
                    paired += 1
                    agree += u["ids"] == b["ids"]
                    positions += len(u["ids"])
                    tokens_agree += sum(
                        x == y for x, y in zip(u["ids"], b["ids"], strict=True)
                    )
                if b["top"]:
                    x, y = dict(u["top"]), dict(b["top"])
                    over = x.keys() & y.keys()
                    common += len(over)
                    den += len(y)
                    max_score = max(
                        max_score, max((abs(x[i] - y[i]) for i in over), default=0)
                    )
                if name == "prompt20":
                    prompt_count += 1
                    prompt_eq += u["prompt_ranks"] == b["prompt_ranks"]
        latency = [r["e2e_ms"] for r in rows_by]
        native = [r["e2e_ms"] for r in base_by]
        tt = [r["ttft_ms"] for r in rows_by if r["ttft_ms"] is not None]
        bt = [r["ttft_ms"] for r in base_by if r["ttft_ms"] is not None]
        per_gpu = [
            100 * (1 - sum(y for _, y in pair) / sum(x for x, _ in pair))
            for pair in differences.values()
        ]
        rows.append(
            dict(
                mode=name,
                prompt=n,
                concurrency=c,
                output=o,
                variant=v,
                requests=len(latency),
                mean_e2e_ms=mean(latency),
                native_e2e_ms=mean(native),
                e2e_saved_pct=100 * (1 - mean(latency) / mean(native)),
                same_card_min_pct=min(per_gpu),
                same_card_max_pct=max(per_gpu),
                p95_e2e_ms=np.percentile(latency, 95),
                mean_ttft_ms=mean(tt) if tt else "",
                native_ttft_ms=mean(bt) if bt else "",
                ttft_saved_pct=100 * (1 - mean(tt) / mean(bt)) if tt else "",
                output_tokens_s=len(latency) * o / sum(r["wall"] for r in rr),
                completion_ms_per_later_token=(mean(latency) - mean(tt)) / (o - 1)
                if o > 1
                else "",
                seeded_seq_matched=agree,
                seeded_seq_tested=paired,
                tokens_matched=tokens_agree,
                tokens_tested=positions,
                first_candidate_ids_common=common,
                first_candidate_ids_total=den,
                first_common_logprob_max_abs=max_score if den else "",
                exact_prompt_candidate_lists=prompt_eq,
                prompt_lists_tested=prompt_count,
                head_rows_histogram=json.dumps(shapes, sort_keys=True),
            )
        )
    assert len(rows) == (9 + 10 + 4 + 2 + 4) * len(modes), (len(rows), len(runs))
    csv_file(a.out, "http.csv", rows)
    with gzip.open(a.out / "tuning.jsonl.gz", "wt") as out:
        for name in ("tune", "tuned"):
            for f in sorted((a.data / name).glob("*.json")):
                for r in json.loads(f.read_text()):
                    print(
                        json.dumps(
                            {"layout": name, "rows": int(f.stem), **r},
                            separators=(",", ":"),
                        ),
                        file=out,
                    )
    kernel = []
    from vllm.models.qwen3_5.nvidia.dense_head import config_for

    for f in sorted((a.data / "tuned").glob("*.json"), key=lambda f: int(f.stem)):
        m = int(f.stem)
        rs = json.loads(f.read_text())
        for mode in modes:
            r = next(
                r
                for r in rs
                if r["mode"] == mode
                and (mode == "native" or tuple(r["config"]) == config_for(m, mode))
            )
            q = r.get("quality", {})
            kernel.append(
                dict(
                    rows=m,
                    mode=mode,
                    us=r["us"],
                    config=str(r["config"]),
                    **{
                        k: q.get(k, "")
                        for k in (
                            "values",
                            "unequal",
                            "nonfinite",
                            "outside",
                            "max_abs",
                            "relative_rms",
                            "top1_diff",
                            "top20_common",
                            "top20_total",
                        )
                    },
                )
            )
    csv_file(a.out, "kernel.csv", kernel)
    detail = []
    for mode in modes:
        data = a.data / "allV" / mode
        for f in sorted(data.glob("vocab-*.npy")):
            x = np.load(f).astype(np.float64)
            y = np.load(a.data / "allV" / "native" / f.name).astype(np.float64)
            assert len(x) == 248320 and np.isfinite(x).all()
            px, py = np.exp(x), np.exp(y)
            detail.append(
                dict(
                    mode=mode,
                    prompt=f.stem,
                    values=len(x),
                    mass=px.sum(),
                    max_lp_abs=np.abs(x - y).max(),
                    lp_mean_abs=np.abs(x - y).mean(),
                    tv=0.5 * np.abs(px / px.sum() - py / py.sum()).sum(),
                    top1=int(x.argmax()),
                    ref_top1=int(y.argmax()),
                )
            )
    assert len(detail) == 6
    csv_file(a.out, "vocabulary.csv", detail)

    rank_changes = []
    checked_rows = {}
    rank_root = a.data / "rankAudit"
    for mode in ("inline", "hoist"):
        checked = 0
        for i in range(6):
            path = f"prompt-{i}.json.gz"
            with gzip.open(rank_root / "native" / path, "rt") as f:
                refs = json.load(f)
            with gzip.open(rank_root / mode / path, "rt") as f:
                values = json.load(f)
            for pos, (ref, value) in enumerate(zip(refs, values, strict=True), 1):
                checked += 1
                if ref.keys() != value.keys():
                    rank_changes.append(
                        dict(
                            mode=mode,
                            prompt=i,
                            position=pos,
                            removed={k: ref[k] for k in ref.keys() - value.keys()},
                            added={k: value[k] for k in value.keys() - ref.keys()},
                        )
                    )
        checked_rows[mode] = checked
    (a.out / "prompt-rank-audit.json").write_text(
        json.dumps(
            dict(checked_rows=checked_rows, changes=rank_changes),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
