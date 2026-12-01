"""Aggregate the three matched HTTP rounds without averaging percentiles or rates."""
import argparse
import ast
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
VARIANTS = ("baseline", "moe", "joint")
CELLS = {(n,c) for n in (128,256,512,2048) for c in (1,4,8,16)}
CELLS |= {(n,c) for n in (768,1024) for c in (1,4)} | {(4096,4)}

def save_csv(name, rows):
    with (ROOT/name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def percentile(values, p):
    pos = (len(values)-1)*p
    i = int(pos)
    return values[i]+(values[min(i+1,len(values)-1)]-values[i])*(pos-i)

def delta(new, ref):
    return 100*(new/ref-1)

def process(partial):
    groups = defaultdict(dict)
    runs = []
    for path in sorted((ROOT/"http").glob("*/*/*/*-1-0.json")):
        data = json.loads(path.read_text())
        group, rnd, variant, _ = path.relative_to(ROOT/"http").parts
        mode = "Graph" if group[0]=="G" else "Eager"
        n, c = data["length"], data["concurrency"]
        assert (n,c) in CELLS and variant == data["variant"]
        assert data["output_tokens"]==1 and data["requests"]==256
        assert len(data["request_times_ms"])==256 and data["warmup"]==32
        assert int(rnd) not in groups[mode,n,c,variant]
        assert not data["worker"][0]["graph"].get("_capture",0)
        groups[mode,n,c,variant][int(rnd)] = data
        runs.append(dict(mode=mode,input_tokens=n,concurrency=c,round=int(rnd)+1,
                         variant=variant,n_requests=256,wall_s=data["wall_s"],
                         ttft_mean_ms=data["ttft_mean"],ttft_p50_ms=data["ttft_p50"],
                         ttft_p95_ms=data["ttft_p95"],ttft_p99_ms=data["ttft_p99"],
                         input_toks_per_s=data["tokens_per_s"]))
    records,shapes=[],[]
    for mode in ("Eager","Graph"):
        for n,c in sorted(CELLS):
            if not all(set(groups[mode,n,c,v])=={0,1,2} for v in VARIANTS):
                if partial:
                    continue
                raise ValueError((mode,n,c))
            row=dict(mode=mode,input_tokens=n,concurrency=c)
            for v in VARIANTS:
                rounds=[groups[mode,n,c,v][r] for r in range(3)]
                times=sorted(pair[0] for d in rounds for pair in d["request_times_ms"])
                row[v+"_ttft_ms"]=mean(times)
                for p in (50,95,99):
                    row[f"{v}_p{p}_ms"]=percentile(times,p/100)
                row[v+"_input_toks_per_s"]=len(times)*n/sum(d["wall_s"] for d in rounds)
                counter=Counter()
                graph=Counter()
                for d in rounds:
                    counter.update(d["worker"][0]["batches"])
                    graph.update(d["worker"][0]["graph"])
                total=sum(counter.values())
                hit=token_hit=token_total=0
                for shape,count in counter.items():
                    desc,batch_tokens,bucket,m,selected=ast.literal_eval(shape)
                    hit+=count*bool(selected)
                    token_total+=count*batch_tokens
                    token_hit+=count*batch_tokens*bool(selected)
                    shapes.append(dict(mode=mode,input_tokens=n,concurrency=c,variant=v,
                                       graph_mode=desc,scheduled_tokens=batch_tokens,bucket_rows=bucket,
                                       scheduled_requests=m,selected_rows=selected,forwards=count))
                row[v+"_forwards"]=total
                row[v+"_selected_pct"]=100*hit/total
                row[v+"_replays"]=graph["_replay"]
                row[v+"_scheduled_tokens_on_selected_pct"]=100*token_hit/token_total
            for first,second in (("moe","baseline"),("joint","baseline"),("joint","moe")):
                name=f"{first}_vs_{second}"
                for metric in ("ttft_ms","input_toks_per_s","p95_ms"):
                    row[name+"_"+metric+"_pct"]=delta(row[first+"_"+metric],row[second+"_"+metric])
                diffs=[delta(groups[mode,n,c,first][r]["ttft_mean"],groups[mode,n,c,second][r]["ttft_mean"]) for r in range(3)]
                row[name+"_ttft_min_pct"]=min(diffs)
                row[name+"_ttft_max_pct"]=max(diffs)
                row[name+"_ttft_faster_rounds"]=sum(x<0 for x in diffs)
            records.append(row)
    if not partial:
        assert len(runs)==378 and len(records)==42
    if records:
        save_csv("metrics.csv",records)
        save_csv("repeats.csv",runs)
        save_csv("batch-shapes.csv",shapes)
        (ROOT/"summary.json").write_text(json.dumps(records,indent=2))
    return records

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--partial",action="store_true")
    rows=process(p.parse_args().partial)
    print("complete cells:",len(rows))
