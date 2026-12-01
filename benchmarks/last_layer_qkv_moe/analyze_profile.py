"""Correlate CPU NVTX ranges with GPU work launched inside each range."""
import csv
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

root=Path(sys.argv[1])
results=[]
for variant in ("baseline","moe","joint"):
    shapes=Counter((tag,key,tuple(dims)) for tag,key,dims in json.loads((root/f"{variant}-shapes.json").read_text()))
    conn=sqlite3.connect(f"file:{root}/{variant}.sqlite?mode=ro",uri=True)
    tables={row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    sources=[s for s in ("CUPTI_ACTIVITY_KIND_KERNEL","CUPTI_ACTIVITY_KIND_MEMCPY","CUPTI_ACTIVITY_KIND_MEMSET") if s in tables]
    assert sources and "CUPTI_ACTIVITY_KIND_KERNEL" in sources
    conn.executescript("CREATE TEMP TABLE work AS "+" UNION ALL ".join(f"SELECT start,end,correlationId FROM {t}" for t in sources)+"; CREATE INDEX temp.work_corr ON work(correlationId); CREATE TEMP TABLE rt AS SELECT globalTid,start,end,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME; CREATE INDEX temp.rt_time ON rt(globalTid,start);")
    ranges=conn.execute("""WITH ranges AS (
        SELECT n.rowid AS rid,n.text AS scope,count(g.start) AS launches,
               sum(g.end-g.start)/1e3 AS work_us,(max(g.end)-min(g.start))/1e3 AS span_us
        FROM NVTX_EVENTS n LEFT JOIN rt r
        ON r.globalTid=n.globalTid AND r.start BETWEEN n.start AND n.end AND r.end<=n.end
        LEFT JOIN work g ON g.correlationId=r.correlationId
        WHERE n.text LIKE 'tail/%' AND n.end IS NOT NULL GROUP BY n.rowid
      ) SELECT scope,count(*),avg(launches),avg(work_us),avg(span_us)
        FROM ranges GROUP BY scope ORDER BY scope""")
    for scope,count,launches,work,span in ranges:
        _,tag,region=scope.split("/")
        bits=tag.split("x")
        def dims(key):
            return "|".join("x".join(map(str,val)) for (t,k,val),cnt in shapes.items() if t==tag and k==key)
        results.append(dict(variant=variant,scheduled_tokens=int(bits[0]),scheduled_requests=int(bits[1]),
                            region=region,iterations=count,launches=launches,gpu_work_us=work,gpu_span_us=span,
                            q_k_rows=dims("q_k_rows"),moe_input=dims("moe"),grouped_qgate_kv=dims("grouped_qgate_kv")))
    conn.close()
assert set(r["variant"] for r in results)=={"baseline","moe","joint"}
with (root/"tail-profile.csv").open("w") as f:
    w=csv.DictWriter(f,fieldnames=results[0].keys())
    w.writeheader()
    w.writerows(results)
