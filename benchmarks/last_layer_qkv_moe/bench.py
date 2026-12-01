"""Closed-loop HTTP TTFT benchmark. Run inside an isolated network namespace."""
import argparse
import asyncio
import itertools
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from time import perf_counter

import aiohttp
import numpy as np


async def run(args, proc, url):
    started = perf_counter()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as client:
        while proc.poll() is None and perf_counter()-started < 600:
            try:
                async with client.get(url+"/health") as response:
                    if response.status == 200:
                        break
            except aiohttp.ClientConnectionError:
                pass
            await asyncio.sleep(1)
        else:
            raise RuntimeError(f"Server failed to start (exit {proc.poll()})")

        async def rpc(method):
            async with client.post(url+"/collective_rpc", json={"method": method}) as resp:
                resp.raise_for_status()
                return (await resp.json())["results"]

        caps = await rpc("start_forward_counts")
        assert [str(v).lower() for v in caps] == [str(args.variant=="joint").lower()], (args.variant,caps)
        await rpc("snapshot_and_reset")
        cells = ([tuple(map(int, pair.split("/"))) for pair in args.cells] if args.cells
                 else itertools.product(args.lengths, args.concurrency))
        for length, conc in cells:
            limit = asyncio.Semaphore(conc)
            async def request(i, tokens):
                prompt = ((np.arange(length)*31+97*i+123) % 30000+100).tolist()
                payload = {"model": "bench", "prompt":prompt, "temperature":0,
                           "max_tokens": tokens, "ignore_eos":True, "stream":True,
                           "stream_options":{"include_usage":True}}
                async with limit:
                    t0 = perf_counter()
                    first = last = None
                    usage = None
                    async with client.post(url+"/v1/completions", json=payload) as resp:
                        if resp.status != 200:
                            raise RuntimeError(await resp.text())
                        async for raw in resp.content:
                            if not raw.startswith(b"data:") or raw.strip().endswith(b"[DONE]"):
                                continue
                            data = json.loads(raw[5:])
                            if "error" in data:
                                raise RuntimeError(data["error"])
                            if data.get("choices"):
                                last = perf_counter()
                                if first is None:
                                    first = last
                            if data.get("usage"):
                                usage = data["usage"]
                    if first is None or usage is None or usage["prompt_tokens"] != length or usage["completion_tokens"] != tokens:
                        raise RuntimeError((first,usage,length,tokens))
                    return [(first-t0)*1000, (last-first)*1000/max(1,tokens-1)]
            await asyncio.gather(*(request(i, args.output_tokens) for i in range(args.warmup)))
            warm = await rpc("snapshot_and_reset")
            for rep in range(args.repeats):
                t0 = perf_counter()
                timings = await asyncio.gather(*(request(i,args.output_tokens) for i in range(args.requests)))
                elapsed = perf_counter()-t0
                counts = await rpc("snapshot_and_reset")
                firsts, tpots = np.array(timings).T
                summary = {"variant":args.variant,"arm":args.arm,"length":length,"concurrency":conc,"rep":rep,
                           "output_tokens":args.output_tokens,"requests":args.requests,"warmup":args.warmup,
                           "tokens_per_s":args.requests*length/elapsed,"requests_per_s":args.requests/elapsed,
                           "ttft_mean":float(np.mean(firsts)),"ttft_p50":float(np.percentile(firsts,50)),
                           "ttft_p95":float(np.percentile(firsts,95)),"ttft_p99":float(np.percentile(firsts,99)),
                           "tpot_mean":float(np.mean(tpots)) if args.output_tokens>1 else None,
                           "wall_s":elapsed,"worker":counts,"warmup_worker":warm,
                           "request_times_ms":timings}
                dest = args.output / f"{args.arm}-{length}-{conc}-{args.output_tokens}-{rep}.json"
                dest.write_text(json.dumps(summary,allow_nan=False))
                print(args.arm,length,conc,rep,round(summary["ttft_mean"],2),flush=True)
                if any(w["graph"].get("_capture",0) for w in counts):
                    raise RuntimeError("Unexpected capture during measured requests")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=list("ABCD"),required=True)
    p.add_argument("--variant",choices=["baseline","moe","joint"],required=True)
    p.add_argument("--cells", nargs="+", help="Exact length/concurrency pairs")
    p.add_argument("--model",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--tp",type=int,default=1)
    p.add_argument("--lengths",type=int,nargs="+",default=[128,256,512,2048])
    p.add_argument("--concurrency",type=int,nargs="+",default=[1,4,8,16])
    p.add_argument("--requests",type=int,default=256)
    p.add_argument("--warmup",type=int,default=32)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--output-tokens",type=int,default=1)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port = sock.getsockname()[1]
    cfg = {"mode":0,"cudagraph_mode":"PIECEWISE" if args.arm in "CD" else "NONE"}
    if args.arm in "CD":
        cfg["prefill_cudagraph_capture_token_sizes"] = [1,2,4,8,16,128,256,512,1024,2048]
    cmd = [sys.executable,"-m","vllm.entrypoints.openai.api_server","--model",args.model,
           "--served-model-name","bench","--host","127.0.0.1","--port",str(port),
           "--language-model-only","--dtype","bfloat16","--tensor-parallel-size",str(args.tp),
           "--max-num-seqs","16","--max-num-batched-tokens","2048","--max-model-len","4128",
           "--kv-cache-memory-bytes",str(3*1024**3),"--no-enable-prefix-caching",
           "--compilation-config",json.dumps(cfg),"--kernel-config",json.dumps({"enable_jit_warmup":False}),
           "--worker-extension-cls","bench_worker.BenchWorker","--disable-uvicorn-access-log"]
    env = dict(os.environ,VLLM_ENABLE_LAST_LAYER_FFN_PRUNING=str(int(args.variant != "baseline")),
               VLLM_ENABLE_LAST_LAYER_QKV_PRUNING=str(int(args.variant=="joint")),
               VLLM_SERVER_DEV_MODE="1", VLLM_USE_BREAKABLE_CUDAGRAPH="1")
    (args.output/f"{args.arm}-command.json").write_text(json.dumps(cmd))
    with (args.output/f"{args.arm}-server.log").open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,env=env,start_new_session=True)
        try:
            asyncio.run(run(args,proc,f"http://127.0.0.1:{port}"))
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:
                    proc.wait(timeout=35)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()


if __name__ == "__main__":
    main()
