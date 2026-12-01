"""Closed-loop one-token TTFT and output validation through the completions API."""

import argparse
import asyncio
import itertools
import json
import os
import random
import signal
import socket
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import aiohttp
import numpy as np


async def measure(args, server, url, directory):
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=300)
    ) as client:
        for _ in range(600):
            if server.poll() is not None:
                raise RuntimeError(f"Server exited with {server.returncode}")
            try:
                async with client.get(url + "/health") as resp:
                    if resp.status == 200:
                        break
            except aiohttp.ClientConnectionError:
                pass
            await asyncio.sleep(1)
        else:
            raise TimeoutError("Server startup timed out")

        async def rpc(method, *values):
            async with client.post(
                url + "/collective_rpc", json={"method": method, "args": values}
            ) as resp:
                if resp.status != 200:
                    raise RuntimeError(await resp.text())
                return (await resp.json())["results"][0]

        await rpc("start_forward_counts")

        async def batch(length, concurrency, score, count):
            sem = asyncio.Semaphore(concurrency)

            async def request(i):
                prompt = (
                    (np.arange(length) * 31 + 97 * i + 123) % 30000 + 100
                ).tolist()
                selected = [101 + i % 3, 202 + i % 5]
                payload = dict(
                    model="bench",
                    prompt=prompt,
                    max_tokens=1,
                    temperature=0,
                    ignore_eos=True,
                    stream=True,
                    return_token_ids=True,
                    stream_options={"include_usage": True},
                )
                if score:
                    payload.update(
                        logprobs=2,
                        logprob_token_ids=selected,
                        return_tokens_as_token_ids=True,
                    )
                async with sem:
                    t0 = perf_counter()
                    ttft = token = usage = None
                    selected_lp = []
                    async with client.post(
                        url + "/v1/completions", json=payload
                    ) as resp:
                        if resp.status != 200:
                            raise RuntimeError(await resp.text())
                        async for line in resp.content:
                            if not line.startswith(b"data:") or line.strip().endswith(
                                b"[DONE]"
                            ):
                                continue
                            event = json.loads(line[5:])
                            if "error" in event:
                                raise RuntimeError(event["error"])
                            usage = event.get("usage") or usage
                            for choice in event.get("choices", []):
                                if choice.get("token_ids"):
                                    ttft = (perf_counter() - t0) * 1000
                                    token = choice["token_ids"][0]
                                    if score:
                                        values = choice["logprobs"]["top_logprobs"][0]
                                        selected_lp = [
                                            values[f"token_id:{j}"] for j in selected
                                        ]
                    assert (
                        token is not None
                        and usage["prompt_tokens"] == length
                        and usage["completion_tokens"] == 1
                    )
                    return [ttft, token, *selected_lp]

            return await asyncio.gather(*(request(i) for i in range(count)))

        cells = [tuple(map(int, label.split("/"))) for label in args.cells]
        schedule = list(itertools.product(cells, (False, True), (False, True)))
        rng = random.Random(177)
        for rep in range(-1, args.repeats):
            rng.shuffle(schedule)
            for (length, concurrency), f4, score in schedule:
                await rpc("configure_measurement", f4)
                await rpc("snapshot_and_reset")
                start = perf_counter()
                data = await batch(
                    length,
                    concurrency,
                    score,
                    args.warmup if rep < 0 else args.requests,
                )
                wall = perf_counter() - start
                hits = await rpc("fusion_hits")
                counters = await rpc("snapshot_and_reset")
                if isinstance(hits, str):
                    import ast

                    hits = ast.literal_eval(hits)
                if rep >= 0:
                    record = dict(
                        variant=directory.name,
                        f4=f4,
                        score=score,
                        length=length,
                        concurrency=concurrency,
                        rep=rep,
                        wall_s=wall,
                        hits=hits,
                        counters=counters,
                        requests=data,
                        mode=args.mode,
                    )
                    fname = f"{length}-{concurrency}-{int(f4)}-{int(score)}-{rep}.json"
                    (directory / fname).write_text(json.dumps(record, allow_nan=False))
                    assert not f4 or hits[0] == hits[1], (
                        length,
                        concurrency,
                        score,
                        hits,
                    )
                    assert not counters["graph"].get("_capture", 0), (
                        length,
                        concurrency,
                        counters,
                    )
            print(directory.name, rep, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/model")
    parser.add_argument("--variants", nargs="+", required=True)
    parser.add_argument(
        "--cells", nargs="+", required=True, help="prompt length/concurrency"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["graph", "eager"], default="graph")
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=16)
    args = parser.parse_args()
    cfg = {"mode": 0, "cudagraph_mode": "PIECEWISE" if args.mode == "graph" else "NONE"}
    if args.mode == "graph":
        cfg["prefill_cudagraph_capture_token_sizes"] = [
            1,
            2,
            4,
            8,
            16,
            128,
            256,
            512,
            1024,
            2048,
        ]
    for variant in args.variants:
        directory = args.output / args.mode / variant
        directory.mkdir(exist_ok=True, parents=True)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        cmd = [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            args.model,
            "--served-model-name",
            "bench",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--language-model-only",
            "--dtype",
            "bfloat16",
            "--tensor-parallel-size",
            "1",
            "--max-num-seqs",
            "16",
            "--max-num-batched-tokens",
            "2048",
            "--max-model-len",
            "4128",
            "--kv-cache-memory-bytes",
            str(3 * 1024**3),
            "--no-enable-prefix-caching",
            "--compilation-config",
            json.dumps(cfg),
            "--kernel-config",
            json.dumps({"enable_jit_warmup": False}),
            "--worker-cls",
            "fusion_worker.FusionWorker",
            "--worker-extension-cls",
            "bench_worker.BenchWorker",
            "--disable-uvicorn-access-log",
        ]
        env = dict(os.environ, TAIL_VARIANT=variant, VLLM_SERVER_DEV_MODE="1")
        with (directory / "server.log").open("w") as log:
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                asyncio.run(measure(args, proc, f"http://127.0.0.1:{port}", directory))
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=25)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()


if __name__ == "__main__":
    main()
