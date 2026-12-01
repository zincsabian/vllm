"""Compare native vLLM sampling on full-vocabulary logits, via HTTP."""

import argparse
import asyncio
import gzip
import hashlib
import json
import os
import random
import signal
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import aiohttp


def cases(suite):
    if suite == "ep2":
        return [
            ("plain_greedy", 128, 1, 64),
            ("plain_greedy", 512, 8, 32),
            ("plain_topp", 1024, 8, 128),
            ("plain_topk_topp", 2048, 16, 32),
            ("prompt20", 512, 2, 1),
        ]
    if suite == "prompt_audit":
        return [("prompt20", 1024, 1, 1)]
    if suite == "decode":
        return [
            ("greedy", 128, 1, 64),
            ("topp", 512, 4, 64),
            ("topk_topp", 1024, 8, 128),
            ("random_fast", 512, 8, 64),
        ]
    if suite == "vocabulary":
        return [("all_vocab", 128, 1, 1)]
    if suite == "mixed":
        return [("allowed", 256, 4, 8), ("mixed", 256, 8, 8)]
    if suite == "latency":
        return [
            ("top20", n, c, 1)
            for n, c in (
                (128, 1),
                (256, 4),
                (512, 4),
                (1024, 4),
                (1024, 16),
                (2048, 1),
                (4096, 4),
            )
        ] + [("top20", 128, 1, 16), ("top20", 512, 8, 16)]
    if suite == "sampling":
        return [
            (mode, 256, 4, 8)
            for mode in (
                "greedy",
                "temperature",
                "topk",
                "topp",
                "topk_topp",
                "minp",
                "penalty",
                "bias",
                "random_fast",
                "greedy100",
            )
        ]
    return [("prompt20", n, 1, 1) for n in (32, 128, 512, 1024)]


def params(mode, i):
    if mode.startswith("plain_"):
        sampling = params(mode.removeprefix("plain_"), i)
        sampling.pop("logprobs")
        return sampling
    if mode == "mixed":
        return params(
            (
                "greedy",
                "temperature",
                "topk",
                "topp",
                "minp",
                "penalty",
                "bias",
                "allowed",
            )[i % 8],
            i,
        )
    if mode == "allowed":
        return {
            "temperature": 0.8,
            "logprobs": 20,
            "seed": 1000 + i,
            "allowed_token_ids": [333, 444, 555, 666, 777],
        }
    if mode == "all_vocab":
        return {"temperature": 0, "logprobs": 248320}
    if mode in {"top20", "prompt20", "greedy", "greedy100"}:
        result = {"temperature": 0, "logprobs": 100 if mode == "greedy100" else 20}
    else:
        result = {"temperature": 0.8, "seed": 1000 + i, "logprobs": 20}
        if mode in {"topk", "topk_topp", "random_fast"}:
            result["top_k"] = 50
        if mode in {"topp", "topk_topp", "random_fast"}:
            result["top_p"] = 0.9
        if mode == "minp":
            result["min_p"] = 0.10
        if mode == "penalty":
            result.update(
                presence_penalty=0.5, frequency_penalty=0.5, repetition_penalty=1.15
            )
        if mode == "bias":
            result["logit_bias"] = {"333": 8, "444": -8}
        if mode == "random_fast":
            del result["seed"], result["logprobs"]
    if mode == "prompt20":
        result["prompt_logprobs"] = 20
    return result


async def run(args, proc, dest):
    url = "http://127.0.0.1:28799"
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=360)
    ) as client:
        for _ in range(500):
            if proc.poll() is not None:
                raise RuntimeError("Server exited during startup")
            try:
                async with client.get(url + "/health") as resp:
                    if resp.status == 200:
                        break
            except aiohttp.ClientConnectionError:
                pass
            await asyncio.sleep(1)
        else:
            raise TimeoutError("Server startup")

        async def rpc(method):
            async with client.post(
                url + "/collective_rpc", json={"method": method}
            ) as resp:
                resp.raise_for_status()
                return (await resp.json())["results"][0]

        assert await rpc("attach_dense_observer") == args.current

        async def batch(case, num):
            mode, n, c, out = case
            sem = asyncio.Semaphore(c)

            async def request(i):
                prompt = [100 + (37 * j + 97 * i) % 30000 for j in range(n)]
                stream = mode not in ("prompt20", "all_vocab")
                payload = dict(
                    model="bench",
                    prompt=prompt,
                    max_tokens=out,
                    ignore_eos=True,
                    return_token_ids=True,
                    return_tokens_as_token_ids=True,
                    stream=stream,
                    **params(mode, i),
                )
                ids = []
                top = []
                first = None
                prompt_ranks = None
                async with sem:
                    start = perf_counter()
                    async with client.post(
                        url + "/v1/completions",
                        json=payload,
                        headers={"X-data-parallel-rank": str(i % 2)}
                        if args.suite == "ep2"
                        else None,
                    ) as resp:
                        if resp.status != 200:
                            raise RuntimeError(await resp.text())

                        def consume(choice):
                            nonlocal first
                            if choice.get("token_ids"):
                                if first is None:
                                    first = perf_counter()
                                ids.extend(choice["token_ids"])
                                if "logprobs" in payload:
                                    for scores in choice["logprobs"]["top_logprobs"]:
                                        assert len(scores) >= payload["logprobs"], (
                                            mode,
                                            len(scores),
                                        )
                                        if not top:
                                            top.append(
                                                sorted(
                                                    (int(k.split(":")[-1]), v)
                                                    for k, v in scores.items()
                                                )
                                            )

                        if stream:
                            async for line in resp.content:
                                if line.startswith(
                                    b"data:"
                                ) and not line.strip().endswith(b"[DONE]"):
                                    event = json.loads(line[5:])
                                    if "error" in event:
                                        raise RuntimeError(event["error"])
                                    for ch in event["choices"]:
                                        consume(ch)
                        else:
                            event = await resp.json()
                            ch = event["choices"][0]
                            consume(ch)
                            if mode == "prompt20":
                                ranks = ch["prompt_logprobs"]
                                if args.suite == "prompt_audit":
                                    with gzip.open(
                                        dest / f"prompt-{i}.json.gz", "wt"
                                    ) as audit:
                                        json.dump(
                                            ranks[1:], audit, separators=(",", ":")
                                        )
                                assert len(ranks) == n and all(
                                    len(row) >= 20 for row in ranks[1:]
                                )
                                prompt_ranks = [
                                    len(ranks) - 1,
                                    hashlib.sha256(
                                        json.dumps(
                                            [
                                                sorted(map(int, row))
                                                for row in ranks[1:]
                                            ],
                                            separators=(",", ":"),
                                        ).encode()
                                    ).hexdigest(),
                                ]
                            elif mode == "all_vocab":
                                import numpy as np

                                values = top.pop()
                                assert [j for j, _ in values] == list(range(248320))
                                lp = np.array(
                                    [lp for _, lp in values], dtype=np.float32
                                )
                                assert np.isfinite(lp).all()
                                np.save(dest / f"vocab-{i}.npy", lp)
                                prompt_ranks = [
                                    len(lp),
                                    float(np.exp(lp.astype(np.float64)).sum()),
                                ]
                    end = perf_counter()
                    assert len(ids) == out and first is not None
                    if "allowed_token_ids" in payload:
                        assert set(ids) <= set(payload["allowed_token_ids"])
                    return dict(
                        ttft_ms=(first - start) * 1000 if stream else None,
                        e2e_ms=(end - start) * 1000,
                        ids=ids,
                        top=top[0] if top else [],
                        prompt_ranks=prompt_ranks,
                    )

            return await asyncio.gather(*(request(i) for i in range(num)))

        schedule = cases(args.suite)
        for rep in range(-1, args.repeats):
            random.Random(197 + rep).shuffle(schedule)
            for case in schedule:
                await rpc("drain_shapes")
                count = max(2, case[2]) if rep < 0 else args.requests
                t = perf_counter()
                rows = await batch(case, count)
                wall = perf_counter() - t
                shapes = await rpc("drain_shapes")
                assert shapes and all(k.endswith("/torch.bfloat16") for k in shapes), (
                    shapes
                )
                if rep >= 0:
                    mode, n, c, o = case
                    data = dict(
                        variant=args.current,
                        case=case,
                        rep=rep,
                        wall=wall,
                        rows=rows,
                        shapes=shapes,
                    )
                    (dest / f"{mode}-{n}-{c}-{o}-{rep}.json").write_text(
                        json.dumps(data, allow_nan=False)
                    )
            print(args.current, rep, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument(
        "suite",
        choices=(
            "latency",
            "sampling",
            "prompt",
            "vocabulary",
            "mixed",
            "decode",
            "prompt_audit",
            "ep2",
        ),
    )
    p.add_argument("variants", nargs="+", choices=("native", "inline", "hoist"))
    p.add_argument("--requests", type=int, default=16)
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--model", default="/model")
    a = p.parse_args()
    config = {
        "mode": 0,
        "cudagraph_mode": "PIECEWISE",
        "prefill_cudagraph_capture_token_sizes": [
            1,
            2,
            4,
            8,
            16,
            32,
            128,
            256,
            512,
            1024,
            2048,
        ],
    }
    for v in a.variants:
        a.current = v
        dest = a.out / v
        dest.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            a.model,
            "--served-model-name",
            "bench",
            "--host",
            "127.0.0.1",
            "--port",
            "28799",
            "--language-model-only",
            "--dtype",
            "bfloat16",
            "--max-model-len",
            "4128",
            "--max-num-seqs",
            "16",
            "--max-num-batched-tokens",
            "2048",
            "--max-logprobs",
            "248320" if a.suite == "vocabulary" else "100",
            "--kv-cache-memory-bytes",
            str(3 * 1024**3),
            "--no-enable-prefix-caching",
            "--compilation-config",
            json.dumps(config),
            "--kernel-config",
            '{"enable_jit_warmup":false}',
            "--worker-extension-cls",
            "dense_observer.Observer",
            "--disable-uvicorn-access-log",
        ]
        if v != "native":
            cmd += ["--additional-config", json.dumps({"qwen35_dense_head": v})]
        if a.suite == "ep2":
            cmd += [
                "--data-parallel-size",
                "2",
                "--tensor-parallel-size",
                "1",
                "--enable-expert-parallel",
                "--all2all-backend",
                "allgather_reducescatter",
                "--api-server-count",
                "1",
            ]
        env = dict(
            os.environ,
            VLLM_SERVER_DEV_MODE="1",
            VLLM_USE_BREAKABLE_CUDAGRAPH="1",
            VLLM_ENABLE_LAST_LAYER_FFN_PRUNING="0",
            VLLM_ENABLE_LAST_LAYER_QKV_PRUNING="0",
        )
        with (dest / "server.log").open("w") as log:
            if a.suite == "ep2":
                env["DENSE_EP_EVIDENCE"] = str(dest.resolve())
            proc = subprocess.Popen(
                cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
            try:
                asyncio.run(run(a, proc, dest))
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()


if __name__ == "__main__":
    main()
