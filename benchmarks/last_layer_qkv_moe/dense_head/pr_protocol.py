# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the HTTP and offline workloads from vllm-project/vllm#68283."""

import argparse
import json
import os
import random
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:28799"
GRAPH = {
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
# (input tokens, maximum concurrent requests, output tokens, warmups, requests, repeat)
SHORT = [(n, c, 1, 4, 32, rep) for rep in (1, 2) for n, c in ((2048, 1), (4096, 4))]
SHORT.append((4096, 4, 1, 16, 64, 1))
LONG = [(length, 1, 128, 16, 64, 1) for length in (2048, 4096)]


class WorkerInfo:
    """Record the actual model state before timing, without wrapping inference."""

    def head_info(self):
        from vllm.distributed import get_ep_group

        lm = self.model_runner.get_model().language_model
        group = get_ep_group()
        mlp = lm.model.layers[-1].mlp
        info = dict(
            rank=group.rank_in_group,
            size=group.world_size,
            experts=mlp.experts.routed_experts.w13_weight.shape[0],
            head=lm.model.dense_head_mode or "native",
            weight=list(lm.lm_head.weight.shape),
        )
        (Path(os.environ["PR_BENCH_OUT"]) / f"rank-{info['rank']}.json").write_text(
            json.dumps(info)
        )
        return info

    def pruning_counts(self):
        runner = self.model_runner
        tracker = runner.last_layer_ffn_pruner
        layer = runner.get_model().language_model.model.layers[-1]
        return {
            "selected_qkv": layer.use_selected_attention,
            "batches": tracker.batches,
            "skipped_rows": tracker.skipped_rows,
        }


def worker_rpc(method):
    req = urllib.request.Request(
        URL + "/collective_rpc",
        data=json.dumps({"method": method}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.load(resp)["results"][0]


def model_args(a):
    config = dict(
        model=a.model,
        dtype="bfloat16",
        language_model_only=True,
        max_model_len=4352,
        max_num_seqs=16,
        max_num_batched_tokens=2048,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=3 * 1024**3,
        compilation_config=GRAPH,
        kernel_config={"enable_jit_warmup": False},
        worker_extension_cls="pr_protocol.WorkerInfo",
    )
    if a.mode == "hoist":
        config["additional_config"] = {"qwen35_dense_head": "hoist"}
    if a.ep == 2:
        config.update(
            data_parallel_size=2,
            tensor_parallel_size=1,
            enable_expert_parallel=True,
            all2all_backend="allgather_reducescatter",
        )
    return config


def check_ranks(a):
    for rank in range(a.ep):
        info = json.loads((a.out / f"rank-{rank}.json").read_text())
        assert info == dict(
            rank=rank,
            size=a.ep,
            experts=256 // a.ep,
            head="hoist" if a.mode == "hoist" else "native",
            weight=[248320, 2048],
        ), info


def run_http(a):
    # The official CLI uses this same parser and main function.
    from vllm.benchmarks.serve import add_cli_args, main
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--host",
        "127.0.0.1",
        "--port",
        "28799",
        "--served-model-name",
        "bench",
        "--api-server-count",
        "1",
        "--disable-uvicorn-access-log",
    ]
    for name, value in model_args(a).items():
        flag = name.replace("_", "-")
        if isinstance(value, bool):
            cmd.append("--" + ("" if value else "no-") + flag)
        else:
            cmd.extend(
                (
                    "--" + flag,
                    json.dumps(value) if isinstance(value, dict) else str(value),
                )
            )
    env = dict(os.environ, VLLM_SERVER_DEV_MODE="1")
    parser = FlexibleArgumentParser()
    add_cli_args(parser)
    with (a.out / "server.log").open("w") as log:
        proc = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        try:
            for _ in range(480):
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"Server exited during startup: {proc.returncode}"
                    )
                try:
                    with urllib.request.urlopen(URL + "/health", timeout=2) as resp:
                        if resp.status == 200:
                            break
                except (urllib.error.URLError, TimeoutError):
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("Server did not become healthy")
            worker_rpc("head_info")
            check_ranks(a)
            for n, c, o, w, count, rep in SHORT if a.suite == "short" else LONG:
                tag = f"http-{n}-{c}-{o}-{w}-{count}-{rep}"
                argv = [
                    "--backend",
                    "vllm",
                    "--base-url",
                    URL,
                    "--model",
                    "bench",
                    "--tokenizer",
                    a.model,
                    "--dataset-name",
                    "random",
                    "--random-input-len",
                    str(n),
                    "--random-output-len",
                    str(o),
                    "--random-range-ratio",
                    "0",
                    "--num-prompts",
                    str(count),
                    "--max-concurrency",
                    str(c),
                    "--request-rate",
                    "inf",
                    "--num-warmups",
                    str(w),
                    "--seed",
                    "42",
                    "--disable-tqdm",
                    "--percentile-metrics",
                    "ttft,tpot,itl,e2el",
                ]
                if o > 1:
                    argv.append("--ignore-eos")
                if a.ep == 1:
                    before = worker_rpc("pruning_counts")
                result = main(parser.parse_args(argv))
                if a.ep == 1:
                    after = worker_rpc("pruning_counts")
                    counts = {
                        k: after[k] - before[k] for k in ("batches", "skipped_rows")
                    }
                    counts["selected_qkv"] = after["selected_qkv"]
                    result["pruning_including_warmups"] = counts
                    assert counts["selected_qkv"] == (a.mode == "joint"), counts
                    assert (counts["skipped_rows"] > 0) == (
                        a.mode in ("moe", "joint")
                    ), counts
                (a.out / (tag + ".json")).write_text(
                    json.dumps(result, allow_nan=False)
                )
                assert result["completed"] == count and result["failed"] == 0, tag
                assert result["total_output_tokens"] == count * o, (
                    tag,
                    result["total_output_tokens"],
                )
                print("FINISHED", tag, result["mean_ttft_ms"], flush=True)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def run_offline(a):
    from vllm import LLM, SamplingParams

    if a.ep != 1:
        raise ValueError("The upstream offline protocol uses a single GPU.")
    engine = LLM(**model_args(a))
    engine.collective_rpc("head_info")
    check_ranks(a)
    params = SamplingParams(max_tokens=1, temperature=0)
    for n in (128, 512, 2048, 4096):
        for count in (1, 4):
            rng = random.Random(42)
            prompts = [
                {"prompt_token_ids": [rng.randrange(100, 30000) for _ in range(n)]}
                for _ in range(count)
            ]
            times = []
            ids = []
            for rep in range(-2, 7):
                start = time.perf_counter()
                outputs = engine.generate(prompts, params, use_tqdm=False)
                ms = 1000 * (time.perf_counter() - start)
                assert len(outputs) == count and all(
                    len(r.outputs[0].token_ids) == 1 for r in outputs
                )
                if rep >= 0:
                    times.append(ms)
                    ids.append([r.outputs[0].token_ids[0] for r in outputs])
            tag = f"offline-{n}-{count}"
            (a.out / (tag + ".json")).write_text(
                json.dumps(dict(input=n, requests=count, ms=times, ids=ids))
            )
            print("FINISHED", tag, times, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("suite", choices=["offline", "short", "long"])
    p.add_argument("mode", choices=["native", "hoist", "moe", "joint"])
    p.add_argument("out", type=Path)
    p.add_argument("--model", default="/model")
    p.add_argument("--ep", type=int, choices=(1, 2), default=1)
    a = p.parse_args()
    if a.ep != 1 and a.mode in ("moe", "joint"):
        p.error(
            "MoE row pruning currently requires expert and data parallelism disabled"
        )
    a.out.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        PR_BENCH_OUT=str(a.out.resolve()),
        VLLM_USE_BREAKABLE_CUDAGRAPH="1",
        VLLM_ENABLE_LAST_LAYER_FFN_PRUNING=str(int(a.mode in ("moe", "joint"))),
        VLLM_ENABLE_LAST_LAYER_QKV_PRUNING=str(int(a.mode == "joint")),
    )
    if a.suite == "offline":
        run_offline(a)
    else:
        run_http(a)


if __name__ == "__main__":
    main()
