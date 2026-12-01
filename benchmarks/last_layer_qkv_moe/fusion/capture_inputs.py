"""Capture native runtime weights and real selected rows from Qwen3.5-35B-A3B."""

import os
import sys
from pathlib import Path

import torch


class CaptureWorker:
    def install_capture(self, out):
        from vllm.model_executor.layers.last_layer_ffn import (
            current_last_layer_ffn_indices,
        )

        lm = self.model_runner.get_model().language_model
        net = lm.model
        layer = net.layers[-1]
        mlp = layer.mlp
        routed = mlp.experts.routed_experts
        shared = mlp.shared_expert
        self.root = Path(out)
        self.tag = None
        self.samples = {}
        weights = {
            "up": routed.w13_weight,
            "down": routed.w2_weight,
            "router": mlp.gate.weight,
            "shared_up": shared.gate_up_proj.weight,
            "shared_down": shared.down_proj.weight,
            "shared_gate": mlp.shared_expert_gate.weight,
            "norm": net.norm.weight,
            "head": lm.lm_head.weight,
        }
        for key, value in weights.items():
            torch.save(value.detach().cpu(), self.root / (key + ".pt"))

        def record_input(module, args):
            if self.tag is not None and current_last_layer_ffn_indices() is not None:
                self.samples["x"] = args[0].detach().cpu().clone()

        def record_residual(module, args):
            if self.tag is not None and "x" in self.samples:
                self.samples["residual"] = args[1].detach().cpu().clone()

        def record_output(module, args, result):
            if self.tag is not None and "x" in self.samples:
                self.samples["normed"] = result[0].detach().cpu().clone()
                torch.save(self.samples, self.root / (self.tag + ".pt"))
                self.samples = {}

        mlp.register_forward_pre_hook(record_input)
        net.norm.register_forward_pre_hook(record_residual)
        net.norm.register_forward_hook(record_output)
        return {
            k: [list(v.shape), str(v.dtype), list(v.stride())]
            for k, v in weights.items()
        }

    def select_tag(self, tag):
        self.tag = tag


def main():
    from vllm import LLM, SamplingParams

    out = Path(sys.argv[1]).resolve()
    out.mkdir(exist_ok=True, parents=True)
    llm = LLM(
        model="/model",
        language_model_only=True,
        dtype="bfloat16",
        enforce_eager=True,
        compilation_config={"mode": 0},
        max_num_seqs=16,
        max_num_batched_tokens=2048,
        max_model_len=4096,
        async_scheduling=False,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=4 * 1024**3,
        worker_extension_cls="capture_inputs.CaptureWorker",
        kernel_config={"enable_jit_warmup": False},
    )
    print(llm.collective_rpc("install_capture", args=(str(out),)), flush=True)
    for n, m in [
        (128, 1),
        (256, 1),
        (512, 1),
        (768, 3),
        (1024, 4),
        (2048, 1),
        (1024, 8),
        (1024, 16),
        (256, 2),
    ]:
        tag = f"rows-{n}-{m}"
        llm.collective_rpc("select_tag", args=(tag,))
        prompts = [
            {
                "prompt_token_ids": [
                    180 + (j * 31 + 97 * i) % 30000 for j in range(n // m)
                ]
            }
            for i in range(m)
        ]
        llm.generate(
            prompts,
            SamplingParams(temperature=0, max_tokens=1, ignore_eos=True),
            use_tqdm=False,
        )
        sample = torch.load(out / (tag + ".pt"))
        assert (
            sample["x"].shape
            == sample["residual"].shape
            == sample["normed"].shape
            == (m, 2048)
        )
        print(tag, flush=True)


if __name__ == "__main__":
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    main()
