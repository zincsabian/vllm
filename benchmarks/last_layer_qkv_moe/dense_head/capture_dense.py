"""Capture the two native final-norm inputs before the in-place CUDA operation."""

import os
import sys
from pathlib import Path

import torch


class Capture:
    def attach(self, directory):
        root = Path(directory)
        lm = self.model_runner.get_model().language_model
        torch.save(lm.lm_head.weight.detach().cpu(), root / "head.pt")
        torch.save(lm.model.norm.weight.detach().cpu(), root / "gamma.pt")

        def save_inputs(module, args):
            if len(args[0]) == 512:
                torch.save(
                    tuple(t.detach().cpu().clone() for t in args[:2]),
                    root / "inputs.pt",
                )

        lm.model.norm.register_forward_pre_hook(save_inputs)


if __name__ == "__main__":
    from vllm import LLM, SamplingParams

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    root = Path(sys.argv[1]).resolve()
    root.mkdir(exist_ok=True, parents=True)
    engine = LLM(
        model="/model",
        language_model_only=True,
        dtype="bfloat16",
        enforce_eager=True,
        compilation_config={"mode": 0},
        max_model_len=2048,
        max_num_batched_tokens=2048,
        max_num_seqs=16,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=3 * 1024**3,
        worker_extension_cls="capture_dense.Capture",
        kernel_config={"enable_jit_warmup": False},
    )
    engine.collective_rpc("attach", args=(str(root),))
    engine.generate(
        [{"prompt_token_ids": [100 + (j * 37) % 30000 for j in range(512)]}],
        SamplingParams(temperature=0, max_tokens=1),
        use_tqdm=False,
    )
    assert all(t.shape == (512, 2048) for t in torch.load(root / "inputs.pt"))
