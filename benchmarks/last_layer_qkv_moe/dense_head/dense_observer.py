"""Measure the tensors that the normal logits processor hands to vLLM."""

import json
import os
from collections import Counter
from pathlib import Path


class Observer:
    def attach_dense_observer(self):
        lm = self.model_runner.get_model().language_model
        self.shapes = Counter()
        self.ep_evidence = os.getenv("DENSE_EP_EVIDENCE")
        if self.ep_evidence:
            from vllm.distributed import get_ep_group

            mlp = lm.model.layers[-1].mlp
            group = get_ep_group()
            self.ep_rank = group.rank_in_group
            weights = mlp.experts.routed_experts.w13_weight
            topology = dict(
                ep_rank=self.ep_rank,
                ep_size=group.world_size,
                local_experts=weights.shape[0],
                global_experts=mlp.n_logical_experts,
                lm_head=list(lm.lm_head.weight.shape),
                head=lm.model.dense_head_mode or "native",
            )
            assert (
                group.world_size == 2 and weights.shape[0] * 2 == mlp.n_logical_experts
            )
            assert topology["lm_head"] == [248320, 2048]
            self.ep_calls = Path(self.ep_evidence) / f"calls-{self.ep_rank}.jsonl"
            self.ep_calls.write_text("")
            (Path(self.ep_evidence) / f"topology-{self.ep_rank}.json").write_text(
                json.dumps(topology)
            )

        def observe(fn):
            def call(*args, **kwargs):
                logits = fn(*args, **kwargs)
                assert logits.shape[1] == 248320 and logits.is_contiguous()
                self.shapes[(len(logits), str(logits.dtype))] += 1
                return logits

            return call

        if lm.model.dense_head_mode is None:
            lm.logits_processor.forward = observe(lm.logits_processor.forward)
        else:
            lm._dense_head_logits = observe(lm._dense_head_logits)
        return lm.model.dense_head_mode or "native"

    def drain_shapes(self):
        result = {f"{n}/{dtype}": v for (n, dtype), v in self.shapes.items()}
        if self.ep_evidence:
            with self.ep_calls.open("a") as f:
                print(json.dumps(result), file=f)
        self.shapes.clear()
        return result
