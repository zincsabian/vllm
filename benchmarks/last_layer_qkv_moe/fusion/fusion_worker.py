"""Benchmark-only worker for TP1, native BF16 Qwen3.5, ordinary greedy completions."""

import os

import numpy as np
import torch
from vllm.model_executor.layers.last_layer_ffn import current_last_layer_ffn_indices
from vllm.v1.outputs import LogprobsTensors
from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu_worker import Worker

import fusion_kernels as fk
from fusion_tail import tail


class FusionWorker(Worker):
    def load_model(self, **kwargs):
        super().load_model(**kwargs)
        mode = os.environ["TAIL_VARIANT"]
        self.flags = set() if mode in ("stock", "control") else set(mode.split("+"))
        assert self.flags <= {"F1", "F3", "C2", "C3"} and not {"F3", "C3"} <= self.flags
        self.use_f4 = False
        self.live = False
        self.hits = [0, 0]
        r = self.model_runner
        self.runner_ref = r
        lm = r.get_model().language_model
        net = lm.model
        layer = net.layers[-1]
        assert (
            layer.use_selected_attention
            and r.vllm_config.parallel_config.tensor_parallel_size == 1
        )
        assert not layer.layer_scale and not net.mlp_output_is_partial
        mlp = layer.mlp
        routed = mlp.experts.routed_experts
        shared = mlp.shared_expert
        self.weights = {
            "up": routed.w13_weight,
            "down": routed.w2_weight,
            "router": mlp.gate.weight,
            "shared_up": shared.gate_up_proj.weight,
            "shared_down": shared.down_proj.weight,
            "shared_gate": mlp.shared_expert_gate.weight,
            "head": lm.lm_head.weight,
            "norm": net.norm.weight,
        }
        assert (
            tuple(self.weights["head"].shape) == (248320, 2048)
            and self.weights["up"].is_contiguous()
        )
        self.resbuf = self.weights["norm"].new_empty((16, 2048))
        prepare = r.last_layer_ffn_pruner.prepare

        def note(*args, **kw):
            indices = prepare(*args, **kw)
            self.live = indices is not None
            return indices

        r.last_layer_ffn_pruner.prepare = note
        if mode != "stock":
            old_norm = layer.post_attention_layernorm.forward_fused

            def note_res(*args, **kw):
                values = old_norm(*args, **kw)
                self.layer_res = values[2]
                return values

            layer.post_attention_layernorm.forward_fused = note_res
            old_mlp = mlp.forward

            def experimental_mlp(x, *args, **kw):
                if current_last_layer_ffn_indices() is None:
                    return old_mlp(x, *args, **kw)
                return tail(x, self.layer_res, self.weights, self.flags)

            mlp.forward = experimental_mlp
            norm = net.norm.forward

            def boundary(x, res=None):
                if current_last_layer_ffn_indices() is not None:
                    if "F3" in self.flags:
                        return x, res
                    if "C3" in self.flags:
                        self.resbuf[: len(res)].copy_(res)
                        return x, res
                return norm(x, res)

            net.norm.forward = boundary
        raw_head = r.model_state.compute_sample_logits

        def projected(x):
            if self.live and "C3" in self.flags:
                return fk.full_head(
                    x,
                    self.resbuf,
                    self.weights["norm"],
                    self.weights["head"],
                    norm=True,
                    stats=False,
                )
            return raw_head(x)

        r.model_state.compute_sample_logits = projected
        regular = r.sample

        def sample(hidden, batch, grammar):
            if self.live:
                self.hits[0] += 1
            if (
                not (self.live and self.use_f4)
                or grammar is not None
                or batch.num_draft_tokens
                or r.batch_sharder is not None
            ):
                return regular(hidden, batch, grammar)
            sampler = r.sampler
            idx = batch.idx_mapping_np
            if (
                r.masked_token_ids is not None
                or sampler.compute_nans
                or sampler.return_sampling_mask
                or sampler.trace_replay_state is not None
                or sampler.needs_logits_processing[idx].any()
                or sampler.logprobs_mode != "raw_logprobs"
                or np.any(sampler.sampling_states.temperature.np[idx] != 0)
                or (
                    sampler.thinking_budget_state.enabled
                    and np.any(sampler.thinking_budget_state.use_thinking_budget[idx])
                )
            ):
                return regular(hidden, batch, grammar)
            dims = sampler.get_logprobs_dims(idx)
            selected = None
            if dims is not None:
                state = sampler.logprob_token_ids_state
                if dims != (0, 2) or np.any(state.num_token_ids.np[idx] != 2):
                    return regular(hidden, batch, grammar)
                selected = state.token_ids.gpu[batch.expanded_idx_mapping.long(), :2]
            x = hidden[batch.logits_indices]
            best, lp, ranks = fk.full_head(
                x,
                self.resbuf,
                self.weights["norm"],
                self.weights["head"],
                norm="C3" in self.flags,
                stats=True,
                selected=selected,
            )
            tensors = None
            if selected is not None:
                tensors = LogprobsTensors(
                    torch.cat((best[:, None], selected), 1), lp, ranks
                )
            n, rejected = get_num_sampled_and_rejected(
                batch.seq_lens.new_ones(batch.num_reqs),
                batch.seq_lens,
                batch.cu_num_logits,
                batch.idx_mapping,
                sampler.req_states.prefill_len.gpu,
            )
            self.hits[1] += 1
            return SamplerOutput(best[:, None], tensors, None, n, rejected), n, rejected

        r.sample = sample

    def configure_measurement(self, f4):
        self.use_f4 = bool(f4)
        self.hits = [0, 0]
        return True

    def fusion_hits(self):
        a = self.hits
        self.hits = [0, 0]
        return a
