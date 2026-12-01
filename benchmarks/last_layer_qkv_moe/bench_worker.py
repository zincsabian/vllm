from collections import Counter
import torch


class BenchWorker:
    def start_forward_counts(self):
        runner = self.model_runner
        pruner = runner.last_layer_ffn_pruner
        original = pruner.prepare
        self.batch_shapes = Counter()
        self.graph_calls = Counter()

        def prepare(runner, batch, desc, dummy, ubatch):
            result = original(runner, batch, desc, dummy, ubatch)
            if not dummy:
                key = (desc.cg_mode.name, batch.num_tokens, desc.num_tokens,
                       batch.num_reqs, 0 if result is None else result.numel())
                self.batch_shapes[str(key)] += 1
            return result

        pruner.prepare = prepare
        manager = runner.cudagraph_manager
        wrapper = manager.breakable_cg_runner if manager else None
        if wrapper is not None:
            for method in ("_capture", "_replay"):
                original_method = getattr(wrapper, method)
                def count(*args, _name=method, _fn=original_method, **kwargs):
                    self.graph_calls[_name] += 1
                    if _name == "_replay":
                        self.graph_calls["cuda_graph_launches"] += args[0].capture.num_graphs
                    return _fn(*args, **kwargs)
                setattr(wrapper, method, count)

        return runner.get_model().language_model.model.layers[-1].use_selected_attention

    def snapshot_and_reset(self):
        runner = self.model_runner
        manager = runner.cudagraph_manager
        wrapper = manager.breakable_cg_runner if manager else None
        stats = {"batches": dict(self.batch_shapes), "graph": dict(self.graph_calls),
                 "variants": len(wrapper.entries) if wrapper else 0,
                 "memory_allocated": torch.cuda.memory_allocated(),
                 "memory_reserved": torch.cuda.memory_reserved()}
        self.batch_shapes.clear()
        self.graph_calls.clear()
        return stats
