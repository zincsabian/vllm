"""Measure the tensors that the normal logits processor hands to vLLM."""

from collections import Counter


class Observer:
    def attach_dense_observer(self):
        lm = self.model_runner.get_model().language_model
        self.shapes = Counter()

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
        self.shapes.clear()
        return result
