"""Compare every F3 BF16 boundary and print the first diverging token."""

import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from vllm import _custom_ops as ops
from vllm.config import VllmConfig, set_current_vllm_config

import fusion_tail as base


@triton.jit
def stages(routes, shared, gate, res, out, scale_out, H: tl.constexpr):
    row = tl.program_id(0)
    h = tl.arange(0, H)
    acc = tl.full((H,), 0, tl.float32)
    for i in tl.static_range(8):
        acc += tl.load(routes + (row * 8 + i) * H + h).to(tl.float32)
    scale = tl.sigmoid(tl.load(gate + row).to(tl.float32)).to(tl.bfloat16)
    tl.store(scale_out + row, scale)
    s = (tl.load(shared + row * H + h).to(tl.float32) * scale.to(tl.float32)).to(
        tl.bfloat16
    )
    r = acc.to(tl.bfloat16)
    m = (r.to(tl.float32) + s.to(tl.float32)).to(tl.bfloat16)
    tl.store(out + (row * 3) * H + h, r)
    tl.store(out + (row * 3 + 1) * H + h, s)
    tl.store(out + (row * 3 + 2) * H + h, m)


def main():
    weights = Path(sys.argv[1])
    w = {
        p.stem: torch.load(p, map_location="cuda")
        for p in weights.glob("*.pt")
        if not p.name.startswith("rows")
    }
    actual_fn = base.kernels.combine
    for p in sorted(weights.glob("rows*.pt")):
        a = torch.load(p, map_location="cuda")

        def inspect(routes, s, g, r, norm, tag=p.stem):
            m = len(s)
            rs = torch.empty_like(r)
            ops.moe_sum(routes, rs)
            gs = torch.sigmoid(g)
            ss = gs * s
            pre = rs + ss
            f = actual_fn(routes, s, g, r, norm)
            tmp = s.new_empty((m, 3, 2048))
            g2 = torch.empty_like(g)
            stages[(m,)](
                routes, s, g, r, tmp, g2, 2048, num_warps=8, enable_fp_fusion=False
            )
            y = base.normalized(pre.clone(), r.clone(), norm)
            counts = [
                int((observed != expected).sum())
                for observed, expected in zip(
                    (g2, tmp[:, 0], tmp[:, 1], tmp[:, 2], f), (gs, rs, ss, pre, y)
                )
            ]
            print(tag, counts, "norm max", (f - y).abs().max().item(), flush=True)
            if tag == "rows-1024-16":
                ref = torch.nn.functional.linear(y, w["head"])
                got = torch.nn.functional.linear(f, w["head"])
                diff = (ref.argmax(1) != got.argmax(1)).nonzero().flatten()
                for i in diff.tolist():
                    print("flip", i, ref[i].topk(3), got[i].topk(3), flush=True)
            return f

        base.kernels.combine = inspect
        base.tail(a["x"], a["residual"], w, ("F3",))


if __name__ == "__main__":
    with torch.inference_mode(), set_current_vllm_config(VllmConfig()):
        main()
