# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.models.qwen3_5.nvidia import dense_head
from vllm.platforms import current_platform


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(80),
    reason="BF16 Tensor Core kernel",
)
@pytest.mark.parametrize("mode", ["inline", "hoist"])
@pytest.mark.parametrize("rows", [0, 1, 3, 17, 33, 65, 129])
def test_every_vocab_column(rows, mode):
    # A prime vocabulary size exercises the masked output tile.
    rng = torch.Generator(device="cuda").manual_seed(155)

    def tensor(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rng)

    x = tensor(rows, 4096)[:, ::2]
    residual = tensor(rows, 2048)
    gamma = tensor(2048)
    weight = tensor(2053, 2048)
    prepared = dense_head.prepare(x, residual, 1e-6, mode)
    actual = dense_head.project(
        prepared, gamma, weight, 1e-6, mode, dense_head.config_for(rows, mode)
    )
    state = x.float() + residual.float()
    ref = (
        state
        * torch.rsqrt(state.square().mean(-1, keepdim=True) + 1e-6)
        * (1 + gamma.float())
    ).bfloat16()
    # An unaligned vocabulary can select a reduced-precision cuBLAS algorithm.
    # Use the BF16 operands with a high-precision accumulator as the oracle.
    expected = torch.nn.functional.linear(ref.double(), weight.double()).bfloat16()
    assert actual.shape == (rows, 2053) and actual.dtype == expected.dtype
    torch.testing.assert_close(actual, expected, rtol=0.008, atol=0.035)
