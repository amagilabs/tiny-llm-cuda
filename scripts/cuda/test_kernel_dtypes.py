# Copyright 2026 AmagiLabs
# SPDX-License-Identifier: Apache-2.0
# Part of tiny-llm-cuda, a fork of https://github.com/skyzh/tiny-llm. New file; see NOTICE.
"""One CUDA kernel must give correct results for every dtype it is called with, in any order.

MLX 0.32.5 reuses the source generated for the first dtype, so these fail there without the per-dtype
kernel objects in tiny_llm_cuda_kernels/common.py."""

import mlx.core as mx
import pytest

if mx.metal.is_available() or not mx.is_available(mx.gpu):
    pytest.skip("needs MLX's CUDA backend", allow_module_level=True)

from tiny_llm_cuda_kernels import common, paged

DTYPES = (mx.float32, mx.bfloat16, mx.float16, mx.int32)
_COPY_SRC = "unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i < 64) out[i] = x[i];"


@pytest.mark.parametrize("label,order", [("forward", DTYPES), ("reverse", DTYPES[::-1])])
def test_one_kernel_serves_every_dtype(label, order):
    k = common.kernel(f"tl_test_copy_{label}", ["x"], ["out"], _COPY_SRC)
    for dtype in order + order:
        x = mx.arange(64).astype(dtype)
        out = common.launch(k, [x], (2,), (32,), [x.shape], [dtype])[0]
        assert out.dtype == dtype
        assert mx.array_equal(out, x).item(), dtype


def test_paged_cache_update_after_a_dtype_change():
    for dtype in (mx.float32, mx.bfloat16, mx.float32):
        pages = mx.zeros((3, 2, 4, 3), dtype=dtype)
        values = mx.arange(12).reshape(1, 2, 2, 3).astype(dtype)
        updated = paged.paged_cache_update(pages, values, 1, 1)
        expected = mx.zeros((3, 2, 4, 3), dtype=dtype)
        expected[1:2, :, 1:3, :] = values
        assert mx.array_equal(updated, expected).item(), dtype
