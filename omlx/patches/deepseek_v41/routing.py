# SPDX-License-Identifier: MIT
"""Expert selection for prefill rows, and the sum of their sorted expert outputs."""

from functools import cache

import mlx.core as mx

_SOURCE = r"""
    const uint i = thread_position_in_grid.x;
    if (i >= shared_shape[0] * shared_shape[1] * D) return;
    const uint row = i / D, d = i % D;
    float sum = 0.0f;
    for (uint j = 0; j < K; j++) {
        sum += float(x[size_t(order[row * K + j]) * D + d]);
    }
    y[i] = T(sum + float(shared[i]));
"""


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="v41_unpermute_reduce",
        input_names=["x", "order", "shared"],
        output_names=["y"],
        source=_SOURCE,
    )


def combine_sorted_experts(routed, inverse, shared):
    """Return the fused six-expert BF16 sum, or None for other layouts."""
    if (
        mx.default_device() != mx.gpu
        or shared.ndim != 3
        or not shared.size
        or routed.dtype != mx.bfloat16
        or shared.dtype != mx.bfloat16
        or inverse.ndim != 1
        or inverse.dtype != mx.uint32
        or routed.shape != (inverse.size, 1, shared.shape[-1])
        or inverse.size != 6 * shared.shape[0] * shared.shape[1]
    ):
        return None
    width = shared.shape[-1]
    return _kernel()(
        inputs=[routed, inverse, shared],
        template=[("T", shared.dtype), ("D", width), ("K", 6)],
        grid=(shared.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[shared.shape],
        output_dtypes=[shared.dtype],
    )[0]


# MLX's LogAddExp, whose functions are the precise ones, then the argsort order of
# -(scores + bias): the largest first, equal ones by index.
_SELECT = r"""
    constexpr int PER = (NE + 31) / 32;
    const uint lane = thread_index_in_simdgroup;
    const uint row = threadgroup_position_in_grid.x * 8 + simdgroup_index_in_threadgroup;
    if (row >= rows[0]) return;
    float score[PER], rank[PER];
    for (int i = 0; i < PER; ++i) {
        const uint e = lane + 32 * i;
        const float raw = e < NE ? logits[row * NE + e] / temp[0] : 0.0f;
        const float high = max(raw, 0.0f), low = min(raw, 0.0f);
        const float ratio = metal::precise::exp(low - high), one = 1.0f + ratio;
        const float rest = one == 1.0f ? ratio : ratio * (metal::precise::log(one) / (one - 1.0f));
        score[i] = metal::precise::sqrt(high + rest);
        rank[i] = e < NE ? score[i] + bias[(row > 0 ? NE : 0) + e] : -INFINITY;
    }
    float chosen[TOPK], total = 0.0f;
    for (int k = 0; k < TOPK; ++k) {
        float best = -INFINITY;
        uint at = NE;
        for (int i = 0; i < PER; ++i)
            if (rank[i] > best) { best = rank[i]; at = lane + 32 * i; }
        const float top = simd_max(best);
        at = simd_min(best == top ? at : uint(NE));
        chosen[k] = simd_shuffle(score[at / 32], ushort(at % 32));
        total = chosen[k] + total;
        if (lane == at % 32) rank[at / 32] = -INFINITY;
        if (lane == 0) ids[row * TOPK + k] = at;
    }
    if (lane == 0)
        for (int k = 0; k < TOPK; ++k) weights[row * TOPK + k] = chosen[k] / (total + 1e-20f) * scale[0];
"""


@cache
def _select_kernel():
    return mx.fast.metal_kernel(
        name="v41_select_experts",
        input_names=["logits", "bias", "temp", "scale", "rows"],
        output_names=["ids", "weights"],
        source=_SELECT,
        header="#pragma clang fp contract(off)\n",
    )


def select_experts(logits, first_bias, bias, temp, scale, count):
    """The ``count`` experts of each row of fp32 ``logits`` [1, L, E] with the highest
    sqrt(softplus(logits / temp)) + bias, and their unbiased scores, normalized to sum
    to ``scale``. Row 0 takes ``first_bias``."""
    _, rows, experts = logits.shape
    return _select_kernel()(
        inputs=[
            logits,
            mx.concatenate([first_bias, bias]),
            mx.array([temp], mx.float32),
            mx.array([scale], mx.float32),
            mx.array([rows], mx.uint32),
        ],
        template=[("NE", experts), ("TOPK", count)],
        grid=(-(-rows // 8) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, rows, count)] * 2,
        output_dtypes=[mx.uint32, mx.float32],
    )
