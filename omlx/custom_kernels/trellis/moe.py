# SPDX-License-Identifier: Apache-2.0
"""Trellis routed-expert MoE blocks (top-k experts plus an optional shared expert).

Decode (up to ``DECODE_ROWS`` rows) runs two dependent launches: ``gate_up``
writes each row's output-rotated gate+up partial sums per expert slot and K
split (plus the shared-gate logit), and ``down`` sums them, applies the activation and
the expert's input rotation in every threadgroup and stores the slot's weighted
contribution; the last threadgroup of each row block to finish (counted in the
zero-filled tail of the ``down`` output) adds the residual and the
contributions in slot order. With router logits instead of expert indices,
``gate_up`` also selects the top-k experts: one threadgroup per row stores the
selection and its scores for ``down``, and every expert threadgroup recomputes
the expert it serves. On tensor-unit GPUs ``decode`` of several rows rotates the
inputs and the outputs in launches of their own and decodes an expert once for up to
``SHARE_ROWS`` rows that take it, with the arithmetic of one row, where a row reads
enough weights (``SHARE_MIN_BYTES``).
Prefill rotates each token row once, sorts the (token, expert) pairs by expert,
and runs one gather GEMM each for gate+up (reading token rows through the
sorted pairs) and down over tiles of one expert's rows; the shared expert is
expert ``NE`` in the pair list. With ``a8`` both read their rotated rows as int8
(``gemm.quantize_rows``) and multiply them by the code bytes (``GEMM_A8``).
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from functools import cache

import mlx.core as mx

from ...patches import live_rows
from ...patches.qwen35_moe_router import TOPK_HEADER
from ..nax import is_nax_available
from ..nax_tiles import NAX_TILE_HEADER
from . import codes, gemm, gemv

logger = logging.getLogger(__name__)

DECODE_ROWS = 64
NAX_DECODE_ROWS = 32
SHARE_MIN_BYTES = 60_000_000
# 4 is slower from 6 rows on. With 5, rows come out wrong (M4 and M5 Ultra, macOS 27.2).
SHARE_ROWS = 3
_SHARED_MATCH: dict[tuple, bool] = {}

# The transforms' factor on a row scale, a literal so that no launch waits for a buffer.
_NORM = "".join(
    f"ROT == {rot} ? {(1 / math.sqrt(128) / math.sqrt(rot)).hex()}f : "
    for rot in (128, 256, 512, 1024, 2048, 4096)
)
NORM = f"    constexpr float NORM = {_NORM}0.0f;\n"


def decode_rows() -> int:
    """Maximum token rows dispatched to the decode kernel."""
    return NAX_DECODE_ROWS if is_nax_available() else DECODE_ROWS


SIZES = NORM + r"""
    constexpr int TR = 8;
    constexpr int T = 256;
    constexpr int ROWS = 128;
    constexpr int NB = W / 4 - 4;
    #define BWORDG(tp, i, gw) (((const device uint*)((tp) + (4 + ((i) >> 2)) * (gw)))[(i) & 3])
    constexpr int NSPLIT = K / KR;
    constexpr int MI = (KR + 511) / 512;
    constexpr int W4 = W / 4;
    constexpr int W4S = WS / 4;
    constexpr int NBS = W4S - 4;
    constexpr int PPT = KR / 256;
    constexpr int NSB = ROT / KR;
    constexpr int M8 = KR / 8;
    constexpr int MPT = (M8 + T - 1) / T;
    constexpr int NBLK = N / ROWS;
"""

POSITION = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    int tg = int(threadgroup_position_in_grid.x);
    const int M = int(mrows[0]);
"""

HEAD = SIZES + r"""    threadgroup float xs[KR];
    threadgroup half xh[KR];
    threadgroup float zp[ROWS];
    threadgroup float xsum_t;
""" + POSITION

SHGATE = r"""
            const device bfloat* xr = x + size_t(tg) * K;
            float acc = 0.0f;
            for (int k = int(tid); k < K; k += T) acc += float(xr[k]) * float(gw[k]);
            acc = simd_sum(acc);
            if (lane == 0u) zp[sg] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float t = 0.0f;
                for (int i = 0; i < T / 32; ++i) t += zp[i];
                y[size_t(M) * NSEL * NSPLIT * N + tg] = t;
            }
"""

GU_SHGATE = (
    "    if (HAS_SH) {\n        if (tg < M) {\n"
    + SHGATE
    + "            return;\n        }\n        tg -= M;\n    }\n"
)

GU_ROUTE = r"""
    if (tg < M) {
        if (sg == 0u)
            omlx_router_topk<LT, NE>::template write<TOPK>(logits + size_t(tg) * NE, lane, inds + tg * TOPK, scores + tg * TOPK);
        if (HAS_SH) {
""" + SHGATE + "        }\n        return;\n    }\n    tg -= M;\n"

SPLIT = r"""    const int k0 = split * KR;
    const int rbase = (k0 / ROT) * ROT;
    const int kh = (k0 - rbase) / KR;
"""

SELECT = (
    r"""
    const int row = tg % M;
    const int rest0 = tg / M;
    const int split = rest0 % NSPLIT;
    const int rest = rest0 / NSPLIT;
    const int blk = rest % NBLK;
    const int s = rest / NBLK;
    const bool sh = HAS_SH && s == NSEL - 1;
    const uint e = sh ? 0u : idx[row * TOPK + s];
    const device uint4* wp = (const device uint4*)(sh ? wsh : w) + size_t(e) * (size_t(N / 16) * (K / 16) * W4);
    const uint ei = sh ? uint(NE) : e;
    const device float* rsp = sh ? rssh : rs + size_t(e) * N;
    const device uint* osp = os + size_t(ei) * (N / 32);
    ISP_XP
"""
    + SPLIT
    + r"""    const int tr = int(sg);
    const int R = blk * TR + tr;
    const device uint4* tbase = wp + size_t(R) * (K / 16) * (sh ? W4S : W4) + (k0 >> 9) * ((sh ? W4S : W4) * 32) + lane;
"""
)

GU_ISP = r"""const auto isp = isg;
    const device bfloat* xp0 = x + size_t(row) * K;"""

DN_ISP = r"""const device uint* isp = isx + size_t(ei) * (K / 32);"""

FWHT_TAIL = r"""
        #pragma unroll
        for (int hh = 1; hh < PPT; hh <<= 1) {
            #pragma unroll
            for (int r = 0; r < PPT; ++r) {
                if ((r & hh) == 0) {
                    const float a = u[r], b = u[r + hh];
                    u[r] = a + b;
                    u[r + hh] = a - b;
                }
            }
        }
        #pragma unroll
        for (uint dl = 1; dl < 32u; dl <<= 1) {
            const bool up = (lane & dl) != 0u;
            #pragma unroll
            for (int r = 0; r < PPT; ++r) {
                const float y2 = simd_shuffle_xor(u[r], dl);
                u[r] = up ? y2 - u[r] : u[r] + y2;
            }
        }
        #pragma unroll
        for (int r = 0; r < PPT; ++r) xs[jl + r] = u[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        float o[MPT][8];
        #pragma unroll
        for (int mi = 0; mi < MPT; ++mi) {
            const int m = int(tid) + mi * T;
            if (m < M8) {
                #pragma unroll
                for (int g = 0; g < 8; ++g) o[mi][g] = xs[g * M8 + m];
                #pragma unroll
                for (int hh = 1; hh < 8; hh <<= 1) {
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        if ((g & hh) == 0) {
                            const float a = o[mi][g], b = o[mi][g + hh];
                            o[mi][g] = a + b;
                            o[mi][g + hh] = a - b;
                        }
                    }
                }
                #pragma unroll
                for (int g = 0; g < 8; ++g) xh[g * M8 + m] = half(o[mi][g] * (1.0f / 64.0f));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""

GU_ROT_HEAD = r"""
    {
        float u[PPT];
        const int jl = (int(tid) >> 5) * M8 + int(lane) * PPT;
        #pragma unroll
        for (int r = 0; r < PPT; ++r) u[r] = 0.0f;
        #pragma unroll
        for (int sb = 0; sb < NSB; ++sb) {
            const int j0 = rbase + sb * KR + jl;
            const uint sbits = isp[j0 >> 5] >> (j0 & 31);
            const uint nb = popcount(uint(kh & sb)) & 1u;
            const device uint* xq = (const device uint*)(xp0 + j0);
            #pragma unroll
            for (int r2 = 0; r2 < PPT / 2; ++r2) {
                const uint p = xq[r2];
                const float v0 = as_type<float>(p << 16), v1 = as_type<float>(p & 0xFFFF0000u);
                u[2 * r2] += (((sbits >> (2 * r2)) & 1u) ^ nb) ? -v0 : v0;
                u[2 * r2 + 1] += (((sbits >> (2 * r2 + 1)) & 1u) ^ nb) ? -v1 : v1;
            }
        }
        if (tid == 0) xsum_t = float(KR) * u[0];
"""

DN_ACT = """float g = 0.0f, uu = 0.0f;
                for (int sp = 0; sp < NSPG; ++sp) {
                    g += hp[sp * (2 * K) + j0 + r];
                    uu += hp[sp * (2 * K) + K + j0 + r];
                }
                const float hv = act(g, uu);"""

DN_HP = "const device float* hp = h + (size_t(row) * NSEL + s) * NSPG * (2 * K);"

DN_ROT_HEAD = r"""
    {
        float u[PPT];
        const int jl = (int(tid) >> 5) * M8 + int(lane) * PPT;
        DN_HP
        #pragma unroll
        for (int r = 0; r < PPT; ++r) u[r] = 0.0f;
        #pragma unroll
        for (int sb = 0; sb < NSB; ++sb) {
            const int j0 = rbase + sb * KR + jl;
            const uint sbits = isp[j0 >> 5] >> (j0 & 31);
            const uint nb = popcount(uint(kh & sb)) & 1u;
            #pragma unroll
            for (int r = 0; r < PPT; ++r) {
                VALUE
                u[r] += (((sbits >> r) & 1u) ^ nb) ? -hv : hv;
            }
        }
        if (tid == 0) xsum_t = float(KR) * u[0];
""".replace("VALUE", DN_ACT).replace("DN_HP", DN_HP)

ROT_SMALL = r"""
    {
        constexpr int VPL = ROT / 32;
        float part = 0.0f;
        for (int b = int(sg); sg < uint(T / 32) && b < KR / ROT; b += T / 32) {
            const int j0 = rbase + b * ROT + int(lane) * VPL;
            const uint sbits = isp[j0 >> 5] >> (j0 & 31);
            float u[VPL];
            #pragma unroll
            for (int r = 0; r < VPL; ++r) {
                VALUE
                u[r] = ((sbits >> r) & 1u) ? -hv : hv;
            }
            part += float(ROT) * u[0];
            #pragma unroll
            for (int hh = 1; hh < VPL; hh <<= 1) {
                #pragma unroll
                for (int r = 0; r < VPL; ++r) {
                    if ((r & hh) == 0) {
                        const float a = u[r], c2 = u[r + hh];
                        u[r] = a + c2;
                        u[r + hh] = a - c2;
                    }
                }
            }
            #pragma unroll
            for (uint dl = 1; dl < 32u; dl <<= 1) {
                const bool up = (lane & dl) != 0u;
                #pragma unroll
                for (int r = 0; r < VPL; ++r) {
                    const float y2 = simd_shuffle_xor(u[r], dl);
                    u[r] = up ? y2 - u[r] : u[r] + y2;
                }
            }
            #pragma unroll
            for (int r = 0; r < VPL; ++r) xh[j0 - rbase + r] = half(u[r] * (1.0f / 64.0f));
        }
        if (lane == 0u) xs[sg] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float t = 0.0f;
            for (int q = 0; q < T / 32; ++q) t += xs[q];
            xsum_t = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

GU_ROT_SMALL = ROT_SMALL.replace("VALUE", "const float hv = float(xp0[j0 + r]);")

DN_ROT_SMALL = f"    {DN_HP}\n" + ROT_SMALL.replace("VALUE", DN_ACT)

PRE_Z = r"""
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float centre = sh ? CENTRE_S : CENTRE;
    if (sg != 0u) return;
    const int rb = 4 * int(lane);
    const int row0 = blk * ROWS + rb;
    float z[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) z[q] = (64.0f * zp[rb + q] * 16777216.0f - centre * xsum_t) * (rsp[row0 + q] * NORM);
    fwht128_simd(z, lane);
    const uint sbb = (osp[row0 >> 5] >> (row0 & 31)) & 15u;
"""

GU_TAIL = r"""
    #pragma unroll
    for (int q = 0; q < 4; ++q) z[q] = ((sbb >> q) & 1u) ? -z[q] : z[q];
    *((device float4*)(y + ((size_t(row) * NSEL + s) * NSPLIT + split) * N + row0)) = float4(z[0], z[1], z[2], z[3]);
"""

DN_TAIL = r"""
    float wgt;
    if (sh) {
        const float gl = h[size_t(M) * NSEL * NSPG * (2 * K) + row];
        wgt = 1.0f / (1.0f + metal::precise::exp(-gl));
    } else {
        wgt = float(scores[row * TOPK + s]);
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) z[q] = (((sbb >> q) & 1u) ? -z[q] : z[q]) * wgt;
    *((device bfloat4*)(y + (size_t(row) * NSEL + s) * N + row0)) = bfloat4(float4(z[0], z[1], z[2], z[3]));
"""

DN_PARTS_TAIL = DN_TAIL.replace(
    "*((device bfloat4*)(y + (size_t(row) * NSEL + s) * N + row0)) = bfloat4(float4(z[0], z[1], z[2], z[3]));",
    "*((device float4*)(y + ((size_t(row) * NSEL + s) * NSPLIT + split) * N + row0)) = float4(z[0], z[1], z[2], z[3]);",
)

DN_SUM_TAIL = DN_TAIL.replace(
    "*((device bfloat4*)(y + (size_t(row) * NSEL + s) * N + row0)) = bfloat4(float4(z[0], z[1], z[2], z[3]));",
    r"""float4 v = float4(z[0], z[1], z[2], z[3]);
    if (NSPLIT == 1) v = float4(bfloat4(v));
    device float* scratch = (device float*)(y + size_t(M) * N);
    device coherent(device) float4* parts = (device coherent(device) float4*)(scratch + ((M * NBLK + 3) & ~3));
    const size_t prow = size_t(row) * NSEL * NSPLIT;
    parts[((prow + s * NSPLIT + split) * N + row0) / 4] = v;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    simdgroup_barrier(mem_flags::mem_device);
    uint old = 0u;
    if (lane == 0u) old = atomic_fetch_add_explicit((device atomic_uint*)scratch + row * NBLK + blk, 1u, memory_order_relaxed);
    old = simd_broadcast(old, 0);
    if (old != uint(NSEL * NSPLIT - 1)) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    const size_t o = size_t(row) * N + row0;
    float4 a = HAS_RES ? float4(float(res[o]), float(res[o + 1]), float(res[o + 2]), float(res[o + 3])) : float4(0.0f);
    for (int j = 0; j < NSEL * NSPLIT; ++j) a += parts[((prow + j) * N + row0) / 4];
    y[o] = OT(a.x);
    y[o + 1] = OT(a.y);
    y[o + 2] = OT(a.z);
    y[o + 3] = OT(a.w);""",
)

SHARED_X = (
    r"""
    const int row = tg / NSPLIT, split = tg % NSPLIT;
    const auto isp = isg;
    const device bfloat* xp0 = x + size_t(row) * K;
    if (HAS_SH && split == 0) {
"""
    + SHGATE.replace("x + size_t(tg) * K", "xp0").replace(
        "y[size_t(M) * NSEL * NSPLIT * N + tg]", "sgl[row]"
    )
    + "    }\n"
    + SPLIT
)

SHARED_Z = r"""
// 128 rows from row0 of one output of SHARED_DECODE, four a lane, rotated back with their signs.
inline float4 shared_rows(const device float* z, const device uint* os, int row0, uint lane) {
    const uint at = uint(row0) + 4 * lane, signs = os[at >> 5] >> (at & 31u);
    float v[4] = {z[at], z[at + 1], z[at + 2], z[at + 3]};
    fwht128_simd(v, lane);
    #pragma unroll
    for (int q = 0; q < 4; ++q) v[q] = ((signs >> q) & 1u) ? -v[q] : v[q];
    return float4(v[0], v[1], v[2], v[3]);
}
"""

SHARED_H = (
    r"""
    const int row = tg / NSPLIT / NSEL, s = tg / NSPLIT % NSEL, split = tg % NSPLIT;
"""
    + SPLIT
    + r"""    const bool sh = HAS_SH && s == NSEL - 1;
    const uint ei = sh ? uint(NE) : idx[row * TOPK + s];
    const device uint* isp = isx + size_t(ei) * (K / 32);
    const device uint* osp = os + size_t(ei) * (GU / 32);
    const device float* zp0 = sh ? zsh + size_t(row) * NSPG * GU : z + (size_t(row) * TOPK + s) * NSPG * GU;
    // The inputs from rbase on that this split's rotation reads: all K in the small one.
    constexpr bool SMALL = ROT < 512;
    constexpr int SPAN = SMALL ? K : ROT;
    threadgroup float span[SMALL ? 1 : SPAN];
    threadgroup float* acted = SMALL ? xs : span;
    for (int b = int(sg) * 128; b < SPAN; b += int(simdgroups_per_threadgroup) * 128) {
        float4 g = 0.0f, u = 0.0f;
        for (int sp = 0; sp < NSPG; ++sp) {
            g += shared_rows(zp0 + size_t(sp) * GU, osp, rbase + b, lane);
            if (GU > K) u += shared_rows(zp0 + size_t(sp) * GU, osp, GU - K + rbase + b, lane);
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) acted[b + 4 * int(lane) + q] = ACT;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
)

STORE_ROTATED = r"""
    for (int i = int(tid); i < KR; i += T) xd[size_t(tg) * KR + i] = xh[i];
    if (tid == 0) xsd[tg] = xsum_t;
"""

SHARED_DECODE = NORM + r"""
    constexpr int W4 = W / 4, NB = W4 - 4, NSPLIT = K / KR, MI = (KR + 511) / 512;
    constexpr int PARTS = SH ? 4 : 1;
    #define BWORDG(tp, i, gw) (((const device uint*)((tp) + (4 + ((i) >> 2)) * (gw)))[(i) & 3])
    const uint lane = thread_index_in_simdgroup;
    const bool g4 = (lane & 16u) != 0u, g3 = (lane & 8u) != 0u;
    const int M = int(mrows[0]);
    const int units = SH ? (M + SHARE - 1) / SHARE : M * TOPK;
    const int unit = int(threadgroup_position_in_grid.x) % units;
    const int rest = int(threadgroup_position_in_grid.x) / units;
    const int split = rest / PARTS % NSPLIT, R = rest / PARTS / NSPLIT;
    const int it0 = rest % PARTS * (4 / PARTS) * MI, it1 = it0 + 4 / PARTS * MI;
    const uint e = SH ? 0u : idx[unit];
    uint takers = 0u;
    if (SH) {
        takers = ((1u << min(SHARE, M - unit * SHARE)) - 1u) << (unit * SHARE);
    } else {
        const uint own = 1u << (unit / TOPK);
        for (int k = int(lane); k < M * TOPK; k += 32)
            if (idx[k] == e) takers |= 1u << (k / TOPK);
        takers = simd_or(takers);
        if (popcount(takers & (own - 1u)) % SHARE != 0u) return;
        takers &= ~(own - 1u);
    }
    const int n = min(int(popcount(takers)), SHARE);
    int in[SHARE], out[SHARE];
    for (int mt = 0; mt < n; ++mt) {
        const int row = int(ctz(takers));
        takers &= takers - 1u;
        const int s = SH ? TOPK : int(simd_min(int(lane) < TOPK && idx[row * TOPK + int(lane)] == e ? lane : 31u));
        in[mt] = (DN ? row * NSEL + s : row) * NSPLIT + split;
        out[mt] = (SH ? row : row * TOPK + s) * NSPLIT + split;
    }
    const device float* rsp = rs + size_t(e) * N + R * 16;
    const device uint4* tbase = (const device uint4*)w + (size_t(e) * (N / 16) + R) * (size_t(K / 16) * W4) + (split * KR >> 9) * (W4 * 32) + lane;
    uint4 cn = uint4(0u);
    uint pn = 0u, en[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    #define FETCH(next) { \
        const int g1 = (next) / MI, m1 = (next) % MI; \
        const int gw = REM > 0 && m1 == MI - 1 ? REM : 32; \
        if (gw == 32 || int(lane) < REM) { \
            const device uint4* tp = tbase + m1 * (W4 * 32); \
            cn = tp[g1 * gw]; \
            pn = NB > 0 ? BWORDG(tp, g1 == 0 ? 4 * NB - 1 : NB * g1 - 1, gw) : tp[((g1 + 3) & 3) * gw].w; \
            for (int i = 0; i < NB; ++i) en[i] = BWORDG(tp, NB * g1 + i, gw); \
        } \
    }
    FETCH(it0)
"""

SHARED_DECODE_ROWS = (
    r"""
    if (n == ROWS) {
        constexpr int MT = ROWS;
        float a4[MT * 4];
        #pragma unroll
        for (int i = 0; i < MT * 4; ++i) a4[i] = 0.0f;
        for (int it = it0; it < it1; ++it) {
            const int g = it / MI, m = it % MI;
            const uint4 c = cn;
            const uint pv = pn;
            uint e[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) e[i] = en[i];
            if (it + 1 < it1) FETCH(it + 1)
            if (REM == 0 || m != MI - 1 || int(lane) < REM) {
                metal::conditional_t<MT == 1, float, half> xv[MT * 16];
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const device uint4* xq = (const device uint4*)(xd + size_t(in[mt]) * KR + 16 * (32 * m + int(lane)));
                    const uint4 h0 = xq[0], h1 = xq[1];
                    const uint hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const half2 hv = as_type<half2>(hw[j]);
                        xv[mt * 16 + 2 * j] = hv.x;
                        xv[mt * 16 + 2 * j + 1] = hv.y;
                    }
                }
                group_fma(pv, c, e, xv, a4);
            }
            if (m != MI - 1) continue;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
"""
    + gemv.replace_once(
        gemv.REDUCE_QUADS,
        "zp[ZROW * ROWS + tr * 16 + 4 * g + int((lane >> 3) & 3u)] = r1;",
        """{
                    const int o = 4 * g + int(lane >> 3);
                    z[size_t(out[mt]) * N + R * 16 + o] = (64.0f * r1 * 16777216.0f - CENTRE * xsd[in[mt]]) * (rsp[o] * NORM);
                }""",
    ).replace("ACC", "mt * 4")
    + r"""
            }
        }
    }
"""
)

SHARED_SUM = r"""
    const uint lane = thread_index_in_simdgroup;
    const int tg = int(threadgroup_position_in_grid.x);
    const int row0 = tg % (N / 128) * 128, row = tg / (N / 128);
    const size_t at = size_t(row) * N + row0 + 4 * lane;
    float4 a = float4(0.0f);
    if (HAS_RES)
        for (int q = 0; q < 4; ++q) a[q] = float(res[at + q]);
    for (int s = 0; s < NSEL; ++s) {
        const bool sh = HAS_SH && s == NSEL - 1;
        const float wgt = sh ? 1.0f / (1.0f + metal::precise::exp(-sgl[row])) : float(scores[row * TOPK + s]);
        const device float* zp0 = sh ? zsh + size_t(row) * NSPLIT * N : z + (size_t(row) * TOPK + s) * NSPLIT * N;
        const device uint* osp = os + size_t(sh ? uint(NE) : idx[row * TOPK + s]) * (N / 32);
        for (int split = 0; split < NSPLIT; ++split) {
            const float4 c = shared_rows(zp0 + size_t(split) * N, osp, row0, lane) * wgt;
            a += NSPLIT == 1 ? float4(bfloat4(c)) : c;
        }
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) y[at + q] = OT(a[q]);
"""

PLAN = r"""
    const uint P = sizes[0], TMAX = sizes[1];
    threadgroup uint scan[1024];
    const uint tid = thread_position_in_threadgroup.x;
    const int e = int(tid);
    uint lo = 0, cnt = 0;
    if (e <= NE) {
        uint a = 0, b = P;
        while (a < b) { const uint mid = (a + b) >> 1; if (int(flat[order[mid]]) < e) a = mid + 1; else b = mid; }
        lo = a;
        uint a2 = a, b2 = P;
        while (a2 < b2) { const uint mid = (a2 + b2) >> 1; if (int(flat[order[mid]]) <= e) a2 = mid + 1; else b2 = mid; }
        cnt = a2 - a;
    }
    const uint n = (cnt + BM - 1) / BM;
    scan[tid] = n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = 1; d < 1024; d <<= 1) {
        const uint v = tid >= d ? scan[tid - d] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        scan[tid] += v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint off = scan[tid] - n;
    const uint total = scan[1023];
    for (uint j = 0; j < n; ++j) {
        const uint t = off + j;
        tiles[4 * t] = uint(e);
        tiles[4 * t + 1] = lo + j * BM;
        tiles[4 * t + 2] = min(uint(BM), cnt - j * BM);
        tiles[4 * t + 3] = 0u;
    }
    for (uint t = total + tid; t < TMAX; t += 1024) {
        tiles[4 * t] = 0u; tiles[4 * t + 1] = 0u; tiles[4 * t + 2] = 0u; tiles[4 * t + 3] = 0u;
    }
    for (uint p = tid; p < P; p += 1024) inv[order[p]] = p;
"""

GEMM_SIMD = r"""
    constexpr int BM = BMT, BN = 128, BK = 32;
    constexpr int RB = BM / 8, APT = BM * BK / 128, ACT = BK / APT;
    constexpr int BKP = BK + 8;
    constexpr int W4 = W / 4, NB = W4 - 4;
    #define BWORDG(tp, i, gw) (((const device uint*)((tp) + (4 + ((i) >> 2)) * (gw)))[(i) & 3])
    threadgroup float smem[32 * BN];
    threadgroup half* Ws = (threadgroup half*)smem;
    threadgroup half* As = Ws + BN * BKP;
    threadgroup float* Cs = smem;
    threadgroup float xsr_t[BM];

    const uint lid = thread_position_in_threadgroup.x;
    const uint sgid = simdgroup_index_in_threadgroup;
    const uint slid = thread_index_in_simdgroup;
    const int tile = int(threadgroup_position_in_grid.y);
    const uint4 tt = ((const device uint4*)tiles)[tile];
    const int len = int(tt.z);
    if (len == 0) return;
    const int ex = int(tt.x), start = int(tt.y);
    const bool sh = HAS_SH && ex == NE;
    const int y_col = int(threadgroup_position_in_grid.x) * BN;
    const int dh = int(sgid) >> 1;
    const int item = (int(sgid) & 1) * 32 + int(slid);
    const int dtr = item >> 3, dtc = (item >> 2) & 1, dg = item & 3;
    const int R = y_col / 16 + dtr;
    const int tn = 32 * int(sgid);
    const int ar = int(lid) / ACT, ac = (int(lid) % ACT) * APT;
    const int prow = start + min(ar, len - 1);
    const int xrow = DN ? prow : int(order[prow]) / TOPK1;
    const device half* xg = (const device half*)x + size_t(xrow) * K + ac;
    const device uint4* wb = sh ? (const device uint4*)wsh : (const device uint4*)w + size_t(ex) * (size_t(N / 16) * (K / 16) * W4);
    const device float* rsp = sh ? rssh : rs + size_t(ex) * N;
    const device uint* osp = sh ? ossh : os + size_t(ex) * (N / 32);

    simdgroup_float8x8 Cf[RB][4];
    #pragma unroll
    for (int i = 0; i < RB; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) Cf[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k = 0; k < K; k += BK) {
        const int C = k / 16 + dtc;
        const int gw = (REM > 0 && (C >> 5) == K / 512) ? REM : 32;
        const device uint4* tp = wb + size_t(R) * (K / 16) * W4 + (C >> 5) * (W4 * 32) + (C & 31);
        const uint4 c = tp[dg * gw];
        const uint pv = NB > 0 ? BWORDG(tp, dg == 0 ? 4 * NB - 1 : NB * dg - 1, gw) : tp[((dg + 3) & 3) * gw].w;
        uint e[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) e[i] = i < NB ? BWORDG(tp, NB * dg + i, gw) : 0u;
        uint4 av;
        if (APT == 8) av = *(const device uint4*)(xg + k);
        else { const uint2 a2 = *(const device uint2*)(xg + k); av = uint4(a2.x, a2.y, 0u, 0u); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        group_store(dh, pv, c, e, Ws + (16 * dtr + 4 * dg + 2 * dh) * BKP + 16 * dtc);
        if (APT == 8) *(threadgroup uint4*)(As + ar * BKP + ac) = av;
        else *(threadgroup uint2*)(As + ar * BKP + ac) = uint2(av.x, av.y);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 Af[RB];
            simdgroup_half8x8 Bf[4];
            #pragma unroll
            for (int i = 0; i < RB; ++i) simdgroup_load(Af[i], As + (i * 8) * BKP + kk, BKP);
            #pragma unroll
            for (int j = 0; j < 4; ++j) simdgroup_load(Bf[j], Ws + (tn + j * 8) * BKP + kk, BKP, ulong2(0, 0), true);
            #pragma unroll
            for (int i = 0; i < RB; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(Cf[i][j], Af[i], Bf[j], Cf[i][j]);
        }
    }

    const float cen = cf[0];
    if (int(lid) < BM) {
        const int pr = start + min(int(lid), len - 1);
        float t = 0.0f;
        const auto xp = xsum + size_t(DN ? pr : int(order[pr]) / TOPK1) * (K / XG);
        for (int bb = 0; bb < K / XG; ++bb) t += xp[bb];
        xsr_t[lid] = t * cen;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int i = 0; i < RB; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) simdgroup_store(Cf[i][j], Cs + (i * 8) * BN + tn + j * 8, BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sb = (osp[(y_col >> 5) + (slid >> 3)] >> ((4 * slid) & 31)) & 15u;
    for (int rr = 0; rr < BM / 4; ++rr) {
        const int row = int(sgid) * (BM / 4) + rr;
        const float4 v = *(threadgroup float4*)(Cs + row * BN + 4 * slid);
        const float xr = xsr_t[row];
        float z[4] = {(v.x - xr) * (rsp[y_col + 4 * slid] * cf[2]), (v.y - xr) * (rsp[y_col + 4 * slid + 1] * cf[2]),
                      (v.z - xr) * (rsp[y_col + 4 * slid + 2] * cf[2]), (v.w - xr) * (rsp[y_col + 4 * slid + 3] * cf[2])};
        fwht128_simd(z, slid);
        if (row >= len) continue;
        const int p = start + row;
        float wgt = 1.0f;
        if (DN) {
            const int o = int(order[p]);
            const int t = o / TOPK1, j = o % TOPK1;
            wgt = (HAS_SH && j == TOPK1 - 1) ? 1.0f / (1.0f + metal::precise::exp(-sgl[t])) : float(scores[t * (TOPK1 - HAS_SH) + j]);
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) z[q] = (((sb >> q) & 1u) ? -z[q] : z[q]) * wgt;
        device uint* o = (device uint*)(y + size_t(p) * N + y_col + 4 * slid);
        o[0] = f2bf(z[0]) | (f2bf(z[1]) << 16);
        o[1] = f2bf(z[2]) | (f2bf(z[3]) << 16);
    }
"""

GEMM_NAX = r"""
    using namespace omlx_nax;
    constexpr int BM = BMT, BN = 128, BK = 64, WM = BM / 16, WN = 4 / WM;
    constexpr int BKP = BK + 8;
    constexpr int SM = BM / WM, SN = BN / WN, SK = 32;
    constexpr int TM = SM / 16, TN = SN / 16, TK = SK / 16;
    constexpr int W4 = W / 4, NB = W4 - 4;
    #define BWORDG(tp, i, gw) (((const device uint*)((tp) + (4 + ((i) >> 2)) * (gw)))[(i) & 3])
    threadgroup float smem[BN * BKP / 2 > 32 * BN ? BN * BKP / 2 : 32 * BN];
    threadgroup half* Ws = (threadgroup half*)smem;
    threadgroup float* Cs = smem;
    threadgroup float xsr_t[BM];

    const uint lid = thread_position_in_threadgroup.x;
    const uint sgid = simdgroup_index_in_threadgroup;
    const uint slid = thread_index_in_simdgroup;
    const int tile = int(threadgroup_position_in_grid.y);
    const uint4 tt = ((const device uint4*)tiles)[tile];
    const int len = int(tt.z);
    if (len == 0) return;
    const int ex = int(tt.x), start = int(tt.y);
    const bool sh = HAS_SH && ex == NE;
    const int y_col = int(threadgroup_position_in_grid.x) * BN;
    const int dtr = int(lid) >> 4, dtc = (int(lid) >> 2) & 3, dg = int(lid) & 3;
    const int R = y_col / 16 + dtr;
    const short tm = SM * (int(sgid) / WN), tn = SN * (int(sgid) % WN);
    const device half* xa = (const device half*)x + size_t(start + tm) * K;
    const device half* xrow[DN ? 1 : TM][2];
    if (!DN) {
        const short2 fc = BaseNAXFrag::get_coord();
        for (short i = 0; i < TM; ++i)
            for (short r = 0; r < 2; ++r) {
                const int pr = start + min(int(tm) + i * 16 + fc.y + 8 * r, len - 1);
                xrow[i][r] = (const device half*)x + size_t(order[pr] / TOPK1) * K + fc.x;
            }
    }
    const device uint4* wb = sh ? (const device uint4*)wsh : (const device uint4*)w + size_t(ex) * (size_t(N / 16) * (K / 16) * W4);
    const device float* rsp = sh ? rssh : rs + size_t(ex) * N;
    const device uint* osp = sh ? ossh : os + size_t(ex) * (N / 32);

    NAXTile<float, TM, TN> Dtile;
    Dtile.clear();
    for (int k = 0; k < K; k += BK) {
        const int C = k / 16 + dtc;
        const int gw = (REM > 0 && (C >> 5) == K / 512) ? REM : 32;
        const device uint4* tp = wb + size_t(R) * (K / 16) * W4 + (C >> 5) * (W4 * 32) + (C & 31);
        const uint4 c = tp[dg * gw];
        const uint pv = NB > 0 ? BWORDG(tp, dg == 0 ? 4 * NB - 1 : NB * dg - 1, gw) : tp[((dg + 3) & 3) * gw].w;
        uint e[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) e[i] = i < NB ? BWORDG(tp, NB * dg + i, gw) : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Metal: always taken, but without this branch the compiler makes the loop slower.
        if (lid < 128) group_store(pv, c, e, Ws + (16 * dtr + 4 * dg) * BKP + 16 * dtc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tm) >= len) continue;
        OMLX_NAX_NO_UNROLL
        for (int kk1 = 0; kk1 < BK; kk1 += SK) {
            NAXTile<half, TM, TK> Atile;
            NAXTile<half, TN, TK> Btile;
            volatile int compiler_barrier;
            if (DN) {
                Atile.load(xa + k + kk1, K);
            } else {
                OMLX_NAX_UNROLL
                for (short i = 0; i < TM; ++i) {
                    OMLX_NAX_UNROLL
                    for (short j = 0; j < TK; ++j) {
                        thread auto& fa = Atile.frag_at(i, j);
                        OMLX_NAX_UNROLL
                        for (short r = 0; r < 2; ++r) {
                            const half4 v = *(const device half4*)(xrow[i][r] + k + kk1 + j * 16);
                            fa[r * 4] = v.x;
                            fa[r * 4 + 1] = v.y;
                            fa[r * 4 + 2] = v.z;
                            fa[r * 4 + 3] = v.w;
                        }
                    }
                }
            }
            Btile.template load<half, BKP, 1>(Ws + tn * BKP + kk1);
            tile_matmad_nax(Dtile, Atile, metal::bool_constant<false>{}, Btile, metal::bool_constant<true>{});
            (void)compiler_barrier;
        }
    }

    const float cen = cf[0];
    if (int(lid) < BM) {
        float t = 0.0f;
        const int pr = DN ? start + int(lid) : int(order[start + min(int(lid), len - 1)]) / TOPK1;
        const auto xp = xsum + size_t(pr) * (K / XG);
        for (int bb = 0; bb < K / XG; ++bb) t += xp[bb];
        xsr_t[lid] = t * cen;
    }
    for (int part = 0; part < WM && part * SM < len; ++part) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sgid) / WN == part) {
            OMLX_NAX_UNROLL
            for (short i = 0; i < TM; ++i) {
                OMLX_NAX_UNROLL
                for (short j = 0; j < TN; ++j) {
                    const thread auto& fr = Dtile.frag_at(i, j);
                    OMLX_NAX_UNROLL
                    for (short e = 0; e < 8; ++e) {
                        const short2 sc = BaseNAXFrag::get_coord();
                        const int r = i * 16 + sc.y + (e >> 2) * 8, cc = tn + j * 16 + sc.x + (e & 3);
                        Cs[r * BN + cc] = (fr[e] - xsr_t[tm + r]) * (rsp[y_col + cc] * cf[2]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint sb = (osp[(y_col >> 5) + (slid >> 3)] >> ((4 * slid) & 31)) & 15u;
        for (int rr = 0; rr < SM / 4; ++rr) {
            const int r = int(sgid) * (SM / 4) + rr;
            const float4 v = *(threadgroup float4*)(Cs + r * BN + 4 * slid);
            float z[4] = {v.x, v.y, v.z, v.w};
            fwht128_simd(z, slid);
            const int row = part * SM + r;
            if (row >= len) continue;
            const int p = start + row;
            float wgt = 1.0f;
            if (DN) {
                const int o = int(order[p]);
                const int t = o / TOPK1, j = o % TOPK1;
                wgt = (HAS_SH && j == TOPK1 - 1) ? 1.0f / (1.0f + metal::precise::exp(-sgl[t])) : float(scores[t * (TOPK1 - HAS_SH) + j]);
            }
            #pragma unroll
            for (int q = 0; q < 4; ++q) z[q] = (((sb >> q) & 1u) ? -z[q] : z[q]) * wgt;
            device uint* o = (device uint*)(y + size_t(p) * N + y_col + 4 * slid);
            o[0] = f2bf(z[0]) | (f2bf(z[1]) << 16);
            o[1] = f2bf(z[2]) | (f2bf(z[3]) << 16);
        }
    }
"""


def _between(source: str, start: str, end: str) -> str:
    a = source.index(start)
    return source[a : source.index(end, a)]


GEMM_A8 = (
    r"""
    using namespace omlx_nax;
    constexpr int BM = 32, BN = 128, BK = 64, BKP = BK + 8;
    constexpr int W4 = W / 4, NB = W4 - 4;
    #define BWORDG(tp, i, gw) (((const device uint*)((tp) + (4 + ((i) >> 2)) * (gw)))[(i) & 3])
    threadgroup float Cs[BM * BN];
    threadgroup int8_t* Ws = (threadgroup int8_t*)Cs;
    threadgroup float xsr_t[BM];
"""
    + _between(GEMM_NAX, "    const uint lid =", "    const short tm =")
    + r"""
    const short2 fc = BaseNAXFrag::get_coord();
    const int tn = 32 * int(sgid);
    int xrow[4];
    const device uint4* xq[4];
    OMLX_NAX_UNROLL
    for (int r = 0; r < 4; ++r) {
        const int pr = start + min(8 * r + fc.y, len - 1);
        xrow[r] = DN ? pr : int(order[pr]) / TOPK1;
        xq[r] = (const device uint4*)(x + size_t(xrow[r]) * K + 4 * fc.x);
    }
    const threadgroup char4* wq = (const threadgroup char4*)(Ws + (tn + fc.y) * BKP) + fc.x;
"""
    + _between(
        GEMM_NAX, "    const device uint4* wb =", "    NAXTile<float, TM, TN> Dtile;"
    )
    + r"""
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    using CA = metal::remove_addrspace_t<decltype(ct_a)>;
    using CB = metal::remove_addrspace_t<decltype(ct_b)>;
    auto acc0 = op.template get_destination_cooperative_tensor<CA, CB, int32_t>();
    auto acc1 = op.template get_destination_cooperative_tensor<CA, CB, int32_t>();
    float sums[2][16];
    OMLX_NAX_UNROLL
    for (int i = 0; i < 16; ++i) {
        acc0[i] = acc1[i] = 0;
        sums[0][i] = sums[1][i] = 0.0f;
    }
"""
    + _between(
        GEMM_NAX,
        "    for (int k = 0; k < K; k += BK) {",
        "        if (int(tm) >= len) continue;",
    )
    + r"""
        uint4 rows[4];
        OMLX_NAX_UNROLL
        for (int r = 0; r < 4; ++r) rows[r] = xq[r][k / 16];
        OMLX_NAX_UNROLL
        for (int s = 0; s < 4; s += 2) {
            OMLX_NAX_UNROLL
            for (int q = 0; q < 8; ++q) {
                const char4 v = wq[(q % 4) * (2 * BKP) + s + q / 4];
                OMLX_NAX_UNROLL
                for (int j = 0; j < 4; ++j) ct_b[4 * q + j] = v[j];
            }
            OMLX_NAX_UNROLL
            for (int h = 0; h < 2; ++h) {
                OMLX_NAX_UNROLL
                for (int q = 0; q < 4; ++q) {
                    const char4 v = as_type<char4>(rows[2 * h + q % 2][s + q / 2]);
                    OMLX_NAX_UNROLL
                    for (int j = 0; j < 4; ++j) ct_a[4 * q + j] = v[j];
                }
                if (h == 0) op.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc1);
            }
        }
        if ((k + BK) % XG != 0) continue;
        float scale[4];
        OMLX_NAX_UNROLL
        for (int r = 0; r < 4; ++r) scale[r] = xs[size_t(xrow[r]) * (K / XG) + k / XG];
        OMLX_NAX_UNROLL
        for (int i = 0; i < 16; ++i) {
            sums[0][i] = fma(float(acc0[i]), scale[(i / 4) % 2], sums[0][i]);
            sums[1][i] = fma(float(acc1[i]), scale[2 + (i / 4) % 2], sums[1][i]);
            acc0[i] = acc1[i] = 0;
        }
    }

"""
    + _between(GEMM_NAX, "    const float cen =", "    for (int part = 0;")
    + r"""
    threadgroup_barrier(mem_flags::mem_threadgroup);
    OMLX_NAX_UNROLL
    for (int i = 0; i < 32; ++i) {
        const int r = 16 * (i / 16) + fc.y + 8 * ((i / 4) % 2), cc = tn + 16 * ((i / 8) % 2) + fc.x + i % 4;
        Cs[r * BN + cc] = (sums[i / 16][i % 16] - xsr_t[r]) * (rsp[y_col + cc] * cf[2]);
    }
    constexpr int SM = BM, part = 0;
    {
"""
    + GEMM_NAX[GEMM_NAX.rindex("        threadgroup_barrier(") :]
)

ACT_ROTATE_512 = r"""
    const uint lane = thread_index_in_simdgroup;
    const int p = int(threadgroup_position_in_grid.x) * 4 + int(simdgroup_index_in_threadgroup);
    if (p >= int(sizes[0])) return;
    const int ex = int(flat[order[p]]);
    const device uint* isp = isx + size_t(ex) * (K / 32);
    const device bfloat* gp = gu + size_t(p) * (2 * K) + 16 * lane;
    const uint sbits = isp[lane >> 1] >> ((lane & 1u) * 16u);
    float v[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float g = float(gp[j]), u = float(gp[K + j]);
        const float h = act(g, u);
        v[j] = ((sbits >> j) & 1u) ? -h : h;
    }
    fwht16(v);
    #pragma unroll
    for (uint dl = 1; dl < 32u; dl <<= 1) {
        const bool up = (lane & dl) != 0u;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float t = simd_shuffle_xor(v[j], dl);
            v[j] = up ? t - v[j] : v[j] + t;
        }
    }
    const float sc = rsqrt(float(K));
    device half* op = (device half*)y + size_t(p) * K + 16 * lane;
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const half hv = half(v[j] * sc);
        op[j] = hv;
        s += float(hv);
    }
    s = simd_sum(s);
    if (lane == 0) xsumo[p] = s;
"""

ACT_ROTATE = r"""
    constexpr int T = ROT / 16;
    constexpr int G = ROT / 512;
    threadgroup float xs[ROT];
    threadgroup float csum[T / 32][G];
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int m = int(threadgroup_position_in_grid.x);
    const int b = int(threadgroup_position_in_grid.y);
    const int rb = b * ROT;
    const int ex = int(flat[order[m]]);
    const device uint* isp = isx + size_t(ex) * (K / 32);
    const device bfloat* gp = gu + size_t(m) * (2 * K) + rb + int(tid) * 16;
    device half* om = (device half*)y + size_t(m) * K + rb;
    const uint sbits = (isp[(rb + int(tid) * 16) >> 5] >> ((tid & 1u) * 16u)) & 0xFFFFu;
    float v[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float hv = act(float(gp[j]), float(gp[K + j]));
        v[j] = ((sbits >> j) & 1u) ? -hv : hv;
    }
""" + gemm.ROTATE[gemm.ROTATE.index("    fwht16(v);") :]

ACT_ROTATE_SMALL = r"""
    constexpr int T = ROT / 16;
    const uint tid = thread_position_in_grid.x % T;
    const int block = int(thread_position_in_grid.x / T);
    const int m = block / (K / ROT), b = block % (K / ROT);
    const int rb = b * ROT;
    const int ex = int(flat[order[m]]);
    const device uint* isp = isx + size_t(ex) * (K / 32);
    const device bfloat* gp = gu + size_t(m) * (2 * K) + rb + int(tid) * 16;
    device half* om = (device half*)y + size_t(m) * K + rb;
    const uint sbits = (isp[(rb + int(tid) * 16) >> 5] >> ((tid & 1u) * 16u)) & 0xFFFFu;
    float v[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float hv = act(float(gp[j]), float(gp[K + j]));
        v[j] = ((sbits >> j) & 1u) ? -hv : hv;
    }
""" + gemm.ROTATE_SMALL[gemm.ROTATE_SMALL.index("    fwht16(v);") :]

PREFILL_COMBINE = r"""
    const uint i = thread_position_in_grid.x * 4;
    const uint t = i / N, j = i % N;
    float4 a = float4(float(res[i]), float(res[i + 1]), float(res[i + 2]), float(res[i + 3]));
    #pragma unroll
    for (int k = 0; k < TOPK1; ++k) a += float4(*((const device bfloat4*)(c + size_t(inv[t * TOPK1 + k]) * N + j)));
    y[i] = bfloat(a.x);
    y[i + 1] = bfloat(a.y);
    y[i + 2] = bfloat(a.z);
    y[i + 3] = bfloat(a.w);
"""

_KERNELS: dict = {}
_METAL_TYPE = {mx.bfloat16: "bfloat", mx.float16: "half", mx.float32: "float"}


def _kernel(name: str, **kw):
    if name not in _KERNELS:
        _KERNELS[name] = mx.fast.metal_kernel(name=name, **kw)
    return _KERNELS[name]


def _shared_constants(source: str) -> str:
    return re.sub(r"\bNB\b", "NBS", re.sub(r"\bW4\b", "W4S", source))


_UNGATED_READS = (
    (
        DN_ACT,
        """float g = 0.0f;
                for (int sp = 0; sp < NSPG; ++sp) g += hp[sp * K + j0 + r];
                const float hv = act(g);""",
    ),
    (", u = float(gp[K + j]);", ";"),
    ("act(g, u)", "act(g)"),
    ("act(float(gp[j]), float(gp[K + j]))", "act(float(gp[j]))"),
    ("(2 * K)", "K"),
)


def _gated(activation: tuple) -> bool:
    return activation[0] != "relu2"


def _gate_up_reads(source: str, activation: tuple) -> str:
    if _gated(activation):
        return source
    for gated, ungated in _UNGATED_READS:
        source = source.replace(gated, ungated)
    return source


def _activation(activation: tuple) -> str:
    kind, *params = activation
    literals = [f"{float(v)!r}f" for v in params]
    if kind == "relu2":
        (scale,) = literals
        c = f"metal::max({scale} * metal::precise::tanh(g / {scale}), 0.0f)"
        return f"inline float act(float g) {{ const float c = {c}; return c * c; }}\n"
    if kind == "silu" and not literals:
        body = "return g / (1.0f + metal::precise::exp(-g)) * u;"
    elif kind == "silu":
        (lim,) = literals
        body = (
            f"const float gc = metal::min(g, {lim}), uc = metal::clamp(u, -{lim}, {lim}); "
            "return gc / (1.0f + metal::precise::exp(-gc)) * uc;"
        )
    else:
        beta, linear = literals
        body = (
            f"return {beta} * metal::precise::tanh(g / {beta}) / (1.0f + metal::precise::exp(-g)) "
            f"* ({linear} * metal::precise::tanh(u / {linear}));"
        )
    return "inline float act(float g, float u) { " + body + " }\n"


_TAILS = {
    "gu": GU_TAIL,
    "gu_route": GU_TAIL,
    "dn": DN_TAIL,
    "dn_parts": DN_PARTS_TAIL,
    "dn_sum": DN_SUM_TAIL,
}


def _decode_body(mode: str, mixed: bool, small: bool) -> str:
    gu = mode.startswith("gu")
    select = SELECT.replace("ISP_XP", GU_ISP if gu else DN_ISP)
    if mode == "gu_route":
        select = gemv.replace_once(
            select,
            "idx[row * TOPK + s]",
            "omlx_router_topk<LT, NE>::nth(logits + size_t(row) * NE, lane, s)",
        )
    if small:
        rot = GU_ROT_SMALL if gu else DN_ROT_SMALL
    else:
        rot = (GU_ROT_HEAD if gu else DN_ROT_HEAD) + FWHT_TAIL
    rows = {"gu": GU_SHGATE, "gu_route": GU_ROUTE}.get(mode, "")
    main = gemv.PREFETCH + rot + gemv.MAIN_1
    return HEAD + rows + select + _by_code(main, mixed) + PRE_Z + _TAILS[mode]


def _by_code(main: str, mixed: bool) -> str:
    if not mixed:
        return main
    main_s = re.sub(r"(?<!\w)group_fma\(", "group_fma_s(", _shared_constants(main))
    return "    if (sh) {\n" + main_s + "    } else {\n" + main + "    }\n"


def _gemm_source(source: str) -> str:
    a = source.index("    for (int k = 0; k < K; k += BK) {")
    b = source.index("    const float cen = cf[0];")
    loop = source[a:b]
    loop_s = re.sub(r"(?<!\w)group_store\(", "group_store_s(", _shared_constants(loop))
    loop_s = loop_s.replace("wb +", "wbs +")
    head = source[:a].replace(
        "    constexpr int W4 = W / 4, NB = W4 - 4;",
        "    constexpr int W4 = W / 4, NB = W4 - 4;\n    constexpr int W4S = WS / 4, NBS = W4S - 4;",
    )
    head += "    const device uint4* wbs = (const device uint4*)wsh;\n"
    tail = source[b:].replace(
        "const float cen = cf[0];", "const float cen = sh ? cf[1] : cf[0];", 1
    )
    return (
        head + "    if (sh) {\n" + loop_s + "    } else {\n" + loop + "    }\n" + tail
    )


def _renamed(source: str, name: str) -> str:
    return source.replace(f"inline void {name}(", f"inline void {name}_s(", 1)


@cache
def _gemm_kernel(code: str, shared_code: str, nax: bool, a8: bool = False):
    def store(name):
        if a8:
            return codes.group_to_bytes(name, 72)
        return codes.group_to_threadgroup(name, 72 if nax else 40, not nax)

    header = (NAX_TILE_HEADER if nax else "") + codes.HELPERS + store(code)
    source = GEMM_A8 if a8 else GEMM_NAX if nax else GEMM_SIMD
    if shared_code != code:
        header += "\n" + _renamed(store(shared_code), "group_store")
        source = _gemm_source(source)
    return mx.fast.metal_kernel(
        name=f"omlx_trellis_moe_gemm_{'a8' if a8 else 'nax' if nax else 'simd'}_{code}_{shared_code}",
        input_names=[
            "w",
            "wsh",
            "x",
            "xsum",
            "rs",
            "rssh",
            "os",
            "ossh",
            "cf",
            "tiles",
            "order",
            "scores",
            "sgl",
            *(["xs"] if a8 else []),
        ],
        output_names=["y"],
        header=header,
        source=source,
    )


_TG = "int(threadgroup_position_in_grid.x)"
_M = "int(mrows[0])"
_LIVE_ROW = {
    "gu": f"(HAS_SH && {_TG} < {_M} ? {_TG} : ({_TG} - (HAS_SH ? {_M} : 0)) % {_M})",
    "gu_route": f"({_TG} < {_M} ? {_TG} : ({_TG} - {_M}) % {_M})",
    "dn": f"{_TG} % {_M}",
}


def _launch_rows(launch) -> int:
    t = dict(launch["template"])
    lead = int("LT" in t or (t["HAS_SH"] and "NSPG" not in t))
    per_row = lead + t["NSEL"] * (t["N"] // 128) * (t["K"] // t["KR"])
    return launch["grid"][0] // 256 // per_row


@cache
def _decode_kernel(
    mode: str,
    code: str,
    shared_code: str,
    activation=("silu",),
    small=False,
    fused_act=False,
):
    mixed = shared_code != code
    body = (
        _gate_up_reads(_decode_body(mode, mixed, small), activation)
        .replace("CENTRE_S", codes.centre_literal(shared_code))
        .replace("CENTRE", codes.centre_literal(code))
    )
    if fused_act:
        if mode.startswith("gu"):
            body = gemv.replace_once(
                body,
                "y[size_t(M) * NSEL * NSPLIT * N + tg] = t;",
                "y[size_t(M) * NSEL * NSPLIT * N + tg] = bfloat(t);",
            )
            body = gemv.replace_once(
                body,
                "*((device float4*)(y + ((size_t(row) * NSEL + s) * NSPLIT + split) * N + row0)) = float4(z[0], z[1], z[2], z[3]);",
                "#pragma unroll\n    for (int q = 0; q < 4; ++q) z[q] = act(z[q]);\n    *((device bfloat4*)(y + ((size_t(row) * NSEL + s) * NSPLIT + split) * N + row0)) = bfloat4(float4(z[0], z[1], z[2], z[3]));",
            )
        else:
            body = gemv.replace_once(
                body,
                "const device float* hp = h + (size_t(row) * NSEL + s) * NSPG * K;",
                "const device bfloat* hp = h + (size_t(row) * NSEL + s) * K;",
            )
            body = gemv.replace_once(
                body,
                "float g = 0.0f;\n                for (int sp = 0; sp < NSPG; ++sp) g += hp[sp * K + j0 + r];\n                const float hv = act(g);",
                "const float hv = float(hp[j0 + r]);",
            )
    header = codes.HELPERS + _activation(activation) + codes.group_fma(code, 1)
    if mixed:
        header += _renamed(codes.group_fma(shared_code, 1), "group_fma")
    outputs, weights = ["y"], ["w", "rs", "rssh", "os"]
    if mode == "gu":
        inputs = [*weights, "wsh", "isg", "x", "idx", "gw", "mrows"]
    elif mode == "gu_route":
        inputs = [*weights, "wsh", "isg", "x", "logits", "gw", "mrows"]
        outputs += ["inds", "scores"]
        header += TOPK_HEADER
    else:
        inputs = [*weights, "isx", "wsh", "h", "idx", "scores", "mrows"]
        inputs += ["res"] if mode == "dn_sum" else []
    return live_rows.kernel(
        row=_LIVE_ROW.get(mode, _LIVE_ROW["dn"]),
        rows=_launch_rows,
        name=f"omlx_trellis_moe_{mode}_{code}_{shared_code}_{_tag(activation)}{'_s' if small else ''}{'_fa' if fused_act else ''}",
        input_names=inputs,
        output_names=outputs,
        header=header,
        source=body,
    )


def _tag(activation: tuple) -> str:
    return "_".join(str(v).replace(".", "p") for v in activation)


@cache
def _shared_rotate_kernel(gu: bool, activation: tuple, small: bool):
    if gu:
        select, inputs = SHARED_X, ["x", "isg", "gw", "mrows"]
        rot = GU_ROT_SMALL if small else GU_ROT_HEAD + FWHT_TAIL
    else:
        act = "act(g[q], u[q])" if _gated(activation) else "act(g[q])"
        select = SHARED_H.replace("ACT", act)
        inputs = ["zsh", "z", "os", "isx", "idx", "mrows"]
        rot = DN_ROT_SMALL.replace("xs[", "zp[") if small else DN_ROT_HEAD + FWHT_TAIL
        rot = rot.replace(DN_HP, "")
        rot = rot.replace(DN_ACT, "const float hv = acted[j0 - rbase + r];")
    return mx.fast.metal_kernel(
        name=f"omlx_trellis_moe_shared_{'x' if gu else 'h'}_{_tag(activation)}{'_s' if small else ''}",
        input_names=inputs,
        output_names=["xd", "xsd"] + ["sgl"] * gu,
        header=codes.HELPERS + SHARED_Z + _activation(activation),
        source=HEAD + select + rot + STORE_ROTATED,
    )


@cache
def _shared_decode_kernel(code: str):
    header, source = codes.HELPERS, SHARED_DECODE
    for rows in range(1, SHARE_ROWS + 1):
        name = f"group_fma{rows}("
        header += codes.group_fma(code, rows).replace("group_fma(", name) + "\n"
        body = SHARED_DECODE_ROWS.replace("group_fma(", name)
        source += re.sub(r"\bROWS\b", str(rows), body)
    return mx.fast.metal_kernel(
        name=f"omlx_trellis_moe_shared_decode_{code}",
        input_names=["w", "rs", "xd", "xsd", "idx", "mrows"],
        output_names=["z"],
        header=header,
        source=source.replace("CENTRE", codes.centre_literal(code)),
    )


@cache
def _act_rotate_kernel(activation: tuple, kind: str):
    source = {"512": ACT_ROTATE_512, "small": ACT_ROTATE_SMALL, "blocks": ACT_ROTATE}
    names = ["gu", "order", "flat", "isx"] + (["sizes"] if kind == "512" else [])
    return mx.fast.metal_kernel(
        name=f"omlx_trellis_moe_act_rotate_{kind}_{_tag(activation)}",
        input_names=names,
        output_names=["y", "xsumo"],
        header=codes.HELPERS + _activation(activation),
        source=_gate_up_reads(source[kind], activation),
    )


def _one_expert_view(a: mx.array) -> mx.array:
    view = a[:1]
    mx.eval(view)
    return view


@dataclass
class Experts:
    """Stacked trellis matrices [E, N, K] of one projection kind.

    ``words`` [E, n_words] uint32 in ``codes.repack`` order, ``rscale``
    [E, N] float32 row scales with the code unit folded in, ``osign``
    [E, N / 32] and ``isign`` [K / 32] (shared by all experts) or [E, K / 32]
    sign bits."""

    words: mx.array
    rscale: mx.array
    osign: mx.array
    isign: mx.array


@dataclass
class Shared:
    """The shared expert's stacked gate+up [2I, H] (its one input projection
    [I, H] under a non-gated activation) and down [H, I] matrices."""

    gate_up_words: mx.array
    gate_up_rscale: mx.array
    gate_up_osign: mx.array
    down_words: mx.array
    down_rscale: mx.array
    down_osign: mx.array
    down_isign: mx.array
    gate_weight: mx.array


class MoEBlock:
    """``residual + moe(x)`` for a routed MoE block whose experts are trellis coded.

    Row scales carry the code unit. ``shared`` is a gated shared expert, or None
    for a block without one in the launches; it may use another code than the
    routed experts. ``activation`` is ``("silu",)``, ``("silu", limit)`` (gate
    at most ``limit``, up within ``[-limit, limit]``), ``("situ", beta,
    linear_beta)`` or the non-gated ``("relu2", scale)``,
    ``max(scale * tanh(g / scale), 0) ** 2`` of ``inter`` gate_up rows per expert.
    ``slots`` returns each selected expert's output instead of the weighted sum."""

    def __init__(
        self,
        code,
        shared_code,
        hidden,
        inter,
        top_k,
        gate_up: Experts,
        down: Experts,
        shared: Shared | None = None,
        activation: tuple = ("silu",),
    ):
        n_experts = gate_up.words.shape[0]
        if hidden % 128 or inter % 128:
            raise ValueError(
                f"trellis MoE supports hidden sizes and expert widths that are multiples "
                f"of 128, got {hidden} and {inter}"
            )
        if n_experts >= 1024 or down.isign.shape != (n_experts, inter // 32):
            raise ValueError(
                f"trellis MoE needs fewer than 1024 experts with one input sign vector each for down, got "
                f"{n_experts} experts and down signs {tuple(down.isign.shape)}"
            )
        self.n_gu = inter * (2 if _gated(activation) else 1)
        if gate_up.rscale.shape[-1] != self.n_gu:
            raise ValueError(
                f"trellis MoE with the {activation[0]} activation reads {self.n_gu} "
                f"gate_up rows per expert, got {gate_up.rscale.shape[-1]}"
            )
        self.has_sh = shared is not None
        self.code = code
        self.shared_code = shared_code if self.has_sh else code
        self.activation = tuple(activation)
        self.hidden, self.inter, self.top_k = hidden, inter, top_k
        self.nsel = top_k + self.has_sh
        self.n_experts = n_experts
        self.rot_gu, self.rot_dn = min(hidden & -hidden, 4096), min(
            inter & -inter, 4096
        )
        self.kr = hidden if hidden % 512 else min(1024, self.rot_gu)
        self.kr_dn = inter if inter % 512 else min(2048, self.rot_dn)
        self.v_gu, self.v_dn = _one_expert_view(gate_up.words), _one_expert_view(
            down.words
        )
        self.os_gu, self.os_dn, self.isg, self.is_dn = (
            gate_up.osign,
            down.osign,
            gate_up.isign,
            down.isign,
        )
        decode_scale = 1 / math.sqrt(128)
        self.rs_gu, self.rs_dn = gate_up.rscale, down.rscale
        osd_gu, osd_dn = [self.os_gu.reshape(-1)], [self.os_dn.reshape(-1)]
        isd_dn = [self.is_dn.reshape(-1)]
        if self.has_sh:
            self.wsh_gu, self.wsh_dn = shared.gate_up_words, shared.down_words
            self.ossh_gu, self.ossh_dn = shared.gate_up_osign, shared.down_osign
            self.gw = shared.gate_weight.reshape(-1).astype(mx.bfloat16)
            self.rssh_gu, self.rssh_dn = shared.gate_up_rscale, shared.down_rscale
            osd_gu.append(self.ossh_gu)
            osd_dn.append(self.ossh_dn)
            isd_dn.append(shared.down_isign)
        else:
            self.wsh_gu, self.wsh_dn = self.v_gu, self.v_dn
            self.ossh_gu, self.ossh_dn = self.os_gu, self.os_dn
            self.gw = mx.zeros((1,), dtype=mx.bfloat16)
            self.rssh_gu, self.rssh_dn = self.rs_gu, self.rs_dn
        weights = [self.v_gu, self.v_dn]
        weights += [self.wsh_gu, self.wsh_dn] if self.has_sh else []
        self._row_bytes = sum(w.nbytes for w in weights)
        self.osd_gu = mx.concatenate(osd_gu)
        self.osd_dn = mx.concatenate(osd_dn)
        self.isd_dn = mx.concatenate(isd_dn)
        self.nax = is_nax_available()
        pair = (code, self.shared_code)
        centres = [codes.threadgroup_centre(c, halves=not self.nax) for c in pair]
        self.cf_prefill = mx.array([*centres, decode_scale], mx.float32)
        centres = [codes.CENTRE[c] - 128.0 for c in pair]
        self.cf_a8 = mx.array([*centres, decode_scale], mx.float32)
        self._tmpl_gu = self._tmpl(hidden, self.kr, self.rot_gu, self.n_gu)
        self._tmpl_dn = self._tmpl(inter, self.kr_dn, self.rot_dn, hidden) + [
            ("NSPG", hidden // self.kr)
        ]
        self._gu_fused_act = (
            not _gated(self.activation) and self.hidden == self.kr and not self.has_sh
        )
        names = (
            "os_gu",
            "os_dn",
            "isg",
            "is_dn",
            "wsh_gu",
            "wsh_dn",
            "ossh_gu",
            "ossh_dn",
            "gw",
            "rs_gu",
            "rs_dn",
            "rssh_gu",
            "rssh_dn",
            "osd_gu",
            "osd_dn",
            "isd_dn",
        )
        for name in names:
            setattr(self, name, mx.contiguous(getattr(self, name)))
        mx.eval(
            *(getattr(self, name) for name in names),
            self.cf_prefill,
            self.cf_a8,
        )

    def _bm(self, m: int) -> int:
        if not self.nax:
            return 32 if m * self.top_k >= 48 * self.n_experts else 16
        return 64 if m * self.top_k >= 64 * self.n_experts else 32

    def _tmpl(self, k, kr, rot, n):
        return [
            ("K", k),
            ("KR", kr),
            ("ROT", rot),
            ("REM", k // 16 % 32),
            ("N", n),
            ("W", codes.SPEC[self.code]["W"]),
            ("WS", codes.SPEC[self.shared_code]["W"]),
            ("NSEL", self.nsel),
            ("HAS_SH", int(self.has_sh)),
            ("TOPK", self.top_k),
            ("NE", self.n_experts),
        ]

    def _shares_rows(self, rows: int) -> bool:
        return (
            self.nax
            and 1 < rows <= 32
            and rows * self._row_bytes >= SHARE_MIN_BYTES
            and not self._gu_fused_act
            and not live_rows.active(rows)
        )

    def _shared_matches(self, inds, x_type, scores_type, dtype) -> bool:
        key = (*self._tmpl_gu, *self._tmpl_dn, self.code, self.shared_code)
        key += (self.activation, inds.dtype, x_type, scores_type, dtype)
        if key not in _SHARED_MATCH:
            rows, k = 2 * SHARE_ROWS - 1, self.top_k
            x = mx.sin(mx.arange(rows * self.hidden)).astype(x_type)
            x = x.reshape(rows, self.hidden)
            turned = (mx.arange(k) + mx.arange(rows)[:, None]) % k
            args = (x, inds.reshape(-1)[turned], mx.ones((rows, k), scores_type), x)
            want = self._each_row(*args, dtype)
            # All rows take the same experts, so each count leaves a group of another size.
            same = [
                mx.array_equal(self._shared(*(a[:n] for a in args), dtype), want[:n])
                for n in range(SHARE_ROWS + 1, rows + 1)
            ]
            _SHARED_MATCH[key] = mx.all(mx.stack(same)).item()
            if not _SHARED_MATCH[key]:
                logger.warning(
                    "Trellis experts %s/%s: the kernels that decode an expert once "
                    "for several rows are off, their result differs on this machine",
                    self.code,
                    self.shared_code,
                )
        return _SHARED_MATCH[key]

    def _shared_launch(self, down, rotated, inds, rows) -> list[mx.array]:
        """The products of the shared expert's rows and of the routed slots, still rotated."""
        if down:
            k, kr, n, rot = self.inter, self.kr_dn, self.hidden, self.rot_dn
            routed, shared = (self.v_dn, self.rs_dn), (self.wsh_dn, self.rssh_dn)
        else:
            k, kr, n, rot = self.hidden, self.kr, self.n_gu, self.rot_gu
            routed, shared = (self.v_gu, self.rs_gu), (self.wsh_gu, self.rssh_gu)
        kinds = [(routed, self.code, 0, rows * self.top_k, rows * self.top_k)]
        if self.has_sh:
            kinds += [(shared, self.shared_code, 1, rows, -(-rows // SHARE_ROWS) * 4)]
        outputs = []
        for weights, code, sh, slots, tasks in kinds:
            outputs += _shared_decode_kernel(code)(
                inputs=[*weights, *rotated, inds, gemv.int_input(rows)],
                template=[
                    ("K", k),
                    ("KR", kr),
                    ("ROT", rot),
                    ("REM", k // 16 % 32),
                    ("N", n),
                    ("W", codes.SPEC[code]["W"]),
                    ("NSEL", self.nsel),
                    ("TOPK", self.top_k),
                    ("NE", self.n_experts),
                    ("SHARE", SHARE_ROWS),
                    ("SH", sh),
                    ("DN", int(down)),
                ],
                grid=(tasks * (k // kr) * (n // 16) * 32, 1, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(slots * (k // kr) * n,)],
                output_dtypes=[mx.float32],
            )
        return [outputs[-1], outputs[0]]

    def _shared(self, x, inds, scores, residual, dtype, beside=None) -> mx.array:
        h, rows = self.hidden, x.size // self.hidden
        count, slots = gemv.int_input(rows), rows * self.nsel
        split_gu, split_dn = h // self.kr, self.inter // self.kr_dn
        *rotated, sgl = _shared_rotate_kernel(True, ("silu",), self.rot_gu < 512)(
            inputs=[x, self.isg, self.gw, count],
            template=self._tmpl_gu,
            grid=(rows * split_gu * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows * h,), (rows * split_gu,), (rows,)],
            output_dtypes=[mx.float16, mx.float32, mx.float32],
        )
        zsh, z = self._shared_launch(False, rotated, inds, rows)
        if beside is not None:
            z = mx.depends(z, beside)
        # The small rotation uses the first 8 SIMD groups, turning gate+up back all of them.
        threads = 1024 if self.rot_dn < 512 else 256
        rotated = _shared_rotate_kernel(False, self.activation, self.rot_dn < 512)(
            inputs=[zsh, z, self.osd_gu, self.isd_dn, inds, count],
            template=self._tmpl_dn + [("GU", self.n_gu)],
            grid=(slots * split_dn * threads, 1, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[(slots * self.inter,), (slots * split_dn,)],
            output_dtypes=[mx.float16, mx.float32],
        )
        zsh, z = self._shared_launch(True, rotated, inds, rows)
        res = x if residual is None else residual
        return _kernel(
            "omlx_trellis_moe_shared_sum",
            input_names=["zsh", "z", "os", "idx", "scores", "sgl", "res"],
            output_names=["y"],
            header=codes.HELPERS + SHARED_Z,
            source=SHARED_SUM,
        )(
            inputs=[zsh, z, self.osd_dn, inds, scores, sgl, res],
            template=[
                ("N", h),
                ("NSPLIT", split_dn),
                ("NSEL", self.nsel),
                ("HAS_SH", int(self.has_sh)),
                ("TOPK", self.top_k),
                ("NE", self.n_experts),
                ("HAS_RES", int(residual is not None)),
                ("OT", dtype),
            ],
            grid=(rows * h // 4, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[dtype],
        )[0]

    def _gate_up(self, x, route, mode="gu") -> list[mx.array]:
        h, n, kr = self.hidden, self.n_gu, self.kr
        rows, nsel, sh = x.size // h, self.nsel, int(self.has_sh)
        routed = mode == "gu_route"
        fused = self._gu_fused_act
        lead = rows * int(self.has_sh or routed)
        picks = [(rows, self.top_k)] * 2 if routed else []
        return _decode_kernel(
            mode,
            self.code,
            self.shared_code,
            self.activation if fused else ("silu",),
            small=self.rot_gu < 512,
            fused_act=fused,
        )(
            inputs=[
                self.v_gu,
                self.rs_gu,
                self.rssh_gu,
                self.osd_gu,
                self.wsh_gu,
                self.isg,
                x,
                route,
                self.gw,
                gemv.int_input(rows),
            ],
            template=self._tmpl_gu + ([("LT", route.dtype)] if routed else []),
            grid=((lead + rows * nsel * (n // 128) * (h // kr)) * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows * nsel * (h // kr) * n + rows * sh,)] + picks,
            output_dtypes=[mx.bfloat16 if fused else mx.float32]
            + ([mx.uint32, route.dtype] if routed else []),
        )

    def _down(self, mode, parts, inds, scores, rows, extra=(), **launch):
        nsplit = self.inter // self.kr_dn
        return _decode_kernel(
            mode,
            self.code,
            self.shared_code,
            self.activation,
            self.rot_dn < 512,
            fused_act=self._gu_fused_act,
        )(
            inputs=[
                self.v_dn,
                self.rs_dn,
                self.rssh_dn,
                self.osd_dn,
                self.isd_dn,
                self.wsh_dn,
                parts,
                inds,
                scores,
                gemv.int_input(rows),
                *extra,
            ],
            grid=(rows * self.nsel * (self.hidden // 128) * nsplit * 256, 1, 1),
            threadgroup=(256, 1, 1),
            **launch,
        )[0]

    def contributions(self, x, inds, scores, beside) -> mx.array:
        """Arrays [M, parts, hidden] that add up in order to what ``decode`` returns for M
        bf16 rows ``x``. ``beside`` is launched with the gate+up decode."""
        rows = x.size // self.hidden
        if self._shares_rows(rows) and self._shared_matches(
            inds, x.dtype, scores.dtype, x.dtype
        ):
            return self._shared(x, inds, scores, None, x.dtype, beside)[:, None]
        return self._contributions(x, inds, scores)

    def _contributions(self, x, inds, scores) -> mx.array:
        rows, nsplit = x.size // self.hidden, self.inter // self.kr_dn
        (parts,) = self._gate_up(x, inds)
        shape = (rows, self.nsel * nsplit, self.hidden)
        return self._down(
            "dn" if nsplit == 1 else "dn_parts",
            parts,
            inds,
            scores,
            rows,
            template=self._tmpl_dn,
            output_shapes=[(math.prod(shape),)],
            output_dtypes=[mx.bfloat16 if nsplit == 1 else mx.float32],
        ).reshape(shape)

    def _summed(self, x, parts, inds, scores, residual, dtype) -> mx.array:
        h, rows = self.hidden, x.size // self.hidden
        nsplit = self.inter // self.kr_dn
        floats = (rows * h // 128 + 3) // 4 * 4 + rows * self.nsel * nsplit * h
        extra = -(-4 * floats // (dtype.size * h))
        y = self._down(
            "dn_sum",
            parts,
            inds,
            scores,
            rows,
            (x if residual is None else residual,),
            template=self._tmpl_dn
            + [("HAS_RES", int(residual is not None)), ("OT", dtype)],
            output_shapes=[(rows + extra, h)],
            output_dtypes=[dtype],
            init_value=0,
        )
        return mx.as_strided(y, x.shape)

    def decode(self, x, inds, scores, residual, dtype=mx.bfloat16):
        """Rows of ``x`` [M, hidden] (M <= ``DECODE_ROWS``), ``inds`` / ``scores`` [M, top_k].

        A row names an expert at most once. The output has ``dtype``. With
        ``residual`` None it holds only the expert contributions."""
        if self._shares_rows(x.size // self.hidden) and self._shared_matches(
            inds, x.dtype, scores.dtype, dtype
        ):
            return self._shared(x, inds, scores, residual, dtype)
        return self._each_row(x, inds, scores, residual, dtype)

    def _each_row(self, x, inds, scores, residual, dtype) -> mx.array:
        (parts,) = self._gate_up(x, inds)
        return self._summed(x, parts, inds, scores, residual, dtype)

    def routed(self, x, logits, residual):
        """``residual + moe(x)`` for bf16 rows ``x`` [..., hidden] (at most
        ``DECODE_ROWS``) routed by their bf16 router ``logits`` [..., NE].

        Each row takes the experts and scores ``qwen35_moe_router.softmax_topk_row``
        gives for its logits, selected inside the gate+up launch."""
        rows = x.size // self.hidden
        if rows == 0:
            return mx.zeros(x.shape, x.dtype)
        parts, inds, scores = self._gate_up(x, logits, "gu_route")
        return self._summed(x, parts, inds, scores, residual, x.dtype)

    def _operand(self, rows, sums, group, a8) -> list[mx.array]:
        if a8:
            rows, scale, sums = gemm.quantize_rows(rows, group)
            return [rows, sums, scale]
        return [rows, sums]

    def _prefill_contributions(self, x, inds, scores, a8=False):
        h, i, e = self.hidden, self.inter, self.n_experts
        m, t1 = x.shape[0], self.nsel
        bm = 32 if a8 else self._bm(m)
        cols = [inds.astype(mx.uint32)]
        if self.has_sh:
            cols.append(mx.full((m, 1), e, dtype=mx.uint32))
        flat = mx.concatenate(cols, axis=1).reshape(-1)
        sgl = (x @ self.gw).astype(mx.float32) if self.has_sh else self.cf_prefill
        p = m * t1
        pad = 128
        order = mx.argsort(flat).astype(mx.uint32)
        tmax = (p + bm - 1) // bm + e + 1
        sizes = gemv.int_input(p, tmax)
        tiles, inv = _kernel(
            "omlx_trellis_moe_plan",
            input_names=["order", "flat", "sizes"],
            output_names=["tiles", "inv"],
            source=PLAN,
        )(
            inputs=[order, flat, sizes],
            template=[("NE", e), ("BM", bm)],
            grid=(1024, 1, 1),
            threadgroup=(1024, 1, 1),
            output_shapes=[(tmax * 4,), (p,)],
            output_dtypes=[mx.uint32, mx.uint32],
        )
        ro = self.rot_gu
        xr, xs = gemm.rotate_kernel(ro < 512)(
            inputs=[x.view(mx.uint16), self.isg],
            template=[("K", h), ("ROT", ro)],
            **gemm.rotation_launch(m, h, ro),
            output_shapes=[(m, h), (m * (h // min(ro, 512)),)],
            output_dtypes=[mx.float16, mx.float32],
        )
        gemm_k = _gemm_kernel(self.code, self.shared_code, self.nax, a8)
        cf = self.cf_a8 if a8 else self.cf_prefill
        group = min(ro, 512)
        xr, xs, *scale = self._operand(xr, xs, group, a8)
        common = [
            ("W", codes.SPEC[self.code]["W"]),
            ("WS", codes.SPEC[self.shared_code]["W"]),
            ("NE", e),
            ("HAS_SH", int(self.has_sh)),
            ("TOPK1", t1),
            ("BMT", bm),
        ]
        (gu,) = gemm_k(
            inputs=[
                self.v_gu,
                self.wsh_gu,
                xr,
                xs,
                self.rs_gu,
                self.rssh_gu,
                self.os_gu,
                self.ossh_gu,
                cf,
                tiles,
                order,
                scores,
                sgl,
                *scale,
            ],
            template=[("N", self.n_gu), ("K", h), ("DN", 0)]
            + [("REM", h // 16 % 32), ("XG", group)]
            + common,
            grid=(self.n_gu // 128 * 128, tmax, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(p, self.n_gu)],
            output_dtypes=[mx.uint16],
        )
        rd = self.rot_dn
        args = [gu.view(mx.bfloat16), order, flat, self.isd_dn]
        group = min(rd, 512)
        outputs = [(p + pad, i), ((p + pad) * (i // group),)]
        if i == 512:
            hr, hs = _act_rotate_kernel(self.activation, "512")(
                inputs=args + [sizes],
                template=[("K", i), ("NE", e), ("HAS_SH", int(self.has_sh))],
                grid=((p + 3) // 4 * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=outputs,
                output_dtypes=[mx.float16, mx.float32],
            )
        else:
            hr, hs = _act_rotate_kernel(
                self.activation, "small" if rd < 512 else "blocks"
            )(
                inputs=args,
                template=[
                    ("K", i),
                    ("ROT", rd),
                    ("NE", e),
                    ("HAS_SH", int(self.has_sh)),
                ],
                **gemm.rotation_launch(p, i, rd),
                output_shapes=outputs,
                output_dtypes=[mx.float16, mx.float32],
            )
        hr, hs, *scale = self._operand(hr, hs, group, a8)
        (contrib,) = gemm_k(
            inputs=[
                self.v_dn,
                self.wsh_dn,
                hr,
                hs,
                self.rs_dn,
                self.rssh_dn,
                self.os_dn,
                self.ossh_dn,
                cf,
                tiles,
                order,
                scores,
                sgl,
                *scale,
            ],
            template=[("N", h), ("K", i), ("DN", 1)]
            + [("REM", i // 16 % 32), ("XG", group)]
            + common,
            grid=(h // 128 * 128, tmax, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(p, h)],
            output_dtypes=[mx.uint16],
        )
        return contrib.view(mx.bfloat16), inv

    def prefill(self, x, inds, scores, residual, dtype=mx.bfloat16, a8=False):
        """Any number of rows: ``x`` [M, hidden], ``inds`` / ``scores`` [M, top_k].

        The output has ``dtype``. ``a8`` multiplies the rows as int8."""
        contrib, inv = self._prefill_contributions(x, inds, scores, a8)
        return self.combine(residual, contrib, inv, self.nsel, dtype)

    @staticmethod
    def combine(residual, contrib, inv, nsel, dtype):
        m, h = residual.shape
        out = _METAL_TYPE[dtype]
        (y,) = _kernel(
            f"omlx_trellis_moe_prefill_combine_{out}",
            input_names=["res", "c", "inv"],
            output_names=["y"],
            source=PREFILL_COMBINE.replace("bfloat(a.", f"{out}(a."),
        )(
            inputs=[residual, contrib, inv],
            template=[("N", h), ("TOPK1", nsel)],
            grid=(m * h // 4, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(m, h)],
            output_dtypes=[dtype],
        )
        return y

    def __call__(self, x, inds, scores, residual=None, a8=False):
        rows = x.size // self.hidden
        dtype = x.dtype
        if rows == 0:
            return mx.zeros(x.shape, dtype)
        x, scores = x.astype(mx.bfloat16), scores.astype(mx.bfloat16)
        if rows <= decode_rows():
            return self.decode(x, inds, scores, residual, dtype)
        res = mx.zeros_like(x) if residual is None else residual
        return self.prefill(
            x.reshape(rows, self.hidden),
            inds.reshape(rows, -1),
            scores.reshape(rows, -1),
            res.reshape(rows, self.hidden),
            dtype,
            a8,
        ).reshape(x.shape)

    def slots(self, x, inds):
        """``x [..., hidden]``, ``inds [..., top_k]`` -> each expert's output ``[..., top_k, hidden]``."""
        h, k = self.hidden, self.top_k
        rows = x.size // h
        if rows == 0:
            return mx.zeros((*inds.shape, h), x.dtype)
        flat_x = x.reshape(rows, h).astype(mx.bfloat16)
        flat_i = inds.reshape(rows, k).astype(mx.uint32)
        ones = mx.ones((rows, k), dtype=mx.bfloat16)
        if rows <= decode_rows():
            y = self._contributions(flat_x, flat_i, ones)
            if y.dtype == mx.float32:
                y = y.reshape(rows, k, -1, h).sum(axis=2)
        else:
            contrib, inv = self._prefill_contributions(flat_x, flat_i, ones)
            y = contrib[inv]
        return y.reshape(*inds.shape, h).astype(x.dtype)
