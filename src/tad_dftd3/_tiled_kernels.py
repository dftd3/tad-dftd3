# This file is part of tad-dftd3.
# SPDX-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# mypy: disable-error-code="no-untyped-def"
# (Triton kernels are typed by Triton, as `tl.constexpr` and pointers.)
"""
Triton kernels of the tiled three-body term
===========================================

The blocks of :func:`tad_dftd3.threebody.dispersion_atm` over tiles, and their
derivative by the pair factors, as one differentiable operator,
:func:`tiled_atm` (``tad_dftd3::tiled_atm``, with its backward pass
``tad_dftd3::tiled_atm_backward``), which ``torch.compile`` treats as
opaque, also with ``fullgraph=True``. Imported only by that term: Triton is
an optional dependency.

A block is ``K x K x K`` triangles ``(p, q, r)`` of three clusters ``X``,
``Y`` and ``Z``, with the pair factors of its three sides read from three
``K x K`` tiles: ``(p, q)`` from tile ``a``, ``(p, r)`` from tile ``b`` and
``(q, r)`` from tile ``jk``. The factors of a tile
are those of the tile graph (:class:`~tad_dftd3.tiles.Tiles`, ``ut``,
``gt``, ``zt``, one per tile) or of a cluster with itself (``us``, ``gs``,
``zs``, one per cluster). The kinds of block (``MODE``, static):

1. A cluster triangle, three distinct cluster points, from a decoded
   chunk of the tile graph's index (all three sides tiles).
2. Two atoms ``p < q`` in the centre cluster of a tile, one in its other
   cluster: ``a`` is the centre's own block, ``b = jk`` the tile.
3. One atom in the centre cluster, two ``q < r`` in the other: ``a = b``
   the tile, ``jk`` the other cluster's own block.
4. Three atoms ``p < q < r`` of one cluster: all three its own block.

Every triangle of atoms lies in exactly one block. Per triangle,
``e = G (U + 3/8 L) / (D U)`` with ``G = g g g``, ``D = 1 + z z z``,
``U = u u u`` and ``L`` the angular polynomial of the three ``u`` (squared
distances), with one division (in ``float64``, a division costs as much as
the rest of a triangle on GPUs with few ``float64`` units); the energy of
an atom is the sum of ``e`` over its triangles, without the factor
``s9 / 3``, which the caller applies. A pair beyond the cutoff, or with
padding, has ``g = 0``. The caller folds its damping into the factors: the
coefficient ``b`` of ``1 + b Z`` into ``z``, or a damping that is a product
over the pairs into ``g``, with ``z = 0``. Both kernels recompute each
block, so nothing per triangle is kept, and skip a block whose tiles hold
no triangle (from bit rows of the pairs with ``g != 0``).

Where the factors need a gradient, the forward pass runs the backward
kernel instead, with the energies and for a gradient of ones; the backward
pass scales those sums if its gradient is the same on every atom (as that
of a total energy is), and else runs the backward kernel again; it leaves
the sums as they are, for another backward pass of a kept graph. A backward
pass with ``create_graph=True`` (for a second derivative) runs no kernel:
autograd differentiates the same blocks in PyTorch
(:func:`tad_dftd3.threebody._kernel_energy`). The operators have no rule
for ``vmap`` nor for forward mode: the caller evaluates the blocks in
PyTorch there.

All sums are in the dtype of the factors, with atomic adds: they are not
bitwise reproducible.
"""

from __future__ import annotations

from typing import Any

import torch
import triton  # type: ignore[import-untyped,unused-ignore]
import triton.language as tl  # type: ignore[import-untyped,unused-ignore]
from tad_mctc.neighbor.triangles import Triangles
from tad_mctc.typing import Tensor

__all__ = ["tiled_atm"]


# One warp per block of 512 triangles: the most blocks at once, faster
# than two to eight warps for both kernels and dtypes (RTX 4070).
_FORWARD_WARPS = 1
_BACKWARD_WARPS = 1


@triton.jit
def _locate(
    pid,
    a_ptr,
    b_ptr,
    jk_ptr,
    x_ptr,
    y_ptr,
    z_ptr,
    MODE: tl.constexpr,
):
    """The tiles of the sides and the clusters of the atoms of block
    `pid`. For ``MODE`` 1, from the decoded chunk (its triangles only);
    for 2 and 3, `pid` is a tile, `x_ptr` and `z_ptr` its centre and other
    cluster; for 4, `pid` is a cluster."""
    if MODE == 1:
        ta = tl.load(a_ptr + pid).to(tl.int64)
        tb = tl.load(b_ptr + pid).to(tl.int64)
        tjk = tl.load(jk_ptr + pid).to(tl.int64)
        X = tl.load(x_ptr + pid).to(tl.int64)
        Y = tl.load(y_ptr + pid).to(tl.int64)
        Z = tl.load(z_ptr + pid).to(tl.int64)
    elif MODE == 2:
        X = tl.load(x_ptr + pid).to(tl.int64)
        Y = X
        Z = tl.load(z_ptr + pid).to(tl.int64)
        ta = X
        tb = pid
        tjk = pid
    elif MODE == 3:
        X = tl.load(x_ptr + pid).to(tl.int64)
        Y = tl.load(z_ptr + pid).to(tl.int64)
        Z = Y
        ta = pid
        tb = pid
        tjk = Y
    else:
        X = pid
        Y = pid
        Z = pid
        ta = pid
        tb = pid
        tjk = pid
    return ta, tb, tjk, X, Y, Z


@triton.jit
def _empty(bits_a, bits_b, bits_jk, ta, tb, tjk, K: tl.constexpr):
    """Whether a block holds no triangle with three live pairs: from bit
    rows, ``bits[t, p]`` the ``q`` with ``g[t, p, q] != 0``."""
    i = tl.arange(0, K)
    ab = tl.load(bits_a + ta * K + i).to(tl.int32)
    ac = tl.load(bits_b + tb * K + i).to(tl.int32)
    bc = tl.load(bits_jk + tjk * K + i).to(tl.int32)
    has_q = (ab[:, None] >> i[None, :]) & 1
    hit = has_q * (bc[None, :] & ac[:, None])
    return tl.max(tl.max(hit, axis=1), axis=0) == 0


@triton.jit
def _order(MODE: tl.constexpr, K: tl.constexpr):
    """The triangles of a block that are its own: all for a cluster
    triangle; ``p < q``, ``q < r`` or ``p < q < r`` where atoms share a
    cluster."""
    i = tl.arange(0, K)
    p = i[:, None, None]
    q = i[None, :, None]
    r = i[None, None, :]
    if MODE == 2:
        keep = (p < q) & (r >= 0)
    elif MODE == 3:
        keep = (q < r) & (p >= 0)
    elif MODE == 4:
        keep = (p < q) & (q < r)
    else:
        keep = (p >= 0) & (q >= 0) & (r >= 0)
    return keep


@triton.jit
def _forward_kernel(
    ut_ptr,
    gt_ptr,
    zt_ptr,
    us_ptr,
    gs_ptr,
    zs_ptr,
    bt_ptr,
    bs_ptr,
    a_ptr,
    b_ptr,
    jk_ptr,
    x_ptr,
    y_ptr,
    z_ptr,
    clusters_ptr,
    out_ptr,
    out_stride,
    K: tl.constexpr,
    MODE: tl.constexpr,
    LANES: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    ta, tb, tjk, X, Y, Z = _locate(
        pid,
        a_ptr,
        b_ptr,
        jk_ptr,
        x_ptr,
        y_ptr,
        z_ptr,
        MODE,
    )

    # the factors of each side: a tile, or a cluster's own block
    if MODE == 2 or MODE == 4:
        ua, ga, za, ba = us_ptr, gs_ptr, zs_ptr, bs_ptr
    else:
        ua, ga, za, ba = ut_ptr, gt_ptr, zt_ptr, bt_ptr
    if MODE == 4:
        ub, gb, zb, bb = us_ptr, gs_ptr, zs_ptr, bs_ptr
    else:
        ub, gb, zb, bb = ut_ptr, gt_ptr, zt_ptr, bt_ptr
    if MODE == 3 or MODE == 4:
        uc, gc, zc, bc = us_ptr, gs_ptr, zs_ptr, bs_ptr
    else:
        uc, gc, zc, bc = ut_ptr, gt_ptr, zt_ptr, bt_ptr
    if _empty(ba, bb, bc, ta, tb, tjk, K):
        return

    i = tl.arange(0, K)
    rows = i[:, None] * K + i[None, :]
    a = ta * (K * K)
    b = tb * (K * K)
    jk = tjk * (K * K)

    u1 = tl.load(ua + a + rows)[:, :, None]
    u2 = tl.load(ub + b + rows)[:, None, :]
    u3 = tl.load(uc + jk + rows)[None, :, :]
    G = (
        tl.load(ga + a + rows)[:, :, None]
        * tl.load(gb + b + rows)[:, None, :]
        * tl.load(gc + jk + rows)[None, :, :]
    )
    Zp = (
        tl.load(za + a + rows)[:, :, None]
        * tl.load(zb + b + rows)[:, None, :]
        * tl.load(zc + jk + rows)[None, :, :]
    )
    G = tl.where(_order(MODE, K), G, 0.0)
    L = (u1 + u2 - u3) * (u1 - u2 + u3) * (u2 + u3 - u1)
    U = u1 * u2 * u3
    e = G * (U + 0.375 * L) / ((1.0 + Zp) * U)

    sp = tl.sum(tl.sum(e, axis=2), axis=1)
    sq = tl.sum(tl.sum(e, axis=2), axis=0)
    sr = tl.sum(tl.sum(e, axis=1), axis=0)
    out_ptr += (pid % LANES) * out_stride  # this block's copy
    tl.atomic_add(
        out_ptr + tl.load(clusters_ptr + X * K + i), sp, sem="relaxed"
    )
    tl.atomic_add(
        out_ptr + tl.load(clusters_ptr + Y * K + i), sq, sem="relaxed"
    )
    tl.atomic_add(
        out_ptr + tl.load(clusters_ptr + Z * K + i), sr, sem="relaxed"
    )


@triton.jit
def _backward_kernel(
    ut_ptr,
    gt_ptr,
    zt_ptr,
    us_ptr,
    gs_ptr,
    zs_ptr,
    bt_ptr,
    bs_ptr,
    a_ptr,
    b_ptr,
    jk_ptr,
    x_ptr,
    y_ptr,
    z_ptr,
    clusters_ptr,
    w_ptr,
    dut_ptr,
    set_ptr,
    sxt_ptr,
    dus_ptr,
    ses_ptr,
    sxs_ptr,
    out_ptr,
    out_stride,
    K: tl.constexpr,
    MODE: tl.constexpr,
    LANES: tl.constexpr,
    ENERGY: tl.constexpr,
):
    """For the gradient `w` of the atomic energies, per pair of the three
    sides: the angular part of the derivative by ``u``, and the sums of
    ``w e`` and of ``w e Z/D`` over the pair's triangles, from which
    ``d/dg = sum(w e) / g`` and ``d/dz = -sum(w e Z/D) / z``. With
    ``ENERGY``, also the energies into `out_ptr`, as the forward kernel."""
    pid = tl.program_id(0).to(tl.int64)
    ta, tb, tjk, X, Y, Z = _locate(
        pid,
        a_ptr,
        b_ptr,
        jk_ptr,
        x_ptr,
        y_ptr,
        z_ptr,
        MODE,
    )

    if MODE == 2 or MODE == 4:
        ua, ga, za, ba = us_ptr, gs_ptr, zs_ptr, bs_ptr
        dua, sea, sxa = dus_ptr, ses_ptr, sxs_ptr
    else:
        ua, ga, za, ba = ut_ptr, gt_ptr, zt_ptr, bt_ptr
        dua, sea, sxa = dut_ptr, set_ptr, sxt_ptr
    if MODE == 4:
        ub, gb, zb, bb = us_ptr, gs_ptr, zs_ptr, bs_ptr
        dub, seb, sxb = dus_ptr, ses_ptr, sxs_ptr
    else:
        ub, gb, zb, bb = ut_ptr, gt_ptr, zt_ptr, bt_ptr
        dub, seb, sxb = dut_ptr, set_ptr, sxt_ptr
    if MODE == 3 or MODE == 4:
        uc, gc, zc, bc = us_ptr, gs_ptr, zs_ptr, bs_ptr
        duc, sec, sxc = dus_ptr, ses_ptr, sxs_ptr
    else:
        uc, gc, zc, bc = ut_ptr, gt_ptr, zt_ptr, bt_ptr
        duc, sec, sxc = dut_ptr, set_ptr, sxt_ptr
    if _empty(ba, bb, bc, ta, tb, tjk, K):
        return

    i = tl.arange(0, K)
    rows = i[:, None] * K + i[None, :]
    a = ta * (K * K)
    b = tb * (K * K)
    jk = tjk * (K * K)

    u1 = tl.load(ua + a + rows)[:, :, None]
    u2 = tl.load(ub + b + rows)[:, None, :]
    u3 = tl.load(uc + jk + rows)[None, :, :]
    G = (
        tl.load(ga + a + rows)[:, :, None]
        * tl.load(gb + b + rows)[:, None, :]
        * tl.load(gc + jk + rows)[None, :, :]
    )
    Zp = (
        tl.load(za + a + rows)[:, :, None]
        * tl.load(zb + b + rows)[:, None, :]
        * tl.load(zc + jk + rows)[None, :, :]
    )
    G = tl.where(_order(MODE, K), G, 0.0)

    wp = tl.load(w_ptr + tl.load(clusters_ptr + X * K + i))
    wq = tl.load(w_ptr + tl.load(clusters_ptr + Y * K + i))
    wr = tl.load(w_ptr + tl.load(clusters_ptr + Z * K + i))
    W = wp[:, None, None] + wq[None, :, None] + wr[None, None, :]

    x = u1 + u2 - u3
    y = u1 - u2 + u3
    c = u2 + u3 - u1
    L = x * y * c
    U = u1 * u2 * u3
    D = 1.0 + Zp

    # `G / (D U)`, and `1 / D` and `1 / U` of the derivatives, from one
    # division (multiplied last: fewer registers live, no spills)
    inv = 1.0 / (D * U)
    g_du = G * inv
    e = g_du * (U + 0.375 * L)
    we = W * e
    wx = we * (Zp * U) * inv  # w e Z / D
    base = 0.375 * W * g_du
    l_u = (L * D) * inv  # L / U

    if ENERGY:
        sp = tl.sum(tl.sum(e, axis=2), axis=1)
        sq = tl.sum(tl.sum(e, axis=2), axis=0)
        sr = tl.sum(tl.sum(e, axis=1), axis=0)
        out_ptr += (pid % LANES) * out_stride  # this block's copy
        tl.atomic_add(
            out_ptr + tl.load(clusters_ptr + X * K + i), sp, sem="relaxed"
        )
        tl.atomic_add(
            out_ptr + tl.load(clusters_ptr + Y * K + i), sq, sem="relaxed"
        )
        tl.atomic_add(
            out_ptr + tl.load(clusters_ptr + Z * K + i), sr, sem="relaxed"
        )

    tl.atomic_add(sea + a + rows, tl.sum(we, axis=2), sem="relaxed")
    tl.atomic_add(seb + b + rows, tl.sum(we, axis=1), sem="relaxed")
    tl.atomic_add(sec + jk + rows, tl.sum(we, axis=0), sem="relaxed")
    tl.atomic_add(sxa + a + rows, tl.sum(wx, axis=2), sem="relaxed")
    tl.atomic_add(sxb + b + rows, tl.sum(wx, axis=1), sem="relaxed")
    tl.atomic_add(sxc + jk + rows, tl.sum(wx, axis=0), sem="relaxed")
    du1 = base * (y * c + x * c - x * y - l_u * (u2 * u3))
    du2 = base * (y * c - x * c + x * y - l_u * (u1 * u3))
    du3 = base * (x * c + x * y - y * c - l_u * (u1 * u2))
    tl.atomic_add(dua + a + rows, tl.sum(du1, axis=2), sem="relaxed")
    tl.atomic_add(dub + b + rows, tl.sum(du2, axis=1), sem="relaxed")
    tl.atomic_add(duc + jk + rows, tl.sum(du3, axis=0), sem="relaxed")


_ENERGY_LANES = 32
"""Copies of the atomic energies: block ``b`` adds to copy ``b % 32``, and
the copies are summed at the end. A sum over fewer blocks each rounds less:
in ``float32``, the energy of water is then within about 1e-6 of
``float64``, instead of 3e-5 to 7e-5 in one copy."""

_ELEMENTWISE_CHUNK = 1 << 16
"""Tiles of the elementwise steps around the kernels, at once."""


def _bits(g: Tensor) -> Tensor:
    """The live pairs (``g != 0``) of tiles ``(n, K, K)`` as bit rows:
    ``bits[t, p]`` has bit ``q`` set for a live ``(p, q)``."""
    n, k = g.shape[0], g.shape[-1]
    dtype = torch.uint8 if k <= 8 else torch.int32
    weight = (1 << torch.arange(k, device=g.device)).to(torch.int32)
    bits = torch.empty((n, k), dtype=dtype, device=g.device)
    for start in range(0, n, _ELEMENTWISE_CHUNK):
        live = (g[start : start + _ELEMENTWISE_CHUNK] != 0).to(torch.int32)
        bits[start : start + live.shape[0]] = (live * weight).sum(-1)
    return bits


def _launches(clusters: Tensor, index: Triangles, chunk: int) -> Any:
    """The launches of the four kinds of block: the grid size and the index
    arguments ``(a, b, jk, x, y, z)`` of each, the cluster
    triangles decoded a chunk at a time."""
    dummy = index.centre  # arguments the kind does not read
    tile_args = (
        dummy,
        dummy,
        dummy,
        index.centre,
        dummy,
        index.other,
    )
    n_tile = index.centre.shape[0]
    n_cluster = clusters.shape[0]
    for start in range(0, index.capacity, chunk):
        tri = index.chunk(start, min(chunk, index.capacity - start))
        keep = tri.valid.nonzero().squeeze(-1)
        if keep.numel() == 0:
            continue
        args = tuple(
            f.index_select(0, keep).contiguous()
            for f in (
                tri.side_cj,
                tri.side_ck,
                tri.side_jk,
                tri.idx_c,
                tri.idx_j,
                tri.idx_k,
            )
        )
        yield 1, keep.numel(), args
    if n_tile:
        yield 2, n_tile, tile_args
        yield 3, n_tile, tile_args
    if n_cluster:
        yield 4, n_cluster, tile_args


def _backward_sums(
    factors: tuple[Tensor, ...],
    clusters: Tensor,
    index: Triangles,
    chunk: int,
    w: Tensor,
    sums: list[Tensor],
    out: Tensor | None = None,
) -> None:
    """
    The sums of the backward kernel over all blocks for the gradient `w`,
    per pair of the tiles, then of the clusters with themselves, added to
    `sums`: the angular part of the derivative by ``u``, ``sum(w e)`` and
    ``sum(w e Z/D)``. With `out`, also the energies into it.
    """
    _, gt, _, _, gs, _ = factors
    bits = (_bits(gt), _bits(gs))
    for mode, grid, args in _launches(clusters, index, chunk):
        _backward_kernel[(grid,)](
            *factors,
            *bits,
            *args,
            clusters,
            w,
            *sums,
            w if out is None else out,  # not read without the energies
            0 if out is None else out.stride(0),
            K=clusters.shape[1],
            MODE=mode,
            LANES=_ENERGY_LANES,
            ENERGY=out is not None,
            num_warps=_BACKWARD_WARPS,
        )


def tiled_atm(
    factors: tuple[Tensor, ...],
    clusters: Tensor,
    index: Triangles,
    n_atom: int,
    chunk: int,
) -> Tensor:
    """
    The atomic energies of all blocks, ``(n_atom + 1,)`` in the dtype of
    the factors ``(ut, gt, zt, us, gs, zs)`` (the last is padding), without
    the factor ``s9 / 3``, differentiable in the factors: the operator
    ``tad_dftd3::tiled_atm``, for the clusters and the index of the tiles.
    """
    # with a gradient to come, the forward pass also forms the sums of the
    # backward pass (see the module docstring)
    fuse = torch.is_grad_enabled() and any(f.requires_grad for f in factors)
    energy, _ = _tiled_atm(
        *factors, clusters, *_unpack(index), n_atom, chunk, fuse
    )
    return energy


def _unpack(index: Triangles) -> tuple[list[Tensor], int, int, bool]:
    """The tensors and numbers of `index`, as an operator takes them."""
    tensors = [
        index.slot,
        index.centre,
        index.other,
        index.code,
        index.key,
        index.first,
        index.base,
    ]
    return tensors, index.capacity, index.n_point, index.periodic


def _pack(
    tensors: list[Tensor], capacity: int, n_point: int, periodic: bool
) -> Triangles:
    """The index of :func:`_unpack`, without its list."""
    slot, centre, other, code, key, first, base = tensors
    return Triangles(
        pairs=None,
        slot=slot,
        centre=centre,
        other=other,
        code=code,
        key=key,
        first=first,
        base=base,
        capacity=capacity,
        n_point=n_point,
        periodic=periodic,
    )


@torch.library.custom_op(
    "tad_dftd3::tiled_atm", mutates_args=(), device_types="cuda"
)
def _tiled_atm(
    ut: Tensor,
    gt: Tensor,
    zt: Tensor,
    us: Tensor,
    gs: Tensor,
    zs: Tensor,
    clusters: Tensor,
    index: list[Tensor],
    capacity: int,
    n_point: int,
    periodic: bool,
    n_atom: int,
    chunk: int,
    fuse: bool,
) -> tuple[Tensor, list[Tensor]]:
    """The forward pass of :func:`tiled_atm`: the energies and, if `fuse`,
    the sums of the backward pass for a gradient of ones, in one pass."""
    factors = (ut, gt, zt, us, gs, zs)
    triangles = _pack(index, capacity, n_point, periodic)
    out = ut.new_zeros(_ENERGY_LANES, n_atom + 1)
    if fuse:
        ones = ut.new_ones(n_atom + 1)
        sums = _zeros(factors)
        _backward_sums(factors, clusters, triangles, chunk, ones, sums, out)
        return out.sum(0), sums

    bits = (_bits(gt), _bits(gs))
    for mode, grid, args in _launches(clusters, triangles, chunk):
        _forward_kernel[(grid,)](
            *factors,
            *bits,
            *args,
            clusters,
            out,
            out.stride(0),
            K=clusters.shape[1],
            MODE=mode,
            LANES=_ENERGY_LANES,
            num_warps=_FORWARD_WARPS,
        )
    return out.sum(0), []


@_tiled_atm.register_fake
def _(
    ut: Tensor,
    gt: Tensor,
    zt: Tensor,
    us: Tensor,
    gs: Tensor,
    zs: Tensor,
    clusters: Tensor,
    index: list[Tensor],
    capacity: int,
    n_point: int,
    periodic: bool,
    n_atom: int,
    chunk: int,
    fuse: bool,
) -> tuple[Tensor, list[Tensor]]:
    sums = [torch.empty_like(f) for f in _zeros((ut, gt, zt, us, gs, zs))]
    return ut.new_empty(n_atom + 1), sums if fuse else []


def _zeros(factors: tuple[Tensor, ...]) -> list[Tensor]:
    """Zeros for the sums of the backward kernel, three like the factors of
    the tiles, three like those of the clusters."""
    ut, us = factors[0], factors[3]
    return [torch.zeros_like(f) for f in (ut, ut, ut, us, us, us)]


@torch.library.custom_op(
    "tad_dftd3::tiled_atm_backward", mutates_args=(), device_types="cuda"
)
def _tiled_atm_backward(
    factors: list[Tensor],
    clusters: Tensor,
    index: list[Tensor],
    capacity: int,
    n_point: int,
    periodic: bool,
    n_atom: int,
    chunk: int,
    w: Tensor,
    sums: list[Tensor],
) -> list[Tensor]:
    """
    The derivative of the energies of :func:`tiled_atm` by the factors, for
    the gradient `w` of the energies: the `sums` of the forward pass for a
    gradient of ones (see :func:`_backward_sums`), scaled, if `w` is the
    same on every atom (as that of a total energy is), else the sums of the
    backward kernel. The `sums` are left as they are, for another backward
    pass of a graph that is kept (``retain_graph=True``).
    """
    ut, gt, zt, us, gs, zs = factors
    w = w.contiguous()

    # the padding atom's gradient is not read: its pairs have g = 0
    real = w[:n_atom]
    if sums and n_atom and bool((real == real[0]).all()):
        grads = [s * real[0] for s in sums]
    else:
        grads = _zeros(tuple(factors))
        triangles = _pack(index, capacity, n_point, periodic)
        _backward_sums(tuple(factors), clusters, triangles, chunk, w, grads)

    # `e` is a product of the factors: d/dg = sum(w e) / g and
    # d/dz = -sum(w e Z/D) / z, in place (a pair with g = 0 has no
    # triangle, and one with z = 0 no damping, so the sums are zero
    # there).
    _, set_, sxt, _, ses, sxs = grads
    for g, z, se, sx in ((gt, zt, set_, sxt), (gs, zs, ses, sxs)):
        for start in range(0, g.shape[0], _ELEMENTWISE_CHUNK):
            sl = slice(start, start + _ELEMENTWISE_CHUNK)
            se[sl].div_(torch.where(g[sl] != 0, g[sl], 1))
            sx[sl].div_(torch.where(z[sl] != 0, z[sl], 1)).neg_()
    return grads


@_tiled_atm_backward.register_fake
def _(
    factors: list[Tensor],
    clusters: Tensor,
    index: list[Tensor],
    capacity: int,
    n_point: int,
    periodic: bool,
    n_atom: int,
    chunk: int,
    w: Tensor,
    sums: list[Tensor],
) -> list[Tensor]:
    return [torch.empty_like(f) for f in _zeros(tuple(factors))]


def _setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    *factors, clusters, index, capacity, n_point, periodic, n_atom, chunk, _ = (
        inputs
    )
    _, sums = output
    ctx.save_for_backward(*factors, clusters, *index, *sums)
    ctx.n_index = len(index)
    ctx.numbers = (capacity, n_point, periodic, n_atom, chunk)

    # no gradient of the sums, not even zeros
    ctx.set_materialize_grads(False)


def _backward(ctx: Any, w: Tensor | None, _: Any) -> tuple[Any, ...]:
    """
    The backward pass of :func:`tiled_atm`, by the backward operator, or,
    with ``create_graph=True`` (for a second derivative), by autograd,
    through the same energies in the blocks in PyTorch, with a graph of its
    own. Unlike ``torch.autograd.function.once_differentiable``, which would
    drop the term from the second derivative without a word where the
    incoming gradient needs none, as that of an energy does. Compiled, the
    backward operator, also its trace: a compiled backward pass is
    differentiable once only, which PyTorch says.
    """
    saved = ctx.saved_tensors
    factors, clusters = list(saved[:6]), saved[6]
    index = list(saved[7 : 7 + ctx.n_index])
    sums = list(saved[7 + ctx.n_index :])
    capacity, n_point, periodic, n_atom, chunk = ctx.numbers

    # none for the tiles (their index a list) and the numbers
    rest = (None, [None] * len(index), *(None,) * 6)

    # no gradient of the energies (`set_materialize_grads(False)`), none of
    # the factors
    if w is None:
        return (None,) * 6 + rest

    if torch.is_grad_enabled():
        from .threebody import _kernel_energy  # pylint: disable=cyclic-import

        needs = ctx.needs_input_grad[:6]
        inputs = [f for f, need in zip(factors, needs) if need]
        triangles = _pack(index, capacity, n_point, periodic)
        energy = _kernel_energy(clusters, triangles, n_atom, *factors)
        got = iter(
            torch.autograd.grad(
                energy, inputs, w, create_graph=True, allow_unused=True
            )
        )
        return tuple(next(got) if need else None for need in needs) + rest

    # a backward pass follows a forward pass whose factors needed a
    # gradient, which formed the sums for a gradient of ones (`fuse`)
    grads = _tiled_atm_backward(
        factors,
        clusters,
        index,
        capacity,
        n_point,
        periodic,
        n_atom,
        chunk,
        w,
        sums,
    )
    return (*grads, *rest)


_tiled_atm.register_autograd(_backward, setup_context=_setup_context)
