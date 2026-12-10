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
r"""
Three-body term
===============

The three-body, Axilrod-Teller-Muto (ATM) dispersion term.

.. math::

    E_\text{disp}^{(3), \text{ATM}} &=
    \sum_\text{ABC} E^{\text{ABC}} f_\text{damp}\left(\overline{R}_\text{ABC}\right) \\
    E^{\text{ABC}} &=
    \dfrac{C^{\text{ABC}}_9
    \left(3 \cos\theta_\text{A} \cos\theta_\text{B} \cos\theta_\text{C} + 1 \right)}
    {\left(r_\text{AB} r_\text{BC} r_\text{AC} \right)^3} \\
    f_\text{damp} &=
    \dfrac{1}{1+ 6 \left(\overline{R}_\text{ABC}\right)^{-16}}

Everything in the energy of a triple but its angular factor is a product
over its three pairs, the damping too (see
:class:`~tad_dftd3.damping.ThreeBodyDamping`): with ``u = r**2`` and
``g = sqrt(|c6|) / r**3`` of each pair, the energy is

.. math::

    E^\text{ABC} f_\text{damp} = g_\text{AB} g_\text{AC} g_\text{BC}
    \left(\frac{3}{8} \frac{(u_\text{AB} + u_\text{BC} - u_\text{AC})
    (u_\text{AB} - u_\text{BC} + u_\text{AC})
    (-u_\text{AB} + u_\text{BC} + u_\text{AC})}
    {u_\text{AB} u_\text{AC} u_\text{BC}} + 1\right)
    f_\text{damp}\left(\prod \phi\right),

with the factors :math:`\phi` of each pair of the damping. So everything
that costs (square roots, powers, the switch of the smooth cutoff, the
cutoff itself, as ``g = 0``) is done once per pair, in :func:`pair_factors`,
and a triple, in :func:`atm_term`, only multiplies the factors of its three
pairs. For a cell, the triples are those of an atom of the cell with two
images, as in s-dftd3.

:func:`dispersion_atm` (in the conventions of :mod:`tad_dftd3.twobody`)
runs over the tiles of the term (see :mod:`tad_dftd3.tiles`): clusters of
eight atoms, whose triangles are dense ``8 x 8 x 8`` blocks, of a triangle
of clusters, of a pair of clusters or of a cluster alone. No triangle is
stored, nor looked up: a block takes the factors of its three sides, and
the triangles of every block are evaluated at once. On a GPU, Triton
kernels sum the blocks, forward and backward, from the factors formed here,
which autograd differentiates; elsewhere, and wherever the kernels cannot
run (a ``torch.func`` transform, a second derivative, another damping),
the same blocks are evaluated in PyTorch, to any order and under every
transform.

Eagerly on a CPU, the triangles of the averaged zero damping (D3's and
D4's) and of a damping that is a product over the pairs (the screened
rational damping) are summed instead by tad-mctc's optional native
extension, where it is requested
(:func:`tad_mctc.neighbor.atm.atm_energy`), over the triangles of a
neighbour list searched for at the call: from the factors formed here,
forward and backward in one pass over the triangles each, several times
faster than the blocks in PyTorch for energy and forces, while autograd
still differentiates the factors. These are then formed in chunks, and
again in the backward pass, so that what autograd keeps of them is never
held for all pairs at once (forces of a large system take about 40% less
memory).

The tiles are built beforehand (see :class:`~tad_dftd3.pairs.Pairs`) and
reused for as long as they hold every pair (e.g. over the steps of a
molecular dynamics), with shapes that stay the same over rebuilds, and the
term is fixed-shape tensor algebra, which survives
``torch.compile(fullgraph=True)`` and ``vmap``.
"""

from __future__ import annotations

import importlib.util
import math
from collections.abc import Callable
from typing import Any, Literal, NamedTuple

import torch
from tad_mctc import storch
from tad_mctc.autograd import is_vmapped
from tad_mctc.io.structure import Structure
from tad_mctc.neighbor import gather_index
from tad_mctc.neighbor.atm import atm_energy, runs_natively
from tad_mctc.neighbor.list import build_neighborlist
from tad_mctc.neighbor.triangles import Triangles
from tad_mctc.typing import TableFunction, Tensor
from torch.autograd import forward_ad
from torch.utils import _pytree as pytree
from torch.utils.checkpoint import checkpoint as _torch_checkpoint

from . import defaults
from .cutoff import smooth_cutoff
from .damping.base import PairData, ThreeBodyDamping
from .damping.param import DampingParam
from .damping.zero import AveragedZeroThreeBody, ZeroThreeBodyD3
from .model.c6 import AtomicC6
from .pairvalues import PairRadii, slot_values
from .tiles import Tiles

__all__ = ["PairFactors", "atm_term", "dispersion_atm", "pair_factors"]

_TRITON = importlib.util.find_spec("triton") is not None
"""Whether Triton is installed, for the kernels of the tiled term (read once:
not under ``torch.compile``)."""

_TILE_CHUNK = 1 << 16
"""Tiles whose pair factors the tiled term forms at once."""

_LANES_GPU = 32
"""Copies of the energies of the atoms on a GPU (or any other device than
the CPU), summed at the end of a chunk of blocks in PyTorch: block ``b``
adds to copy ``b % 32``. Consecutive blocks share their clusters, whose
atomic adds would wait for each other (slower energies of a large system,
and a larger rounding error in ``float32``)."""

_ENTRY_CHUNK = 1 << 16
"""Entries of an index whose pair factors the native sum forms at once, at
least: a chunk is at least as large as the number of atoms, since each
chunk's backward pass forms gradients of per-atom size."""


class PairFactors(NamedTuple):
    """The factors of pairs of which the energy of a triple is formed (see
    the module docstring), every one of the shape of the pairs."""

    u: Tensor
    """Squared distance, one beyond the cutoff."""

    g: Tensor
    """``sqrt(|c6|) / r**3``, times the switch of the smooth cutoff, zero
    beyond the cutoff."""

    damping: tuple[Tensor, ...]
    """The factors of the damping, see
    :meth:`~tad_dftd3.damping.ThreeBodyDamping.factors`."""

    def take(self, index: Tensor) -> PairFactors:
        """The factors of the pairs `index`."""
        return PairFactors(
            self.u.index_select(0, index),
            self.g.index_select(0, index),
            tuple(f.index_select(0, index) for f in self.damping),
        )

    def append_null(self) -> PairFactors:
        """The factors with one more pair, last, which zeroes any triple
        it is a side of (``g = 0``), with finite other factors (ones)."""

        def append(values: Tensor, fill: float) -> Tensor:
            null = values.new_full((1, *values.shape[1:]), fill)
            return torch.cat([values, null])

        return PairFactors(
            append(self.u, 1.0),
            append(self.g, 0.0),
            tuple(append(f, 1.0) for f in self.damping),
        )


def pair_factors(
    r2: Tensor,
    real: Tensor,
    c6: Tensor,
    radii: PairRadii,
    damping: ThreeBodyDamping,
    param: DampingParam,
    cutoff: float,
    width: float,
) -> PairFactors:
    """
    The factors of pairs of which the energy of a triple is formed, see
    the module docstring. A pair that is not `real`, or beyond `cutoff`,
    drops every triple it is a side of (``g = 0``), as s-dftd3 drops a
    triple as a whole.

    The distance of such a pair is replaced before any square root, so the
    derivatives stay finite whatever the caller's enumeration holds (e.g.
    padding at zero distance).

    Parameters
    ----------
    r2 : Tensor
        Squared distances of the pairs.
    real : Tensor
        Which pairs are real, not padding.
    c6, radii
        C6 coefficients and :class:`~tad_dftd3.pairvalues.PairRadii` of
        the pairs, broadcast against `r2`.
    damping : ThreeBodyDamping
        The damping, whose factors of the pairs are formed here.
    param : DampingParam
        Damping parameters, read by `damping`.
    cutoff : float
        Real-space cutoff, in Bohr.
    width : float
        Width of the smooth cutoff, in Bohr. Zero is a hard cutoff.

    Returns
    -------
    PairFactors
        The factors, of the shape of `r2`.
    """
    live = real & (r2 <= cutoff * cutoff)
    u = torch.where(live, r2, torch.ones_like(r2))
    r = torch.sqrt(u)

    g = storch.safe_sqrt(torch.abs(c6)) / (u * r)
    if width > 0.0:  # a static choice, the hard cutoff needs no switch
        g = g * smooth_cutoff(r, cutoff, width)
    g = torch.where(live, g, torch.zeros_like(g))

    pairs = PairData(r, radii.qq, c6, radii.rvdw, radii.znum, radii.rdamp)
    return PairFactors(u, g, damping.factors(pairs, param))


def atm_term(
    ij: PairFactors,
    ik: PairFactors,
    jk: PairFactors,
    damping: ThreeBodyDamping,
    param: DampingParam,
) -> Tensor:
    """
    Energy of triples from the factors of their pairs ij, ik and jk (see
    :func:`pair_factors`): angular factor, ``sqrt(|c6 c6 c6|) / (r r r)**3``,
    damping (with `s9`) and switch. Zero for a triple with a side beyond
    the cutoff.

    Parameters
    ----------
    ij, ik, jk : PairFactors
        The factors of the three pairs of each triple.
    damping : ThreeBodyDamping
        The damping, which gave the factors.
    param : DampingParam
        Damping parameters, read by `damping`.

    Returns
    -------
    Tensor
        Energy of each triple.
    """
    s = (ij.u + jk.u - ik.u) * (ij.u - jk.u + ik.u) * (-ij.u + jk.u + ik.u)
    angular = 0.375 * s / (ij.u * ik.u * jk.u) + 1.0

    products = tuple(
        a * b * c for a, b, c in zip(ij.damping, ik.damping, jk.damping)
    )
    return angular * (ij.g * ik.g * jk.g) * damping(products, param)


def dispersion_atm(
    structure: Structure,
    c6: Tensor | AtomicC6,
    param: DampingParam,
    tiles: Tiles,
    *,
    damping: ThreeBodyDamping = ZeroThreeBodyD3(),
    rvdw_table: Tensor | TableFunction | None = None,
    r4r2_table: Tensor | TableFunction | None = None,
    cutoff: float = defaults.D3_DISP3_CUTOFF,
    width: float = defaults.D3_DISP3_WIDTH,
    max_triples: int | None = None,
    checkpoint: bool = False,
) -> Tensor:
    """
    Axilrod-Teller-Muto dispersion term over the tiles of a molecule, a
    batch or a cell (see :mod:`tad_dftd3.tiles`), in dense blocks of the
    triangles of clusters of atoms.

    The factors of the energy of each pair of atoms of a tile are formed
    once (see :func:`pair_factors`); a block of triangles takes those of its
    three sides, and a triangle with a side beyond `cutoff` is dropped as a
    whole. The time follows the number of triangles, which grows as the
    sixth power of the cutoff per atom, so a smaller `cutoff` than the
    default may be needed for large systems.

    On a CUDA device, with Triton (the optional ``[cuda]`` extra), the
    blocks are summed in Triton kernels, forward and backward, eagerly or
    compiled (an operator opaque to ``torch.compile``, also with
    ``fullgraph=True``), for the dampings of the native sum below. They
    ignore `max_triples` and `checkpoint`. Wherever they cannot run (a CPU,
    another damping, a ``torch.func`` transform such as ``vmap`` or
    ``jacrev``, or without Triton), the same blocks are evaluated in
    PyTorch, with any damping and to any order, in chunks of `max_triples`
    triangles: under autograd, the intermediates of each chunk stay alive
    until the backward pass, unless `checkpoint` recomputes them. A backward
    pass with ``create_graph=True``, for a second derivative, runs no kernel
    but differentiates those, and so does a derivative in forward mode
    (``jacfwd``, ``jvp``, ``forward_ad``). Compiled, the transforms are seen
    too, and go to the blocks.

    Eagerly on a CPU, with the averaged zero damping
    (:class:`~tad_dftd3.damping.ZeroThreeBodyD3` or
    :class:`~tad_dftd3.damping.ZeroThreeBodyD4`) or a damping that is a
    product over the pairs (:class:`~tad_dftd3.damping.ScreenedThreeBody`),
    tad-mctc's optional native extension sums the triangles of a neighbour
    list searched for here, if it is requested
    (:func:`tad_mctc.neighbor.atm.atm_energy`), and `max_triples` does not
    apply: it keeps nothing per triangle for the gradient, and of the pairs
    only their factors, which it forms in chunks, again in the backward
    pass. A second derivative goes through PyTorch and keeps the triangles'
    intermediates. Not under `checkpoint`, which selects the blocks, nor
    under ``vmap`` or another ``torch.func`` transform, nor
    ``torch.compile``.

    Parameters
    ----------
    structure : Structure
        The system, a molecule or a periodic cell, see
        :func:`tad_dftd3.disp.dftd3`.
    c6 : Tensor | AtomicC6
        Atomic C6 dispersion coefficients, a matrix or factored. Factored
        (:class:`~tad_dftd3.model.AtomicC6`), nothing of size ``nat**2`` is
        built, also not for the gradient.
    param : DampingParam
        DFT-D3 damping parameters, read by `damping`.
    tiles : Tiles
        The tiles of `structure`, built at least at `cutoff`, see
        :class:`~tad_dftd3.tiles.Tiles`.
    damping : ThreeBodyDamping, optional
        The damping. Defaults to zero damping.
    rvdw_table : Tensor | TableFunction | None, optional
        Van der Waals radii per element pair, indexed by atomic numbers, of
        shape ``(104, 104)``, or ``None`` for
        :func:`tad_mctc.data.radii.VDW_PAIRWISE`.
    r4r2_table : Tensor | TableFunction | None, optional
        r⁴ over r² expectation values per element, of shape ``(119,)``, or
        ``None`` for :func:`tad_dftd3.data.R4R2`. Both tables give the radii
        of the pairs, see :func:`tad_dftd3.pairvalues.slot_values`.
    cutoff : float, optional
        Real-space cutoff, in Bohr. A triple is dropped as a whole if one of
        its three distances is beyond it. Defaults to
        :data:`tad_dftd3.defaults.D3_DISP3_CUTOFF`.
    width : float, optional
        Width of the smooth cutoff, in Bohr: a triple is scaled by the switch
        of each of its three distances, see :mod:`tad_dftd3.cutoff`. Defaults
        to zero, a hard cutoff.
    max_triples : int | None, optional
        The triangles of the blocks evaluated at once in PyTorch. Defaults
        to :data:`tad_dftd3.defaults.MAX_TRIPLES_CPU` on a CPU and
        :data:`tad_dftd3.defaults.MAX_TRIPLES_GPU` elsewhere.
    checkpoint : bool, optional
        Recompute each chunk of blocks in the backward pass instead of
        keeping its intermediates. Any derivative order, but not ``vmap``.
        Defaults to ``False``.

    Returns
    -------
    Tensor
        Atom-resolved ATM dispersion energy.

    Raises
    ------
    ValueError
        If the tiles do not match `structure` or do not cover `cutoff`.
    """
    tiles.check_compatible(structure, cutoff)
    term = (structure, c6, param, tiles, damping, rvdw_table, r4r2_table)
    if not checkpoint:
        native = _dispersion_atm_native(*term, cutoff, width)
        if native is not None:
            return native
    if _in_kernels(structure, damping):
        return _dispersion_atm_tiles(*term, cutoff, width)
    return _dispersion_atm_blocks(*term, cutoff, width, max_triples, checkpoint)


def _dispersion_atm_native(
    structure: Structure,
    c6: Tensor | AtomicC6,
    param: DampingParam,
    tiles: Tiles,
    damping: ThreeBodyDamping,
    rvdw_table: Tensor | TableFunction | None,
    r4r2_table: Tensor | TableFunction | None,
    cutoff: float,
    width: float,
) -> Tensor | None:
    """
    The ATM term of :func:`dispersion_atm` by tad-mctc's native sum, over
    the triangles of a neighbour list at `cutoff`, searched for here, or
    ``None`` where it does not run: eagerly on a CPU,
    where it is requested, for a damping it evaluates
    (:func:`_native_damping`).

    Its factors are formed in chunks, and again in the backward pass
    (:func:`_chunked`): what autograd keeps of them, several times the
    factors themselves, is then never held for all pairs at once, and a
    chunk's intermediates stay in the cache, which more than pays for
    forming them twice.
    """
    form = _native_damping(damping)
    numbers, positions = structure.numbers, structure.positions
    if form is None or not runs_natively(tiles.index, positions):
        return None

    triangles = Triangles.build(build_neighborlist(structure, cutoff))
    pairs, slot = triangles.pairs, triangles.slot
    assert pairs is not None, "the index of a neighbour list"

    def entry_factors(
        start: int, size: int, args: tuple[Any, ...]
    ) -> tuple[Tensor, ...]:
        structure, c6, param, rvdw_table, r4r2_table = args
        index = slot.narrow(0, start, size)
        slots = slot_values(structure, c6, rvdw_table, r4r2_table)(
            gather_index(pairs.idx_i.index_select(0, index)),
            gather_index(pairs.idx_j.index_select(0, index)),
            pairs.shift.index_select(0, index),
        )
        u, g, (factor,) = pair_factors(
            slots.distance_squared,
            pairs.mask.index_select(0, index),
            slots.c6,
            slots.radii,
            damping,
            param,
            cutoff,
            width,
        )
        return (u, g * factor) if form == "product" else (u, g, factor)

    # what the factors depend on, and are differentiated by
    inputs = (structure, c6, param, rvdw_table, r4r2_table)
    chunk = max(_ENTRY_CHUNK, numbers.numel())
    factors = _chunked(entry_factors, slot.shape[0], chunk, inputs)
    if form == "product":
        u, g = factors
        native = atm_energy(triangles, u, g)
    else:
        u, g, z = factors
        native = atm_energy(triangles, u, g, (z, form))
    if native is None:
        return None

    # Each atom gets a third of the energy of its triangles.
    s9 = damping.value(param, "s9")
    return (s9 / 3.0 * native).reshape(numbers.shape)


def _native_damping(
    damping: ThreeBodyDamping,
) -> float | Literal["product"] | None:
    """
    How tad-mctc's native sum evaluates `damping` (see
    :func:`tad_mctc.neighbor.atm.atm_energy`): the coefficient ``b`` of the
    averaged zero damping, ``s9 / (1 + b Z)`` of the product ``Z`` of its
    one factor, which is ``z``; ``"product"`` for the default ``s9 Z``,
    whose factor is one of ``g``; ``None`` for any other damping.

    Chosen by the ``__call__`` of the damping, not by its type: a subclass
    that forms other factors (radii, exponent) or has another coefficient
    is summed natively too, one that damps a triangle otherwise is not.
    """
    call = type(damping).__call__
    if call is AveragedZeroThreeBody.__call__:
        assert isinstance(damping, AveragedZeroThreeBody)
        return damping.coefficient
    if call is ThreeBodyDamping.__call__:
        return "product"
    return None


def _in_kernels(structure: Structure, damping: ThreeBodyDamping) -> bool:
    """
    Whether the tiled term runs in the Triton kernels: on a CUDA device,
    with Triton, for a damping of the native sum (:func:`_native_damping`,
    the averaged zero damping and a product over the pairs), eagerly
    or compiled, but not under a transform (:func:`_transformed`), for which
    their operator has no rule. Elsewhere, the blocks in PyTorch evaluate it
    (:func:`_dispersion_atm_blocks`).
    """
    if structure.positions.device.type != "cuda" or not _TRITON:
        return False
    return _native_damping(damping) is not None and not _transformed()


def _transformed() -> bool:
    """
    Whether the term is evaluated under a ``torch.func`` transform
    (``vmap``, ``grad``, ``jacrev``, ``jacfwd``, ``jvp``, ``hessian``) or in
    forward mode (``forward_ad``), from PyTorch's private counters of their
    levels, which ``torch.compile`` reads too, so also around a compiled
    function. Through the kernels' operator, ``vmap`` would raise, and
    forward mode would give a zero derivative without a word.
    """
    depth = torch._C._functorch.get_dynamic_layer_stack_depth()
    return depth > 0 or forward_ad._current_level >= 0


def _dispersion_atm_tiles(
    structure: Structure,
    c6: Tensor | AtomicC6,
    param: DampingParam,
    tiles: Tiles,
    damping: ThreeBodyDamping,
    rvdw_table: Tensor | TableFunction | None,
    r4r2_table: Tensor | TableFunction | None,
    cutoff: float,
    width: float,
) -> Tensor:
    """
    The ATM term of :func:`dispersion_atm` over the blocks of `tiles`, in
    Triton kernels.

    The factors of every pair of atoms of a tile are formed here, with
    autograd, in chunks of :data:`_TILE_CHUNK` tiles, again in the backward
    pass: ``u = r**2``, ``g = sqrt(c6) / r**3`` (times the switch of the
    smooth cutoff, zero beyond the cutoff) and ``z``, of which a triangle's
    energy is ``s9 g g g / (1 + z z z)`` times its angular factor. For the
    averaged zero damping ``s9 / (1 + b Z)``, ``z`` is its factor times
    ``b**(1/3)``; for a damping that is a product over the pairs, its factor
    is one of ``g``, and ``z`` is zero (see :func:`_native_damping`). The
    kernels sum over the triangles and, in the backward pass, give the
    derivative by the factors (the operator
    :func:`~tad_dftd3._tiled_kernels.tiled_atm`); autograd does the rest,
    through C6 and the coordination number to the positions, the lattice
    and the parameters. Nothing per triangle is kept. Everything is in the
    dtype of the positions. Compiled, the operator is opaque to the
    compiler, and the factors are formed at once.
    """
    from ._tiled_kernels import tiled_atm  # Triton is optional

    numbers = structure.numbers
    factors = _tile_factors(
        structure,
        c6,
        param,
        tiles,
        damping,
        rvdw_table,
        r4r2_table,
        cutoff,
        width,
        _TILE_CHUNK,
    )
    n_atom = numbers.numel()
    energy = tiled_atm(
        factors, tiles.clusters, tiles.index, n_atom, _TILE_CHUNK << 4
    )
    s9 = damping.value(param, "s9")
    energy = energy[:n_atom] * (s9 / 3.0)
    return energy.reshape(numbers.shape)


class _KernelDamping(ThreeBodyDamping):
    """The damping of the factors of the kernels of the tiled term,
    ``1 / (1 + z z z)`` (see :func:`_folded`), without `s9`, which the
    kernels leave out too."""

    def __call__(
        self, products: tuple[Tensor, ...], param: DampingParam
    ) -> Tensor:
        (product,) = products
        return 1.0 / (1.0 + product)


def _kernel_energy(
    clusters: Tensor,
    index: Triangles,
    n_atom: int,
    ut: Tensor,
    gt: Tensor,
    zt: Tensor,
    us: Tensor,
    gs: Tensor,
    zs: Tensor,
) -> Tensor:
    """
    The energies of the kernels of the tiled term, ``(n_atom + 1,)``
    without ``s9 / 3``, from the same factors (of :func:`_tile_factors`),
    in the blocks in PyTorch (:func:`_blocks_energy`): a derivative that is
    differentiable again, for a backward pass with ``create_graph=True``.
    """
    tile = PairFactors(ut, gt, (zt,)).append_null()
    own = PairFactors(us, gs, (zs,))
    return _blocks_energy(
        tile,
        own,
        clusters,
        index,
        n_atom,
        _KernelDamping(),
        DampingParam(),
        None,
        compact=True,
        checkpoint=False,
    )


def _dispersion_atm_blocks(
    structure: Structure,
    c6: Tensor | AtomicC6,
    param: DampingParam,
    tiles: Tiles,
    damping: ThreeBodyDamping,
    rvdw_table: Tensor | TableFunction | None,
    r4r2_table: Tensor | TableFunction | None,
    cutoff: float,
    width: float,
    max_triples: int | None,
    checkpoint: bool,
) -> Tensor:
    """
    The ATM term of :func:`dispersion_atm` over the blocks of `tiles`, in
    PyTorch: the term of the Triton kernels, for any damping and under any
    transform, to any order of derivative.

    The :class:`PairFactors` of every pair of atoms of a tile, and of every
    cluster with itself, are formed once. A block of ``k x k x k``
    triangles (``k = 8``) takes the factors of its three sides, and
    :func:`atm_term` evaluates all its triangles at once, broadcast over
    the block; a triangle with a pair beyond the cutoff or with padding has
    ``g = 0``. Nothing is looked up per triangle, only per block. The blocks
    are evaluated in chunks of `max_triples` triangles (by default
    :data:`~tad_dftd3.defaults.MAX_TRIPLES_CPU` or
    :data:`~tad_dftd3.defaults.MAX_TRIPLES_GPU`), each kept for the
    backward pass unless `checkpoint` recomputes it. Also under
    ``torch.compile``, which unrolls the chunks: in one, the compiler still
    forms tensors of all triangles for the gradient (forces of 3000 atoms
    run out of 12 GB), and larger chunks are not faster.
    """
    numbers = structure.numbers
    n_atom = numbers.numel()
    index = tiles.index

    # the factors of the tiles and, last, of a null tile, the closing side
    # of the candidates that are not triangles; then of the clusters
    args = (structure, c6, param, rvdw_table, r4r2_table)
    other = (damping, cutoff, width)
    n_tile = index.centre.shape[0]
    tile = _block_factors(
        args, *_tile_pairs(tiles, n_atom, 0, n_tile), *other
    ).append_null()
    own = _block_factors(args, *_self_pairs(tiles, n_atom), *other)

    compact = not torch.compiler.is_compiling() and not is_vmapped(index.first)
    energy = _blocks_energy(
        tile,
        own,
        tiles.clusters,
        index,
        n_atom,
        damping,
        param,
        max_triples,
        compact,
        checkpoint,
    )

    # Each atom gets a third of the energy of its triangles.
    return (energy[:n_atom] / 3.0).reshape(numbers.shape)


def _blocks_energy(
    tile: PairFactors,
    own: PairFactors,
    clusters: Tensor,
    index: Triangles,
    n_atom: int,
    damping: ThreeBodyDamping,
    param: DampingParam,
    max_triples: int | None,
    compact: bool,
    checkpoint: bool,
) -> Tensor:
    """
    The energies of the triangles of every atom, summed over the blocks of
    the tiles of `clusters` and `index` in chunks of `max_triples`
    triangles (see :func:`_blocks_chunk`; ``None`` for
    :data:`~tad_dftd3.defaults.MAX_TRIPLES_CPU` on a CPU and
    :data:`~tad_dftd3.defaults.MAX_TRIPLES_GPU` elsewhere),
    ``(n_atom + 1,)`` (the last is padding), from the factors of the tiles
    (`tile`, and last a null tile) and of the clusters with themselves
    (`own`). Each chunk is kept for the backward pass unless `checkpoint`
    recomputes it.
    """
    cpu = tile.u.device.type == "cpu"
    lanes = 1 if cpu else _LANES_GPU

    # whole blocks of k x k x k triangles, by default by the device
    if max_triples is None:
        max_triples = defaults.MAX_TRIPLES_CPU
        if not cpu:
            max_triples = defaults.MAX_TRIPLES_GPU
    size = max(max_triples // clusters.shape[1] ** 3, 1)

    # the four kinds of block (see `_blocks_chunk`) and how many of each
    kinds = (
        (1, index.capacity),
        (2, index.centre.shape[0]),
        (3, index.centre.shape[0]),
        (4, clusters.shape[0]),
    )
    energy = tile.u.new_zeros(n_atom + 1)
    for kind, n_block in kinds:
        for start in range(0, n_block, size):
            args = (
                tile,
                own,
                clusters,
                index,
                kind,
                start,
                min(size, n_block - start),
                n_atom,
                damping,
                param,
                lanes,
                compact,
            )
            if checkpoint:
                chunk = _torch_checkpoint(
                    _blocks_chunk, *args, use_reentrant=False
                )
            else:
                chunk = _blocks_chunk(*args)
            energy = energy + chunk

    return energy


def _blocks_chunk(
    tile: PairFactors,
    own: PairFactors,
    clusters: Tensor,
    index: Triangles,
    kind: int,
    start: int,
    size: int,
    n_atom: int,
    damping: ThreeBodyDamping,
    param: DampingParam,
    lanes: int,
    compact: bool,
) -> Tensor:
    """
    The energies of the triangles of every atom in the blocks ``start`` to
    ``start + size`` of one kind, ``(n_atom + 1,)`` (the last is padding),
    from the factors of the tiles (`tile`, and last a null tile) and of the
    clusters with themselves (`own`), summed over `lanes` copies (see
    :data:`_LANES_GPU`).

    The atoms ``p``, ``q`` and ``r`` of the triangles of a block lie in
    clusters ``X``, ``Y`` and ``Z``, and its sides ``pq``, ``pr`` and ``qr``
    are blocks of `tile` or `own`. A block is of one of four kinds:

    1. Three clusters, a triangle of the clusters' graph (of the candidates
       of the index, decoded here, so that a checkpoint keeps nothing of
       them): every triangle of the block.
    2. Tile ``(X, Z)``, with ``Y = X``: the triangles with ``p < q``.
    3. Tile ``(X, Y)``, with ``Z = Y``: those with ``q < r``.
    4. Cluster ``X`` alone: those with ``p < q < r``.

    Every triangle of atoms lies in exactly one block.
    """
    k = clusters.shape[1]
    sides: tuple[Tensor, Tensor, Tensor]
    atoms: tuple[Tensor, Tensor, Tensor]
    if kind == 1:
        tri = index.chunk(start, size, compact=compact)
        null = tile.u.shape[0] - 1
        side_jk = torch.where(tri.valid, tri.side_jk, null)
        sides = (tri.side_cj, tri.side_ck, side_jk)
        atoms = (tri.idx_c, tri.idx_j, tri.idx_k)
    elif kind in (2, 3):
        t = torch.arange(start, start + size, device=clusters.device)
        x = index.centre[start:][:size]
        z = index.other[start:][:size]
        sides = (x, t, t) if kind == 2 else (t, t, z)
        atoms = (x, x, z) if kind == 2 else (x, z, z)
    else:
        x = torch.arange(start, start + size, device=clusters.device)
        sides = atoms = (x, x, x)

    # the factors of the sides, `(size, k, k)`, broadcast to the block
    owners = (
        own if kind in (2, 4) else tile,
        own if kind == 4 else tile,
        own if kind in (3, 4) else tile,
    )
    pq, pr, qr = (
        _broadcast(f.take(gather_index(side)), dim)
        for f, side, dim in zip(owners, sides, (3, 2, 1))
    )
    term = atm_term(pq, pr, qr, damping, param)

    # the triangles of the block that are its own, where atoms share a
    # cluster
    i = torch.arange(k, device=clusters.device)
    p, q, r = i[:, None, None], i[None, :, None], i[None, None, :]
    if kind == 2:
        term = term * (p < q)
    elif kind == 3:
        term = term * (q < r)
    elif kind == 4:
        term = term * ((p < q) & (q < r))

    # block `b` adds to copy `b % lanes` of the energies
    offset: Tensor | int = 0
    if lanes > 1:
        block = torch.arange(term.shape[0], device=term.device)
        offset = (block % lanes * (n_atom + 1)).unsqueeze(-1)

    energy = term.new_zeros(lanes * (n_atom + 1))
    sums = (term.sum((2, 3)), term.sum((1, 3)), term.sum((1, 2)))
    for atom_sum, cluster in zip(sums, atoms):
        slot = clusters.index_select(0, cluster) + offset
        energy = energy.index_add(
            0, gather_index(slot.flatten()), atom_sum.flatten()
        )
    return energy.view(lanes, n_atom + 1).sum(0)


def _broadcast(factors: PairFactors, dim: int) -> PairFactors:
    """The factors of the sides of blocks, ``(n, k, k)``, with a new axis
    `dim` of the block, ``(n, k, k, k)`` by broadcasting."""
    return PairFactors(
        factors.u.unsqueeze(dim),
        factors.g.unsqueeze(dim),
        tuple(f.unsqueeze(dim) for f in factors.damping),
    )


def _tile_factors(
    structure: Structure,
    c6: Tensor | AtomicC6,
    param: DampingParam,
    tiles: Tiles,
    damping: ThreeBodyDamping,
    rvdw_table: Tensor | TableFunction | None,
    r4r2_table: Tensor | TableFunction | None,
    cutoff: float,
    width: float,
    chunk: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """
    The pair factors of :func:`_dispersion_atm_tiles`, ``(u, g, z)`` of every
    tile, ``(n_tile, k, k)``, then of every cluster with itself,
    ``(n_cluster, k, k)`` (``g`` zero on the diagonal), which the kernels
    read. In torch, on any device: the tiles a chunk at a time, recomputed in
    the backward pass; compiled, all at once, which the compiler fuses.
    """
    n_atom = structure.numbers.numel()
    k = tiles.clusters.shape[1]
    # what the factors depend on, and are differentiated by
    args = (structure, c6, param, rvdw_table, r4r2_table)
    other = (damping, cutoff, width)

    def tile_factors(
        start: int, size: int, args: tuple[Any, ...]
    ) -> tuple[Tensor, Tensor, Tensor]:
        pairs = _tile_pairs(tiles, n_atom, start, size)
        return _folded(_block_factors(args, *pairs, *other), damping)

    def self_factors(*args: Any) -> tuple[Tensor, Tensor, Tensor]:
        pairs = _self_pairs(tiles, n_atom)
        return _folded(_block_factors(args, *pairs, *other), damping)

    n_tile = tiles.index.centre.shape[0]
    if torch.compiler.is_compiling():
        return (*tile_factors(0, n_tile, args), *self_factors(*args))

    if n_tile:
        ut, gt, zt = _chunked(tile_factors, n_tile, chunk, args)
    else:
        ut = gt = zt = structure.positions.new_ones(0, k, k)
    us, gs, zs = _torch_checkpoint(self_factors, *args, use_reentrant=False)
    return ut, gt, zt, us, gs, zs


def _chunked(
    fn: Callable[[int, int, tuple[Any, ...]], tuple[Tensor, ...]],
    n: int,
    chunk: int,
    args: tuple[Any, ...],
) -> tuple[Tensor, ...]:
    """
    The outputs of ``fn(start, size, args)`` for the chunks of ``n`` rows,
    concatenated, as by a checkpoint per chunk, but written into the
    outputs directly: the rows are never held twice. Differentiable to any
    order, eagerly (an ``autograd.Function`` without a rule for ``vmap``).
    """
    if n == 0:  # no chunk, but still part of the graph of `args`
        return fn(0, 0, args)
    leaves, spec = pytree.tree_flatten(args)

    def call(start: int, flat: list[Any]) -> tuple[Tensor, ...]:
        size = min(chunk, n - start)
        return fn(start, size, tuple(pytree.tree_unflatten(flat, spec)))

    return _Chunked.apply(call, n, chunk, *leaves)


class _Chunked(torch.autograd.Function):
    """The function of :func:`_chunked`: each chunk is formed without a
    graph in the forward pass, and again, with one, in the backward pass,
    which then runs back through it with its slice of the gradient (with a
    graph of its own under ``create_graph=True``)."""

    @staticmethod
    def forward(
        ctx: Any,
        call: Callable[[int, list[Any]], tuple[Tensor, ...]],
        n: int,
        chunk: int,
        *leaves: Any,
    ) -> tuple[Tensor, ...]:
        outputs: list[Tensor] = []
        with torch.no_grad():
            for start in range(0, n, chunk):
                parts = call(start, list(leaves))
                if not outputs:
                    outputs = [
                        part.new_empty((n, *part.shape[1:])) for part in parts
                    ]
                for output, part in zip(outputs, parts):
                    output[start : start + part.shape[0]] = part
        tensors = [leaf for leaf in leaves if isinstance(leaf, Tensor)]
        ctx.save_for_backward(*tensors)
        ctx.slots = [isinstance(leaf, Tensor) for leaf in leaves]
        ctx.others = [leaf for leaf in leaves if not isinstance(leaf, Tensor)]
        ctx.call, ctx.n, ctx.chunk = call, n, chunk
        return tuple(outputs)

    @staticmethod
    def backward(ctx: Any, *grads: Tensor) -> tuple[Tensor | None, ...]:
        # Each chunk runs back to its own node of every input, so that an
        # input gets the derivative by its own uses only, not also through
        # another input formed from it (as the coefficients are from the
        # positions), which autograd adds outside. For one derivative,
        # detached copies; with `create_graph`, views of the inputs, so that
        # the gradient is differentiable again: a second derivative keeps
        # the graph of every chunk, as forming the outputs at once would.
        create_graph = torch.is_grad_enabled()
        tensors = iter(ctx.saved_tensors)
        others = iter(ctx.others)
        needs = ctx.needs_input_grad[3:]
        leaves: list[Any] = []
        for is_tensor, need in zip(ctx.slots, needs):
            if not is_tensor:
                leaves.append(next(others))
            elif create_graph:
                tensor = next(tensors)
                leaves.append(tensor.view_as(tensor) if need else tensor)
            else:
                leaves.append(next(tensors).detach().requires_grad_(need))
        inputs = [leaf for leaf, need in zip(leaves, needs) if need]

        total: list[Tensor | None] = [None] * len(inputs)
        with torch.enable_grad():
            for start in range(0, ctx.n, ctx.chunk):
                parts = ctx.call(start, leaves)
                live = [
                    (part, grad[start : start + part.shape[0]])
                    for part, grad in zip(parts, grads)
                    if part.requires_grad
                ]
                if not live:
                    continue
                got = torch.autograd.grad(
                    [part for part, _ in live],
                    inputs,
                    [grad for _, grad in live],
                    create_graph=create_graph,
                    allow_unused=True,
                )
                total = [
                    t if d is None else d if t is None else t + d
                    for t, d in zip(total, got)
                ]

        result = iter(total)
        return (None, None, None) + tuple(
            next(result) if need else None for need in needs
        )


def _tile_pairs(
    tiles: Tiles, n_atom: int, start: int, size: int
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    The pairs of atoms of the tiles ``start`` to ``start + size``: the
    atoms ``i`` and ``j``, the shift and whether the pair is real, broadcast
    to ``(size, k, k)``.
    """
    a = tiles.clusters.index_select(0, tiles.index.centre[start:][:size])
    b = tiles.clusters.index_select(0, tiles.index.other[start:][:size])
    real = (a < n_atom).unsqueeze(2) & (b < n_atom).unsqueeze(1)
    shift = tiles.shift[start:][:size, None, None, :]
    return a.unsqueeze(2), b.unsqueeze(1), shift, real


def _self_pairs(
    tiles: Tiles, n_atom: int
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    The pairs of atoms of every cluster with itself, as :func:`_tile_pairs`,
    ``(n_cluster, k, k)``, not real on the diagonal.
    """
    clusters = tiles.clusters
    k = clusters.shape[1]
    eye = torch.eye(k, dtype=torch.bool, device=clusters.device)
    real = clusters < n_atom
    return (
        clusters.unsqueeze(2),
        clusters.unsqueeze(1),
        tiles.shift.new_zeros(1, 1, 1, 3),
        real.unsqueeze(2) & real.unsqueeze(1) & ~eye,
    )


def _block_factors(
    args: tuple[Any, ...],
    idx_i: Tensor,
    idx_j: Tensor,
    shift: Tensor,
    real: Tensor,
    damping: ThreeBodyDamping,
    cutoff: float,
    width: float,
) -> PairFactors:
    """
    The :class:`PairFactors` of the pairs of atoms `idx_i` and `idx_j`
    (broadcast against each other, with `shift` and `real`), of their
    shape, ``g`` zero where not `real` or beyond `cutoff`. `args` are the
    structure, C6, the parameters and the tables, the inputs the factors
    are differentiated by.
    """
    structure, c6, param, rvdw_table, r4r2_table = args
    idx_i, idx_j = torch.broadcast_tensors(idx_i, idx_j)
    shape = idx_i.shape
    slots = slot_values(structure, c6, rvdw_table, r4r2_table)(
        idx_i.reshape(-1),
        idx_j.reshape(-1),
        shift.expand(*shape, 3).reshape(-1, 3),
    )
    factors = pair_factors(
        slots.distance_squared,
        real.reshape(-1),
        slots.c6,
        slots.radii,
        damping,
        param,
        cutoff,
        width,
    )
    return PairFactors(
        factors.u.reshape(shape),
        factors.g.reshape(shape),
        tuple(f.reshape(shape) for f in factors.damping),
    )


def _folded(
    factors: PairFactors, damping: ThreeBodyDamping
) -> tuple[Tensor, Tensor, Tensor]:
    """
    The factors ``u``, ``g`` and ``z`` of the kernels of
    :func:`_dispersion_atm_tiles`, with the damping folded in: the
    coefficient ``b`` of ``1 + b Z`` as ``1 + z z z``, or a product's factor
    in ``g`` and no ``z`` (see :func:`_native_damping`).
    """
    u, g, (factor,) = factors
    form = _native_damping(damping)
    if form == "product":
        return u, g * factor, torch.zeros_like(factor)
    assert form is not None
    return u, g, factor * math.copysign(abs(form) ** (1.0 / 3.0), form)
