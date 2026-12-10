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
"""
Two-body term
=============

The two-body dispersion energy over the pairs of a neighbour list, for a
molecule, a batch or a cell (:func:`dispersion2`), and the damped
kernel of a pair, :func:`pair_term`, as the three-body term of
:mod:`tad_dftd3.threebody` has :func:`~tad_dftd3.threebody.atm_term`. The
sum supplies the distances and which pairs to keep, and multiplies the
kernel by C6.

The C6 coefficients and radii of the pairs, and the conventions of a
neighbour list, are those of :mod:`tad_dftd3.pairvalues`, shared with the
three-body term.
"""

from __future__ import annotations

import torch
from tad_mctc.io.structure import Structure
from tad_mctc.ncoord.common import sum_over_neighborlist
from tad_mctc.neighbor.list import NeighborList
from tad_mctc.typing import TableFunction, Tensor

from . import defaults
from .cutoff import smooth_cutoff
from .damping.base import PairData, TwoBodyDamping
from .damping.param import DampingParam
from .model.c6 import AtomicC6
from .pairvalues import PairRadii, slot_values

__all__ = ["dispersion2", "pair_term"]


def pair_term(
    distances: Tensor,
    keep: Tensor,
    c6: Tensor,
    radii: PairRadii,
    damping: TwoBodyDamping,
    param: DampingParam,
    cutoff: float,
    width: float,
) -> Tensor:
    """
    Damping and switch of pairs, without the factor ``-c6`` (and the half of
    each atom): the energy of a pair is ``-c6`` times this. Zero for a pair
    that is not kept.

    The pairs that are not kept must still have finite, positive distances
    and radii (e.g. ones, see :mod:`tad_dftd3.pairvalues`): masking the
    output only does not keep the gradient finite (``0 * inf = NaN``).

    Parameters
    ----------
    distances : Tensor
        Distances of the pairs.
    keep : Tensor
        Which pairs are real and within `cutoff`.
    c6, radii
        C6 coefficients and :class:`~tad_dftd3.pairvalues.PairRadii` of
        the pairs. All arguments broadcast against `distances`.
    damping : TwoBodyDamping
        The damping.
    param : DampingParam
        Damping parameters, read by `damping`.
    cutoff : float
        Real-space cutoff, in Bohr.
    width : float
        Width of the smooth cutoff, in Bohr. Zero is a hard cutoff.

    Returns
    -------
    Tensor
        Damped dispersion of each pair divided by its C6, of the shape of
        `distances`.
    """
    pairs = PairData(
        distances, radii.qq, c6, radii.rvdw, radii.znum, radii.rdamp
    )
    kernel = damping(pairs, param)
    if width > 0.0:  # a static choice, the hard cutoff needs no switch
        kernel = smooth_cutoff(distances, cutoff, width) * kernel
    return torch.where(keep, kernel, torch.zeros_like(kernel))


def dispersion2(
    structure: Structure,
    param: DampingParam,
    c6: Tensor | AtomicC6,
    nbl: NeighborList,
    *,
    damping: TwoBodyDamping,
    rvdw_table: Tensor | TableFunction | None = None,
    r4r2_table: Tensor | TableFunction | None = None,
    cutoff: float = defaults.D3_DISP2_CUTOFF,
    width: float = defaults.D3_DISP2_WIDTH,
    checkpoint: bool = False,
) -> Tensor:
    """
    Two-body dispersion energy summed over a neighbour list. This takes
    ``O(n_pairs)`` memory, and survives ``vmap`` and
    ``torch.compile(fullgraph=True)``: it is fixed-shape tensor algebra
    (unless `checkpoint` is set).

    Each entry of the list stands for the pair in both directions and the
    walk adds its contribution to both atoms, also for an atom with its own
    image, so every entry carries the ``-0.5`` of a sum over all ordered
    pairs.

    Parameters
    ----------
    structure : Structure
        The system, a molecule or a periodic cell, see
        :func:`tad_dftd3.disp.dftd3`.
    param : DampingParam
        DFT-D3 damping parameters.
    c6 : Tensor | AtomicC6
        Atomic C6 dispersion coefficients, a matrix or factored. Factored
        (:class:`~tad_dftd3.model.AtomicC6`), nothing of size ``nat**2`` is
        built, also not for the gradient.
    nbl : NeighborList
        Neighbour list of `structure`, built at least at `cutoff`. A list
        built at a larger cutoff, or with a skin, gives the same energy.
    damping : TwoBodyDamping
        The damping.
    rvdw_table, r4r2_table : Tensor | TableFunction | None, optional
        Element tables, see :func:`tad_dftd3.disp.dispersion2`.
    cutoff : float, optional
        Real-space cutoff, in Bohr.
    width : float, optional
        Width of the smooth cutoff, in Bohr. Zero is a hard cutoff.
    checkpoint : bool, optional
        Recompute each chunk of the list in the backward pass instead of
        keeping its intermediates (mode ``"recompute"`` of
        :func:`tad_mctc.ncoord.common.sum_over_neighborlist`). Any derivative
        order, but not ``vmap`` or ``torch.compile``. Defaults to ``False``.

    Returns
    -------
    Tensor
        Atom-resolved two-body dispersion energy.

    Raises
    ------
    ValueError
        If `nbl` does not match `structure` or does not cover `cutoff`.
    """
    nbl.check_compatible(structure, cutoff)

    values_of = slot_values(structure, c6, rvdw_table, r4r2_table)

    def pair_contributions(
        idx_i: Tensor, idx_j: Tensor, mask: Tensor, shift: Tensor
    ) -> tuple[Tensor, Tensor]:
        distance_squared, c6_pair, radii = values_of(idx_i, idx_j, shift)

        # The list may be wider than `cutoff` (skin, or built at a larger
        # cutoff for reuse), so its own mask is not enough. Replaced before
        # the square root: a padded slot is `sqrt(0)` otherwise, and its
        # derivative is infinite.
        mask = mask & (distance_squared <= cutoff * cutoff)
        distances = torch.sqrt(torch.where(mask, distance_squared, 1.0))

        # Padded slots are masked by the kernel.
        kernel = pair_term(
            distances, mask, c6_pair, radii, damping, param, cutoff, width
        )
        contribution = -0.5 * c6_pair * kernel
        return contribution, contribution

    energy = sum_over_neighborlist(
        nbl,
        pair_contributions,
        structure.positions.reshape(-1, 3),
        mode="recompute" if checkpoint else "graph",
    )
    return energy.reshape(structure.numbers.shape)
