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

The two-body dispersion energy, one function per way of enumerating the
pairs, without any dispatch between them (that is done by
:func:`tad_dftd3.disp.dispersion2`):

- all pairs of a molecule, or of a cell with every periodic image of its
  shifts within the cutoff, ``O(nat**2 * n_shift)`` memory;
- :func:`dispersion2_sparse`: the pairs of a neighbour list, for a molecule
  or a cell.

Both call the damped kernel of a pair, :func:`pair_term`, as the three-body
enumerations of :mod:`tad_dftd3.threebody` share
:func:`~tad_dftd3.threebody.atm_term`. The enumeration supplies the
distances and which pairs to keep, and multiplies the kernel by C6 (after
summing over the images of a pair, for a cell).

The C6 coefficients and radii of the pairs, and the conventions of a
neighbour list, are those of :mod:`tad_dftd3.pairvalues`, shared with the
three-body term.
"""

from __future__ import annotations

import torch
from tad_mctc import storch
from tad_mctc.batch import real_pairs
from tad_mctc.io.structure import Structure
from tad_mctc.ncoord.common import _periodic_images, sum_over_neighborlist
from tad_mctc.neighbor.images import PeriodicShifts
from tad_mctc.neighbor.list import NeighborList
from tad_mctc.typing import DD, TableFunction, Tensor

from . import defaults
from .cutoff import smooth_cutoff
from .damping.base import PairData, TwoBodyDamping
from .damping.param import DampingParam
from .model.c6 import AtomicC6
from .pairvalues import PairRadii, pair_radii, slot_values

__all__ = ["dispersion2_sparse", "pair_term"]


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


def _dispersion2_dense(
    structure: Structure,
    param: DampingParam,
    c6: Tensor,
    shifts: PeriodicShifts | None,
    *,
    damping: TwoBodyDamping,
    rvdw_table: Tensor | TableFunction | None,
    r4r2_table: Tensor | TableFunction | None,
    cutoff: float,
    width: float,
) -> Tensor:
    """
    Two-body energy over all pairs of a molecule, ``(..., nat, nat)``, or of
    a cell with every periodic image of its `shifts`,
    ``(..., nat, nat, n_shift)``.
    """
    if shifts is not None:
        # Also rejects shifts for a molecule, which would be ignored.
        shifts.check_compatible(structure, cutoff)
    elif structure.lattice is not None:
        raise ValueError(
            "'structure' is a periodic cell, but no periodic image shifts "
            "were given (see 'DensePairs.build')."
        )

    numbers, positions = structure.numbers, structure.positions

    # Ones for padding atoms, see `tad_dftd3.pairvalues`; the distances are
    # replaced by ones too, and masked by the kernel.
    radii = pair_radii(structure, rvdw_table, r4r2_table)
    c6_pairs = c6

    if shifts is None:
        distances, keep = _molecular_distances(numbers, positions, cutoff)
    else:
        distances, keep = _periodic_distances(structure, shifts, cutoff)

        # One entry per pair and image, all with the pair's values.
        radii = radii.map(lambda value: value.unsqueeze(-1))
        c6_pairs = c6.unsqueeze(-1)

    kernel = pair_term(
        distances, keep, c6_pairs, radii, damping, param, cutoff, width
    )

    if shifts is not None:
        # C6 is the same for every image of a pair, so the damped terms are
        # summed over the images first and multiplied per pair.
        kernel = kernel.sum(dim=-1)

    return -0.5 * torch.sum(c6 * kernel, dim=-1)


def _molecular_distances(
    numbers: Tensor, positions: Tensor, cutoff: float
) -> tuple[Tensor, Tensor]:
    """
    Distances between all atoms of a molecule, ``(..., nat, nat)``, and
    which of them are pairs within `cutoff`.
    """
    dd: DD = {"device": positions.device, "dtype": positions.dtype}

    mask = real_pairs(numbers, mask_diagonal=True)
    # One in the masked entries, as in the periodic and sparse paths: a tiny
    # distance overflows `(rs6 * r0 / r)**14` of the zero-type dampings, and
    # the backward pass then multiplies the masked zero by infinity.
    distances = torch.where(
        mask,
        storch.cdist(positions, positions, p=2),
        torch.tensor(1.0, **dd),
    )

    keep = mask * (distances <= cutoff)
    return distances, keep


def _periodic_distances(
    cell: Structure, shifts: PeriodicShifts, cutoff: float
) -> tuple[Tensor, Tensor]:
    """
    Distances from every atom of a cell to every periodic image of every
    atom, ``(..., nat, nat, n_shift)``, and which of them are pairs within
    `cutoff`. Entry ``(i, j, image)`` is the distance from atom ``i`` to
    that image of atom ``j``.

    Differentiable in the positions and the lattice to any order: the shift
    table is integer data, and folding into the central cell only adds
    whole lattice vectors.
    """
    assert cell.lattice is not None and cell.periodic is not None

    # The same images as the coordination number of tad-mctc: the atoms
    # folded into the central cell (which the shifts are built for, as in
    # s-dftd3), the Cartesian translation of each image, and which
    # `(i, j, image)` entries are pairs.
    images = _periodic_images(
        cell.numbers, cell.positions, cell.lattice, shifts.shifts, cell.periodic
    )
    assert images.translations is not None
    positions = images.positions

    # (..., nat, nat, 3): entry `(i, j)` points from atom `i` to atom `j`
    pair_vectors = positions.unsqueeze(-3) - positions.unsqueeze(-2)

    # (..., nat, nat, n_shift, 3)
    image_translations = images.translations[..., None, None, :, :]
    image_vectors = pair_vectors.unsqueeze(-2) + image_translations
    distance_squared = torch.sum(image_vectors * image_vectors, dim=-1)

    keep = images.valid & (distance_squared <= cutoff * cutoff)

    # Replaced before the square root, not after: an atom with itself at
    # the zero shift has a distance of zero, where the derivative of the
    # square root is infinite and would turn the masked gradient into NaN.
    distances = torch.sqrt(torch.where(keep, distance_squared, 1.0))

    return distances, keep


def dispersion2_sparse(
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
    image, so every entry carries the ``-0.5`` of the dense sum.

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
