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
Pair values
===========

What the two- and three-body terms read of a pair of atoms besides its
distance: its C6 coefficient and its radii (:class:`PairRadii`), as s-dftd3
passes ``c6``, ``rvdw`` and ``r4r2`` to every term. They are formed here for
every way of enumerating the pairs:

- :func:`pair_radii`: all pairs of a structure, ``(..., nat, nat)``, for
  the dense terms;
- :func:`slot_values`: the slots of a neighbour list, with the squared
  distance of each, for the sparse terms.

Padding atoms look up the dummy entry 0 of the element tables, which is
zero, and a damping divides by the radii (and takes the square root of
``qq``, whose gradient is infinite at zero). Masking only the output does not
help (``0 * inf = NaN``), so the radii are one for padding atoms.

The neighbour lists follow the conventions of
:func:`tad_mctc.ncoord.common.sum_over_neighborlist`:

- A batch is one flat system: atom ``i`` of system ``b`` is ``b * nat + i``,
  and entry ``(a, b)`` of a pair table ``(..., nat, nat)`` is
  ``table.reshape(-1, nat)[a, b % nat]``.
- Padded slots point at a phantom atom appended to the positions.
- The positions are the ones given, not folded into the cell: the shift of
  each entry includes the fold.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import torch
from tad_mctc.io.structure import Structure
from tad_mctc.neighbor import pair_distance_squared, split_lattice
from tad_mctc.typing import TableFunction, Tensor

from .data.table import element_table
from .model.c6 import AtomicC6

__all__ = [
    "PairRadii",
    "SlotValues",
    "nonzero",
    "pair_radii",
    "pair_radii_of",
    "slot_values",
]


class PairRadii(NamedTuple):
    """The values of :class:`~tad_dftd3.damping.PairData` that follow from
    the elements of the two atoms alone, all finite and positive."""

    qq: Tensor
    """``3 * r4r2[i] * r4r2[j]``."""

    rdamp: Tensor
    """``sqrt(qq)``, the damping radius of the model, as in D4."""

    rvdw: Tensor
    """Van-der-Waals radius of the pair."""

    znum: Tensor
    """Sum of the atomic numbers of the pair."""

    def map(self, fn: Callable[[Tensor], Tensor]) -> PairRadii:
        """`fn` applied to every value, e.g. to index or broadcast them."""
        return PairRadii(*(fn(value) for value in self))


def nonzero(x: Tensor) -> Tensor:
    """`x`, with ones in place of zeros."""
    return torch.where(x != 0, x, torch.ones_like(x))


def pair_radii_of(
    z_i: Tensor, z_j: Tensor, rvdw: Tensor, r4r2: Tensor
) -> PairRadii:
    """
    The element-dependent values of the pairs ``(z_i, z_j)``.

    Parameters
    ----------
    z_i, z_j : Tensor
        Atomic numbers of the two atoms of each pair, zero for padding. They
        broadcast against each other, e.g. ``(nat, 1)`` and ``(1, nat)`` for
        all pairs of a molecule, or one entry per pair of a list.
    rvdw : Tensor
        Van-der-Waals radii, ``(nelem, nelem)``.
    r4r2 : Tensor
        Expectation values ``<r4>/<r2>``, ``(nelem,)``.

    Returns
    -------
    PairRadii
        Shaped like the broadcast of `z_i` and `z_j`, in the dtype of the
        tables.
    """
    r4r2_i = nonzero(r4r2[z_i])
    r4r2_j = nonzero(r4r2[z_j])
    qq = 3 * r4r2_i * r4r2_j
    return PairRadii(
        qq=qq,
        rdamp=torch.sqrt(qq),
        rvdw=nonzero(rvdw[z_i, z_j]),
        znum=nonzero(z_i + z_j).to(qq.dtype),
    )


def pair_radii(
    structure: Structure,
    rvdw_table: Tensor | TableFunction | None,
    r4r2_table: Tensor | TableFunction | None,
) -> PairRadii:
    """
    The radii of all pairs of atoms of `structure`, ``(..., nat, nat)``.

    Parameters
    ----------
    structure : Structure
        The system, a molecule, a batch or a periodic cell.
    rvdw_table, r4r2_table : Tensor | TableFunction | None
        Element tables, see :func:`tad_dftd3.disp.dispersion2`.

    Returns
    -------
    PairRadii
        Entry ``(i, j)`` is the pair of atoms ``i`` and ``j``.
    """
    numbers, positions = structure.numbers, structure.positions
    return pair_radii_of(
        numbers.unsqueeze(-1),
        numbers.unsqueeze(-2),
        element_table(rvdw_table, "rvdw_table", positions),
        element_table(r4r2_table, "r4r2_table", positions),
    )


class SlotValues(NamedTuple):
    """What the terms read of each slot of a list, all ``(n,)``."""

    distance_squared: Tensor
    """Squared distance of the pair, with the shift of the slot."""

    c6: Tensor
    """C6 coefficient of the pair."""

    radii: PairRadii
    """Radii of the pair."""


def slot_values(
    structure: Structure,
    c6: Tensor | AtomicC6,
    rvdw_table: Tensor | TableFunction | None,
    r4r2_table: Tensor | TableFunction | None,
) -> Callable[[Tensor, Tensor, Tensor], SlotValues]:
    """
    The values of the slots ``(idx_i, idx_j, shift)`` of a list, for any
    batch of its slots (a chunk of the list, or all its slots at once), in
    its conventions (see the module docstring).

    The tables know nothing about the phantom atom, so padded slots are
    clamped to a real index: their C6 and radii are those of the last atom,
    their distance is zero, and the caller masks them.

    Parameters
    ----------
    structure : Structure
        The system, a molecule, a batch or a periodic cell.
    c6 : Tensor | AtomicC6
        Atomic C6 dispersion coefficients, as a matrix or factored.
    rvdw_table, r4r2_table : Tensor | TableFunction | None
        Element tables, see :func:`tad_dftd3.disp.dispersion2`.

    Returns
    -------
    Callable[[Tensor, Tensor, Tensor], SlotValues]
        Function of the indices of the two atoms and the shift of each
        slot. The indices come as :func:`tad_mctc.neighbor.gather_index`
        returns them, not as the list stores them.
    """
    numbers, positions = structure.numbers, structure.positions
    rvdw = element_table(rvdw_table, "rvdw_table", positions)
    r4r2 = element_table(r4r2_table, "r4r2_table", positions)

    nat = positions.shape[-2]
    numbers_flat = numbers.reshape(-1)
    total_atoms = numbers_flat.shape[0]

    flat_positions = positions.reshape(-1, 3)
    padded_positions = torch.cat(
        [flat_positions, flat_positions.new_zeros(1, 3)]
    )
    shared_lattice, system_lattices = split_lattice(structure.lattice)
    if system_lattices is not None:
        system_lattices = torch.cat(
            [system_lattices, system_lattices.new_zeros(1, 3, 3)]
        )

    def values(idx_i: Tensor, idx_j: Tensor, shift: Tensor) -> SlotValues:
        distance_squared = pair_distance_squared(
            idx_i,
            idx_j,
            shift,
            padded_positions,
            shared_lattice=shared_lattice,
            system_lattices=system_lattices,
            atoms_per_system=nat,
        )
        real_i = idx_i.clamp(max=total_atoms - 1)
        real_j = idx_j.clamp(max=total_atoms - 1)
        radii = pair_radii_of(
            numbers_flat[real_i], numbers_flat[real_j], rvdw, r4r2
        )
        return SlotValues(
            distance_squared, _pair_c6(c6, real_i, real_j, nat), radii
        )

    return values


def _pair_c6(
    c6: Tensor | AtomicC6, idx_i: Tensor, idx_j: Tensor, nat: int
) -> Tensor:
    """
    The C6 coefficients of the pairs ``(idx_i, idx_j)`` of a list, in its flat
    numbering of the atoms of a batch.

    From an :class:`~tad_dftd3.model.AtomicC6`, as :meth:`D3Model
    <tad_dftd3.disp.D3Model>` passes it, they are computed per pair, and
    nothing of size ``nat**2`` is built. From the ``(..., nat, nat)``
    matrix, they are looked up, which is cheap in the forward pass but,
    when the matrix needs a gradient, creates one of its full size per chunk
    of pairs in the backward pass: quadratic in memory, cubic in time.

    Parameters
    ----------
    c6 : Tensor | AtomicC6
        Atomic C6 dispersion coefficients, as a matrix or factored.
    idx_i, idx_j : Tensor
        Flat indices of the two atoms of each pair, ``(n,)``.
    nat : int
        Atoms per system.

    Returns
    -------
    Tensor
        C6 coefficients of the pairs, ``(n,)``.
    """
    if isinstance(c6, AtomicC6):
        return c6.pair(idx_i, idx_j)
    return c6.reshape(-1, nat)[idx_i, idx_j % nat]
