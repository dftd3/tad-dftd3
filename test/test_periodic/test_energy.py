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
Periodic dispersion energy against s-dftd3, with the three-body term.

Every atom is paired with every periodic image of every atom within the
cutoff of each term, and forms a triple with every pair of atoms or images
within the cutoff of the three-body term, also with images of itself. The
atom-resolved energies are compared to s-dftd3's, reconstructed from its
pairwise energies (see ``test/reference.py``). The cutoff of the three-body
term is kept short, as the number of triples grows with its sixth power.

With ``cutoff=None`` both implementations use their own default cutoffs, so
that test also checks that the defaults agree for a cell, where the cutoffs
decide which images contribute (without the three-body term, whose default
cutoff of 40 Bohr would make it slow).
"""

from __future__ import annotations

import pytest
import torch
from tad_mctc import Structure
from tad_mctc.io.structure import pack_structures
from tad_mctc.typing import DD, Tensor

from tad_dftd3 import dftd3, disp
from tad_dftd3.cutoff import Cutoff
from tad_dftd3.pairs import Pairs

from ..cells import TRICLINIC, cells, param_atm_on, param_on, random_cell
from ..conftest import DEVICE
from ..reference import reference_energy_per_atom, reference_pairwise
from ..utils import c6_of

# short enough to cut images of the cells below, so that it matters
cutoff = Cutoff(cn=15.0, disp2=20.0, disp3=10.0)

tol = 1e-12

DD64: DD = {"device": DEVICE, "dtype": torch.double}


def _check(
    structure: Structure,
    cut: Cutoff | None = cutoff,
    par: dict[str, Tensor | float] | None = None,
) -> Tensor:
    """
    The energy of `structure`, after checking it against s-dftd3 at the
    same cutoffs (``None`` for both at their own defaults), with the
    three-body term unless `par` is given.
    """
    par = param_atm_on(DD64) if par is None else par
    ref = reference_energy_per_atom(structure, par, cutoff=cut)
    energy = dftd3(structure, par, cutoff=cut or Cutoff())

    assert energy.shape == structure.numbers.shape
    torch.testing.assert_close(energy, ref, atol=tol, rtol=0)
    return energy


@pytest.mark.parametrize("name", ["urea", "diamond", "periodic_one_atom"])
def test_crystal_default_cutoffs(name: str) -> None:
    """Both implementations at their own (default) cutoffs."""
    _check(cells[name].to(DEVICE), cut=None, par=param_on(DD64))


@pytest.mark.parametrize("name", list(cells))
def test_crystal(name: str) -> None:
    """Both implementations at the same, non-default cutoffs."""
    structure = cells[name].to(DEVICE)
    energy = _check(structure)

    # only meaningful if the cutoff, and the three-body term, change it
    two_body = dftd3(structure, param_on(DD64), cutoff=cutoff)
    default = dftd3(structure, param_on(DD64))
    assert not torch.allclose(two_body, default, atol=1e-8, rtol=0)
    assert not torch.allclose(energy, two_body, atol=1e-8, rtol=0)


def test_crystal_float32() -> None:
    dd: DD = {"device": DEVICE, "dtype": torch.float}
    structure = cells["urea"].to(DEVICE)

    ref = reference_energy_per_atom(
        structure, param_atm_on(DD64), cutoff=cutoff
    )
    energy = dftd3(structure.to(**dd), param_atm_on(dd), cutoff=cutoff)

    assert energy.dtype == torch.float
    torch.testing.assert_close(energy.double(), ref, atol=1e-6, rtol=1e-5)


def test_self_images() -> None:
    """A cell so small that every atom interacts, and forms triples, with
    its own images."""
    lattice = 4.5 * torch.eye(3, dtype=torch.double)
    _check(random_cell(lattice, 3, DD64, seed=0))


def test_two_body_pairwise() -> None:
    """
    The two-body term alone, from a given C6, against s-dftd3's additive
    pairwise energies.
    """
    structure = cells["periodic_triclinic"].to(DEVICE)

    # the C6 of the full model, as the matrix, so that s-dftd3 sees the same
    c6 = c6_of(structure, cutoff).dense()

    two_body, _ = reference_pairwise(structure, param_on(DD64), cutoff=cutoff)
    nbl = Pairs.build(structure, cutoff, three_body=False).disp2
    energy = disp.dispersion2(
        structure, param_on(DD64), c6, pairs=nbl, cutoff=cutoff
    )

    torch.testing.assert_close(energy, two_body.sum(-1), atol=tol, rtol=0)


def test_unwrapped_positions() -> None:
    """
    Atoms moved by whole lattice vectors, far outside the cell: the same
    crystal, so the same energy, also in s-dftd3.
    """
    structure = cells["periodic_triclinic"].to(DEVICE)
    assert structure.lattice is not None

    generator = torch.Generator().manual_seed(0)
    offsets = torch.randint(
        -5, 6, structure.positions.shape, generator=generator, device="cpu"
    )
    unwrapped = structure.positions + offsets.to(**DD64) @ structure.lattice

    energy = _check(structure.replace(positions=unwrapped))
    wrapped = dftd3(structure, param_atm_on(DD64), cutoff=cutoff)
    torch.testing.assert_close(energy, wrapped, atol=tol, rtol=0)


@pytest.mark.parametrize(
    "periodic",
    [
        [True, True, False],
        [False, True, True],
        [True, False, False],
        [False, False, True],
    ],
)
def test_low_dimensional(periodic: list[bool]) -> None:
    """
    Slabs and chains of a triclinic cell. Along the periodic axes the atoms
    lie outside the cell; along the open axes inside it, because s-dftd3
    folds those too (see ``test/reference.py``).
    """
    mask = torch.tensor(periodic, device=DEVICE)
    structure = random_cell(TRICLINIC, 6, DD64, seed=3, periodic=mask)
    assert structure.lattice is not None

    generator = torch.Generator().manual_seed(3)
    offsets = torch.randint(
        -3, 4, structure.positions.shape, generator=generator, device="cpu"
    )
    offsets = torch.where(mask.cpu(), offsets, torch.zeros_like(offsets))
    unwrapped = structure.positions + offsets.to(**DD64) @ structure.lattice

    _check(structure.replace(positions=unwrapped))


def test_short_vector_along_open_axis() -> None:
    """
    A slab whose open axis has a short placeholder lattice vector: its
    images would be within the cutoff, but do not exist.
    """
    lattice = torch.diag(torch.tensor([7.0, 7.5, 2.0], dtype=torch.double))
    mask = torch.tensor([True, True, False], device=DEVICE)
    _check(random_cell(lattice, 5, DD64, seed=5, periodic=mask))


def test_no_periodic_axis_is_a_molecule() -> None:
    mask = torch.tensor([False, False, False], device=DEVICE)
    structure = random_cell(TRICLINIC, 6, DD64, seed=6, periodic=mask)
    molecule = Structure(
        numbers=structure.numbers, positions=structure.positions
    )

    energy = _check(structure)
    torch.testing.assert_close(energy, _check(molecule), atol=tol, rtol=0)


def test_batch() -> None:
    """
    Cells of different shapes, sizes and periodicity in one padded batch:
    each is its own energy, and the padding is exactly zero.
    """
    systems = [
        cells["urea"].to(DEVICE),
        cells["periodic_triclinic"].to(DEVICE),
        random_cell(
            TRICLINIC,
            4,
            DD64,
            seed=7,
            periodic=torch.tensor([True, True, False], device=DEVICE),
        ),
    ]
    batch = pack_structures(systems)

    energy = dftd3(batch, param_atm_on(DD64), cutoff=cutoff)

    assert energy.shape == batch.numbers.shape
    for i, system in enumerate(systems):
        nat = system.numbers.shape[-1]
        ref = reference_energy_per_atom(
            system, param_atm_on(DD64), cutoff=cutoff
        )
        torch.testing.assert_close(energy[i, :nat], ref, atol=tol, rtol=0)
        assert (energy[i, nat:] == 0).all()


def test_batch_shared_lattice() -> None:
    """A batch of geometries in the same cell, with one ``(3, 3)`` lattice."""
    first = random_cell(TRICLINIC, 4, DD64, seed=8)
    second = first.replace(
        positions=random_cell(TRICLINIC, 4, DD64, seed=9).positions
    )
    batch = Structure(
        numbers=torch.stack([first.numbers, second.numbers]),
        positions=torch.stack([first.positions, second.positions]),
        lattice=first.lattice,
    )

    energy = dftd3(batch, param_atm_on(DD64), cutoff=cutoff)

    for i, system in enumerate([first, second]):
        ref = reference_energy_per_atom(
            system, param_atm_on(DD64), cutoff=cutoff
        )
        torch.testing.assert_close(energy[i], ref, atol=tol, rtol=0)


def test_given_pairs() -> None:
    """
    Pairs built beforehand give the same energy, also if they cover more
    images than needed, at larger cutoffs or with a skin.
    """
    structure = cells["periodic_triclinic"].to(DEVICE)
    p = param_atm_on(DD64)
    ref = reference_energy_per_atom(structure, p, cutoff=cutoff)

    wide = Cutoff(cn=20.0, disp2=25.0, disp3=15.0)
    for pairs in (
        Pairs.build(structure, cutoff),
        Pairs.build(structure, wide),
        Pairs.build(structure, cutoff, skin=2.0),
    ):
        energy = dftd3(structure, p, cutoff=cutoff, pairs=pairs)
        torch.testing.assert_close(energy, ref, atol=tol, rtol=0)
