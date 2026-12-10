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
"""
Smooth two- and three-body cutoffs for periodic cells, against s-dftd3:
energy, gradient and virial, over pairs built beforehand, and the strain
derivative by central differences, which with a smooth cutoff needs no
distance to stay clear of it; and under the transforms.
"""

from __future__ import annotations

import pytest
import torch
from tad_mctc import Structure
from tad_mctc.io.structure import pack_structures
from tad_mctc.tools.testing import requires_compile
from tad_mctc.typing import DD, Callable, Tensor

from tad_dftd3 import dftd3
from tad_dftd3.cutoff import Cutoff
from tad_dftd3.pairs import Pairs

from ..cells import TRICLINIC, cells, param_atm_on, random_cell
from ..conftest import DEVICE, compile_test
from ..reference import reference_energy_per_atom, reference_gradient

# the images between 8 and 14 Bohr are switched off smoothly
cutoff = Cutoff(cn=15.0, disp2=14.0, width2=6.0, disp3=10.0, width3=4.0)

CELLS = ["urea", "nacl", "periodic_triclinic"]

tol = 1e-12

DD64: DD = {"device": DEVICE, "dtype": torch.double}


@pytest.mark.parametrize("name", CELLS)
def test_energy_matches_reference(name: str) -> None:
    structure = cells[name].to(DEVICE)
    par = param_atm_on(DD64)

    ref = reference_energy_per_atom(structure, par, cutoff=cutoff)
    pairs = Pairs.build(structure, cutoff)
    energy = dftd3(structure, par, cutoff=cutoff, pairs=pairs)

    torch.testing.assert_close(energy, ref, atol=tol, rtol=0)

    # only meaningful if the switches change the result
    hard = Cutoff(cn=15.0, disp2=14.0, disp3=10.0)
    assert not torch.allclose(
        energy, dftd3(structure, par, cutoff=hard), atol=1e-9, rtol=0
    )


@pytest.mark.parametrize("name", CELLS)
def test_gradient_and_virial_match_reference(name: str) -> None:
    structure = cells[name].to(DEVICE)
    par = param_atm_on(DD64)
    ref_grad, ref_virial = reference_gradient(structure, par, cutoff=cutoff)

    lattice = structure.lattice
    assert lattice is not None
    strain = torch.zeros(3, 3, requires_grad=True, **DD64)
    positions = structure.positions.clone().requires_grad_(True)
    deformed = structure.replace(
        positions=positions + positions @ strain,
        lattice=lattice + lattice @ strain,
    )
    pairs = Pairs.build(deformed, cutoff)
    energy = dftd3(deformed, par, cutoff=cutoff, pairs=pairs).sum()
    grad, virial = torch.autograd.grad(energy, (positions, strain))

    torch.testing.assert_close(grad, ref_grad, atol=tol, rtol=0)
    torch.testing.assert_close(virial, ref_virial, atol=tol, rtol=0)


def test_virial_finite_difference_without_guard() -> None:
    """
    Central differences of the energy against the virial. With the hard
    cutoffs of `test_strain.py` this needs every pair to stay clear of the
    cutoff; with the smooth one, no pair crosses a discontinuity.
    """
    structure = cells["periodic_triclinic"].to(DEVICE)
    par = param_atm_on(DD64)
    lattice = structure.lattice
    assert lattice is not None

    def energy(strain: Tensor) -> Tensor:
        deformed = structure.replace(
            positions=structure.positions + structure.positions @ strain,
            lattice=lattice + lattice @ strain,
        )
        return dftd3(deformed, par, cutoff=cutoff).sum()

    zero = torch.zeros(3, 3, requires_grad=True, **DD64)
    (virial,) = torch.autograd.grad(energy(zero), zero)

    step = 1e-5
    for i in range(3):
        for j in range(3):
            strain = torch.zeros(3, 3, **DD64)
            strain[i, j] = step
            numerical = (energy(strain) - energy(-strain)) / (2 * step)
            torch.testing.assert_close(
                numerical.item(), virial[i, j].item(), atol=1e-10, rtol=0.0
            )


short = Cutoff(cn=9.0, disp2=10.0, disp3=8.0, width2=4.0, width3=3.0)


def _cells() -> Structure:
    return pack_structures(
        [random_cell(TRICLINIC, n, DD64, seed=n) for n in (3, 4)]
    )


@pytest.mark.parametrize("jac", ["jacrev", "jacfwd"])
def test_vmap_jac(jac: str) -> None:
    """Position and lattice gradients of a batch of cells, under `vmap`."""
    batch = _cells()
    three_body = True
    pairs = Pairs.build_stacked(batch, short, three_body=three_body)
    par = param_atm_on(DD64)
    assert batch.lattice is not None and batch.periodic is not None

    def energy_at(
        cut: Cutoff,
    ) -> Callable[[Tensor, Tensor, Tensor, Tensor, Pairs], Tensor]:
        def energy(
            n: Tensor, p: Tensor, lat: Tensor, per: Tensor, pairs: Pairs
        ) -> Tensor:
            cell = Structure(numbers=n, positions=p, lattice=lat, periodic=per)
            return dftd3(cell, par, pairs=pairs, cutoff=cut).sum()

        return energy

    energy = energy_at(short)
    args = (batch.numbers, batch.positions, batch.lattice, batch.periodic)
    ref = []
    for i in range(2):
        single = [a[i] for a in args]
        cell = Structure(
            numbers=single[0],
            positions=single[1],
            lattice=single[2],
            periodic=single[3],
        )
        own = Pairs.build(cell, short, three_body=three_body)
        ref.append(torch.func.jacrev(energy, argnums=(1, 2))(*single, own))
    out = torch.func.vmap(getattr(torch.func, jac)(energy, argnums=(1, 2)))(
        *args, pairs
    )

    for k in range(2):
        r = torch.stack([ref[i][k] for i in range(2)])
        torch.testing.assert_close(out[k], r, atol=1e-10, rtol=0)

    # only meaningful if the switch changes the result
    hard = Cutoff(cn=9.0, disp2=10.0, disp3=8.0)
    hard_out = torch.func.vmap(energy_at(hard))(*args, pairs)
    assert not torch.allclose(
        torch.func.vmap(energy)(*args, pairs), hard_out, atol=1e-8, rtol=0
    )


def test_jacrev_jacfwd_hessian() -> None:
    """Reverse, forward and mixed derivatives with respect to the lattice."""
    structure = cells["periodic_triclinic"].to(DEVICE)
    pairs = Pairs.build(structure, short)
    par = param_atm_on(DD64)

    def energy(lat: Tensor) -> Tensor:
        cell = structure.replace(lattice=lat)
        return dftd3(cell, par, pairs=pairs, cutoff=short).sum()

    rev = torch.func.jacrev(energy)(structure.lattice)
    fwd = torch.func.jacfwd(energy)(structure.lattice)
    torch.testing.assert_close(fwd, rev, atol=1e-10, rtol=0)

    ref = torch.func.jacrev(torch.func.jacrev(energy))(structure.lattice)
    mixed = torch.func.jacfwd(torch.func.jacrev(energy))(structure.lattice)
    torch.testing.assert_close(mixed, ref, atol=1e-9, rtol=0)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_fullgraph() -> None:
    structure = cells["periodic_triclinic"].to(DEVICE)
    pairs = Pairs.build(structure, short)
    par = param_atm_on(DD64)

    def energy(s: Structure) -> Tensor:
        return dftd3(s, par, pairs=pairs, cutoff=short)

    out = compile_test(energy, fullgraph=True)(structure)
    torch.testing.assert_close(out, energy(structure), atol=1e-10, rtol=0.0)
