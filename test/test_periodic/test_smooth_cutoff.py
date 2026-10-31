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
Smooth two-body cutoff for periodic cells, against s-dftd3: energy, gradient
and virial, dense and over a neighbour list, and the strain derivative by
central differences, which with a smooth cutoff needs no distance to stay
clear of it. The smooth three-body cutoff of a cell is in ``test_atm.py``.
"""

from __future__ import annotations

import pytest
import torch
from tad_mctc import Structure
from tad_mctc.io.structure import pack_structures
from tad_mctc.tools.testing import requires_compile
from tad_mctc.typing import DD, Tensor

from tad_dftd3 import dftd3
from tad_dftd3.cutoff import Cutoff
from tad_dftd3.pairs import DensePairs, SparsePairs

from ..cells import TRICLINIC, cells, param_on, random_cell
from ..conftest import DEVICE, compile_test
from ..reference import reference_energy_per_atom, reference_gradient
from ..utils import pairs_for

# the images between 8 and 14 Bohr are switched off smoothly
cutoff = Cutoff(cn=15.0, disp2=14.0, width2=6.0)

tol = 1e-12

DD64: DD = {"device": DEVICE, "dtype": torch.double}


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("name", list(cells))
def test_energy_matches_reference(name: str, sparse: bool) -> None:
    structure = cells[name].to(DEVICE)
    par = param_on(DD64)

    ref = reference_energy_per_atom(structure, par, cutoff=cutoff)
    pairs = pairs_for(structure, cutoff, sparse)
    energy = dftd3(structure, par, cutoff=cutoff, pairs=pairs)

    assert pytest.approx(ref.cpu(), abs=tol, rel=0) == energy.cpu()


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("name", list(cells))
def test_gradient_and_virial_match_reference(name: str, sparse: bool) -> None:
    structure = cells[name].to(DEVICE)
    par = param_on(DD64)
    ref_grad, ref_virial = reference_gradient(structure, par, cutoff=cutoff)

    lattice = structure.lattice
    assert lattice is not None
    strain = torch.zeros(3, 3, requires_grad=True, **DD64)
    positions = structure.positions.clone().requires_grad_(True)
    deformed = structure.replace(
        positions=positions + positions @ strain,
        lattice=lattice + lattice @ strain,
    )
    pairs = pairs_for(deformed, cutoff, sparse)
    energy = dftd3(deformed, par, cutoff=cutoff, pairs=pairs).sum()
    grad, virial = torch.autograd.grad(energy, (positions, strain))

    assert pytest.approx(ref_grad.cpu(), abs=tol, rel=0) == grad.cpu()
    assert pytest.approx(ref_virial.cpu(), abs=tol, rel=0) == virial.cpu()


def test_batch_matches_reference() -> None:
    cells_ = [random_cell(TRICLINIC, n, DD64, seed=n) for n in (3, 5)]
    par = param_on(DD64)

    energy = dftd3(pack_structures(cells_), par, cutoff=cutoff)

    for i, cell in enumerate(cells_):
        ref = reference_energy_per_atom(cell, par, cutoff=cutoff)
        nat = ref.shape[-1]
        assert pytest.approx(ref.cpu(), abs=tol, rel=0) == energy[i, :nat].cpu()


@pytest.mark.parametrize("name", ["urea", "periodic_triclinic"])
def test_virial_finite_difference_without_guard(name: str) -> None:
    """
    Central differences of the energy against the virial. With the hard
    cutoffs of `test_strain.py` this needs every pair to stay clear of the
    cutoff; with the smooth one, no pair crosses a discontinuity.
    """
    structure = cells[name].to(DEVICE)
    par = param_on(DD64)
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
            assert pytest.approx(virial[i, j].item(), abs=1e-10) == (
                numerical.item()
            )


def test_list_of_unstrained_cell_with_skin() -> None:
    structure = cells["urea"].to(DEVICE)
    par = param_on(DD64)
    pairs = SparsePairs.build(structure, cutoff, three_body=False, skin=1.0)

    gen = torch.Generator().manual_seed(3)
    strain = 5e-3 * torch.randn(
        3, 3, generator=gen, dtype=torch.double, device="cpu"
    )
    strain = strain.to(DEVICE)
    lattice = structure.lattice
    assert lattice is not None
    deformed = structure.replace(
        positions=structure.positions + structure.positions @ strain,
        lattice=lattice + lattice @ strain,
    )

    dense = dftd3(deformed, par, cutoff=cutoff, pairs=DensePairs())
    listed = dftd3(deformed, par, cutoff=cutoff, pairs=pairs)
    assert pytest.approx(dense.cpu(), abs=tol, rel=0) == listed.cpu()


########################################################################
# Transforms

# the switching regions of both terms hold many images of these cells
short = Cutoff(cn=9.0, disp2=10.0, disp3=8.0, width2=4.0, width3=3.0)


def _cells() -> Structure:
    return pack_structures(
        [random_cell(TRICLINIC, n, DD64, seed=n) for n in (3, 4)]
    )


def _pairs(structure: Structure) -> DensePairs:
    """Built beforehand: data dependent."""
    return DensePairs.build(structure, short)


def _par(s9: float | None) -> dict[str, Tensor | float]:
    """Without `s9` (no three-body term) for `vmap` and `torch.compile`: the
    dense periodic ATM term selects its triples eagerly (`torch.nonzero`)."""
    if s9 is None:
        return param_on(DD64)
    return {**param_on(DD64), "s9": torch.tensor(s9, **DD64)}


@pytest.mark.parametrize("jac", ["jacrev", "jacfwd"])
def test_vmap_jac(jac: str) -> None:
    """Position and lattice gradients of a batch of cells, under `vmap`."""
    batch = _cells()
    pairs = _pairs(batch)
    par = _par(None)
    assert batch.lattice is not None and batch.periodic is not None

    def energy(n: Tensor, p: Tensor, lat: Tensor, per: Tensor) -> Tensor:
        cell = Structure(numbers=n, positions=p, lattice=lat, periodic=per)
        return dftd3(cell, par, pairs=pairs, cutoff=short).sum()

    args = (batch.numbers, batch.positions, batch.lattice, batch.periodic)
    ref = [
        torch.func.jacrev(energy, argnums=(1, 2))(*(a[i] for a in args))
        for i in range(2)
    ]
    out = torch.func.vmap(getattr(torch.func, jac)(energy, argnums=(1, 2)))(
        *args
    )

    for k in range(2):
        r = torch.stack([ref[i][k] for i in range(2)])
        assert pytest.approx(r.cpu(), abs=1e-10, rel=0) == out[k].cpu()

    # only meaningful if the switch changes the result
    hard = Cutoff(cn=9.0, disp2=10.0, disp3=8.0)
    hard_out = torch.func.vmap(
        lambda n, p, lat, per: dftd3(
            Structure(numbers=n, positions=p, lattice=lat, periodic=per),
            par,
            pairs=pairs,
            cutoff=hard,
        ).sum()
    )(*args)
    assert not torch.allclose(
        torch.func.vmap(energy)(*args), hard_out, atol=1e-8, rtol=0
    )


@pytest.mark.parametrize("s9", [None, 1.0])
def test_jacrev_jacfwd_hessian(s9: float | None) -> None:
    """Reverse, forward and mixed derivatives with respect to the lattice."""
    structure = cells["periodic_triclinic"].to(DEVICE)
    pairs = _pairs(structure)
    par = _par(s9)

    def energy(lat: Tensor) -> Tensor:
        cell = structure.replace(lattice=lat)
        return dftd3(cell, par, pairs=pairs, cutoff=short).sum()

    rev = torch.func.jacrev(energy)(structure.lattice)
    fwd = torch.func.jacfwd(energy)(structure.lattice)
    assert pytest.approx(rev.cpu(), abs=1e-10, rel=0) == fwd.cpu()

    ref = torch.func.jacrev(torch.func.jacrev(energy))(structure.lattice)
    mixed = torch.func.jacfwd(torch.func.jacrev(energy))(structure.lattice)
    assert pytest.approx(ref.cpu(), abs=1e-9, rel=0) == mixed.cpu()


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_fullgraph() -> None:
    structure = cells["periodic_triclinic"].to(DEVICE)
    pairs = _pairs(structure)
    par = _par(None)

    def energy(s: Structure) -> Tensor:
        return dftd3(s, par, pairs=pairs, cutoff=short)

    out = compile_test(energy, fullgraph=True)(structure)
    assert pytest.approx(energy(structure).cpu(), abs=1e-10) == out.cpu()
