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
Testing `torch.compile(fullgraph=True)` of the periodic energy, with the
pairs built beforehand.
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

from ..cells import cells, param, random_cell
from ..conftest import DEVICE, FORWARD_MODE_BACKEND, compile_test

pytestmark = pytest.mark.usefixtures("reset_dynamo")

tol = 1e-10

cutoff = Cutoff(cn=10.0, disp2=12.0)


def _pairs(structure: Structure) -> Pairs:
    """The pairs of the terms, built beforehand as compilation needs."""
    return Pairs.build(structure, cutoff, three_body=False)


def _batch() -> Structure:
    """A padded batch of two cells of different shape and periodicity."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    return pack_structures(
        [
            cells["periodic_triclinic"].to(DEVICE),
            random_cell(
                6.0 * torch.eye(3, dtype=torch.double),
                3,
                dd,
                seed=32,
                periodic=torch.tensor([True, False, True], device=DEVICE),
            ),
        ]
    )


@requires_compile
def test_fullgraph() -> None:
    """
    A single graph for a cell, from a cold start. The cell is an argument
    of the compiled function, as a `Structure`, also when one is replaced.
    """
    structure = cells["periodic_triclinic"].to(DEVICE)
    pairs = _pairs(structure)
    par = {**param}

    def energy(s: Structure) -> Tensor:
        return dftd3(s, par, pairs=pairs, cutoff=cutoff)

    compiled = compile_test(energy, fullgraph=True)
    moved = structure.replace(positions=structure.positions + 0.1)
    for s in (structure, moved):
        torch.testing.assert_close(compiled(s), energy(s), atol=tol, rtol=0.0)


@requires_compile
def test_fullgraph_batch() -> None:
    """A padded batch of cells of different shape and periodicity."""
    batch = _batch()
    pairs = _pairs(batch)

    def energy(s: Structure) -> Tensor:
        return dftd3(s, param, pairs=pairs, cutoff=cutoff)

    ref = energy(batch)
    out = compile_test(energy, fullgraph=True)(batch)

    torch.testing.assert_close(out, ref, atol=tol, rtol=0.0)


@requires_compile
def test_fullgraph_autograd() -> None:
    """Gradients by `backward` through the compiled graph."""
    structure = cells["urea"].to(DEVICE)
    pairs = _pairs(structure)
    assert structure.lattice is not None

    def energy(p: Tensor, lat: Tensor) -> Tensor:
        cell = structure.replace(positions=p, lattice=lat)
        return dftd3(cell, param, pairs=pairs, cutoff=cutoff).sum()

    def gradients(fn: Callable[..., Tensor]) -> tuple[Tensor, ...]:
        assert structure.lattice is not None
        p = structure.positions.clone().requires_grad_(True)
        lat = structure.lattice.clone().requires_grad_(True)
        return torch.autograd.grad(fn(p, lat), (p, lat))

    ref = gradients(energy)
    out = gradients(compile_test(energy, fullgraph=True))

    for r, o in zip(ref, out):
        torch.testing.assert_close(o, r, atol=tol, rtol=0.0)


@requires_compile
def test_fullgraph_vmap_jacrev() -> None:
    """
    Compiled gradients with respect to positions and lattice, of a padded
    batch of cells under `vmap`, over the pairs of each cell, stacked.
    (Compiled forward mode: :func:`test_fullgraph_hessian`.)
    """
    batch = _batch()
    pairs = Pairs.build_stacked(batch, cutoff, three_body=False)
    numbers, periodic = batch.numbers, batch.periodic
    assert batch.lattice is not None and periodic is not None

    def energy(
        n: Tensor, p: Tensor, lat: Tensor, per: Tensor, pairs: Pairs
    ) -> Tensor:
        cell = Structure(numbers=n, positions=p, lattice=lat, periodic=per)
        return dftd3(cell, param, pairs=pairs, cutoff=cutoff).sum()

    jac = torch.func.vmap(torch.func.jacrev(energy, argnums=(1, 2)))

    def grad(p: Tensor, lat: Tensor) -> tuple[Tensor, Tensor]:
        return jac(numbers, p, lat, periodic, pairs)

    ref = grad(batch.positions, batch.lattice)
    out = compile_test(grad, fullgraph=True)(batch.positions, batch.lattice)

    for r, o in zip(ref, out):
        torch.testing.assert_close(o, r, atol=tol, rtol=0.0)


@requires_compile
def test_fullgraph_hessian() -> None:
    """Compiled forward-over-reverse Hessian with respect to the lattice."""
    structure = cells["periodic_triclinic"].to(DEVICE)
    pairs = _pairs(structure)

    def energy(lat: Tensor) -> Tensor:
        cell = structure.replace(lattice=lat)
        return dftd3(cell, param, pairs=pairs, cutoff=cutoff).sum()

    hessian = torch.func.jacfwd(torch.func.jacrev(energy))
    ref = hessian(structure.lattice)
    # Forward mode on `aot_eager`, see `FORWARD_MODE_BACKEND`.
    compiled = compile_test(
        hessian, fullgraph=True, backend=FORWARD_MODE_BACKEND
    )
    out = compiled(structure.lattice)

    torch.testing.assert_close(out, ref, atol=tol, rtol=0.0)
