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
Invalid input for a periodic cell: pairs that do not fit it, and the
three-body term of a cell through every entry point.
"""

from __future__ import annotations

import pytest
import torch
from tad_mctc import Structure
from tad_mctc.typing import Tensor

from tad_dftd3 import damping, dftd3, disp, threebody
from tad_dftd3.cutoff import Cutoff
from tad_dftd3.pairs import Pairs, Tiles

from ..cells import cells, param
from ..conftest import DEVICE
from ..utils import c6_of

cutoff = Cutoff(cn=10.0, disp2=12.0)

cell = cells["diamond"].to(DEVICE)
molecule = Structure(numbers=cell.numbers, positions=cell.positions)
assert cell.lattice is not None and cell.periodic is not None
lattice, periodic = cell.lattice, cell.periodic

c6 = torch.ones(8, 8, dtype=torch.double, device=DEVICE)


@pytest.mark.parametrize("built_for", ["cell", "molecule"])
def test_periodicity_must_match(built_for: str) -> None:
    """Pairs of the cell for the molecule of its atoms, and the reverse."""
    source, target = (cell, molecule)
    if built_for == "molecule":
        source, target = target, source
    pairs = Pairs.build(source, cutoff, three_body=False)

    with pytest.raises(ValueError, match="lattice"):
        dftd3(target, param, pairs=pairs, cutoff=cutoff)

    with pytest.raises(ValueError, match="lattice"):
        disp.dispersion2(target, param, c6, pairs=pairs.disp2, cutoff=cutoff)


def test_vmap_shared_lattice() -> None:
    """
    `vmap` over a batched `Structure` splits every field, so one `(3, 3)`
    lattice shared by the batch would reach each system as one row of it,
    which fails rather than giving numbers. The stacked pairs, with the
    tiles of the three-body term, hold it per system.
    """
    batch = Structure(
        numbers=cell.numbers.expand(3, -1),
        positions=cell.positions.expand(3, -1, -1),
        lattice=lattice,
    )
    cut = Cutoff(cn=cutoff.cn, disp2=cutoff.disp2, disp3=8.0)
    p = {**param, "s9": 1.0}
    pairs = Pairs.build_stacked(batch, cut)
    assert pairs.disp3 is not None and pairs.disp3.build_lattice is not None
    assert pairs.disp3.build_lattice.shape == (3, 3, 3)

    def energy(structure: Structure, pairs: Pairs) -> Tensor:
        return dftd3(structure, p, pairs=pairs, cutoff=cut)

    with pytest.raises(RuntimeError, match="invalid for input of size 9"):
        torch.func.vmap(energy)(batch, pairs)

    # stacked per system, it works, and agrees with the batched call
    stacked = batch.replace(
        lattice=lattice.expand(3, 3, 3), periodic=periodic.expand(3, 3)
    )
    out = torch.func.vmap(energy)(stacked, pairs)
    ref = dftd3(batch, p, cutoff=cut)
    assert torch.allclose(out, ref, atol=1e-12, rtol=0)


@pytest.mark.parametrize("term", ["disp2", "disp3"])
def test_pairs_too_short(term: str) -> None:
    """Lists built for a smaller cutoff would drop images, and so would the
    tiles of the three-body term."""
    cut = Cutoff(cn=10.0, disp2=12.0, disp3=8.0)
    short = Cutoff(
        cn=cut.cn,
        disp2=cut.cn if term == "disp2" else cut.disp2,
        disp3=cut.disp3 - 1.0 if term == "disp3" else cut.disp3,
    )
    pairs = Pairs.build(cell, short)

    with pytest.raises(ValueError, match="smaller than the consumer"):
        dftd3(cell, {**param, "s9": 1.0}, pairs=pairs, cutoff=cut)


def test_pairs_of_another_structure() -> None:
    """Lists built for a structure of other atoms would index past them."""
    other = cell.replace(
        numbers=cell.numbers[:-1], positions=cell.positions[:-1]
    )
    pairs = Pairs.build(other, cutoff, three_body=False)

    with pytest.raises(ValueError, match="built for atoms of shape"):
        dftd3(cell, param, pairs=pairs, cutoff=cutoff)


def test_pairs_missing_an_axis() -> None:
    slab = torch.tensor([True, True, False], device=DEVICE)
    pairs = Pairs.build(cell.replace(periodic=slab), cutoff, three_body=False)

    with pytest.raises(ValueError, match="periodic axes"):
        dftd3(cell, param, pairs=pairs, cutoff=cutoff)


@pytest.mark.parametrize("s9", [1.0, torch.tensor(1.0, dtype=torch.double)])
def test_three_body_is_evaluated(s9: float | Tensor) -> None:
    """The three-body term of a cell is part of every entry point."""
    par = {**param, "s9": s9}
    cut = Cutoff(cn=10.0, disp2=12.0, disp3=8.0)

    energy = dftd3(cell, par, cutoff=cut)
    off = dftd3(cell, {**param, "s9": 0.0}, cutoff=cut)
    assert not torch.allclose(energy, off, atol=1e-10, rtol=0)

    c6 = c6_of(cell, cut).dense()
    tiles = Pairs.build(cell, cut).disp3
    assert isinstance(tiles, Tiles)
    e3 = disp.dispersion3(cell, par, c6, pairs=tiles, cutoff=cut)
    torch.testing.assert_close((energy - off), e3, atol=1e-12, rtol=0.0)
    torch.testing.assert_close(
        threebody.dispersion_atm(
            cell, c6, damping.DampingParam(s9=s9), tiles, cutoff=cut.disp3
        ),
        e3,
        atol=1e-12,
        rtol=0.0,
    )
    torch.testing.assert_close(
        disp.dispersion(cell, par, c6, cutoff=cut), energy, atol=1e-12, rtol=0.0
    )


def test_three_body_zero_tensor_with_grad() -> None:
    """
    A zero tensor `s9` that is differentiated needs the three-body term (its
    derivative), which for a cell is its energy.
    """
    cut = Cutoff(cn=10.0, disp2=12.0, disp3=8.0)
    s9 = torch.tensor(0.0, dtype=torch.double, requires_grad=True)

    energy = dftd3(cell, {**param, "s9": s9}, cutoff=cut)
    (grad,) = torch.autograd.grad(energy.sum(), s9)

    off = dftd3(cell, {**param, "s9": 0.0}, cutoff=cut)
    full = dftd3(cell, {**param, "s9": 1.0}, cutoff=cut)
    torch.testing.assert_close(energy.detach(), off, atol=1e-12, rtol=0.0)
    torch.testing.assert_close(
        (full - off).sum().item(), grad.item(), atol=1e-12, rtol=0.0
    )
