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
Composition of `torch.func` transforms (`vmap`, `jacrev`, `jacfwd`) with the
dense periodic energy, with respect to the positions and the lattice.

The periodic image shifts are built once for the whole batch beforehand,
since building them reads the lattice. Batched results are compared to the
same quantity from plain autograd, cell by cell.
"""

from __future__ import annotations

import pytest
import torch
from tad_mctc import Structure
from tad_mctc.data import radii
from tad_mctc.io.structure import pack_structures
from tad_mctc.typing import DD, Callable, Tensor

from tad_dftd3 import data, dftd3
from tad_dftd3.cutoff import Cutoff
from tad_dftd3.pairs import DensePairs

from ..cells import TRICLINIC, cells, param, random_cell
from ..conftest import DEVICE

tol = 1e-10

cutoff = Cutoff(cn=10.0, disp2=12.0)

Batch = tuple[Tensor, Tensor, Tensor, Tensor, DensePairs]


def setup(mixed_periodicity: bool = False) -> Batch:
    """
    Two cells of different shape and size, the smaller one padded:
    ``(numbers, positions, lattice, periodic, pairs)``.
    """
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    periodic = torch.tensor([True, True, not mixed_periodicity], device=DEVICE)
    batch = pack_structures(
        [
            cells["periodic_triclinic"].to(DEVICE),
            random_cell(TRICLINIC, 3, dd, seed=21, periodic=periodic),
        ]
    )
    assert batch.lattice is not None and batch.periodic is not None

    pairs = DensePairs.build(batch, cutoff, three_body=False)
    return (
        batch.numbers,
        batch.positions,
        batch.lattice,
        batch.periodic,
        pairs,
    )


def energy_fn(pairs: DensePairs) -> Callable[..., Tensor]:
    """Total energy of one cell, ``(numbers, positions, lattice, periodic)``."""

    def energy(n: Tensor, p: Tensor, lat: Tensor, per: Tensor) -> Tensor:
        return dftd3(
            Structure(numbers=n, positions=p, lattice=lat, periodic=per),
            param,
            pairs=pairs,
            cutoff=cutoff,
        ).sum()

    return energy


def per_cell(fn: Callable[..., Tensor], batch: Batch) -> list[Tensor]:
    """
    `fn` of each cell alone, evaluated in plain eager mode with the padding
    atoms (zero) still in place, so the shapes match the batched result.
    """
    numbers, positions, lattice, periodic, _ = batch
    return [
        fn(numbers[i], positions[i], lattice[i], periodic[i])
        for i in range(numbers.shape[0])
    ]


def autograd_gradients(batch: Batch) -> list[tuple[Tensor, Tensor]]:
    """
    Reference derivatives with respect to positions and lattice, by plain
    autograd without any transform, cell by cell.
    """
    numbers, positions, lattice, periodic, pairs = batch
    energy = energy_fn(pairs)

    gradients = []
    for i in range(numbers.shape[0]):
        pos = positions[i].clone().requires_grad_(True)
        lat = lattice[i].clone().requires_grad_(True)
        e = energy(numbers[i], pos, lat, periodic[i])

        grad_pos, grad_lat = torch.autograd.grad(e, (pos, lat))
        gradients.append((grad_pos, grad_lat))

    return gradients


@pytest.mark.parametrize("mixed_periodicity", [False, True])
def test_vmap_energy(mixed_periodicity: bool) -> None:
    batch = setup(mixed_periodicity)
    numbers, positions, lattice, periodic, pairs = batch
    energy = energy_fn(pairs)

    ref = torch.stack(per_cell(energy, batch))
    out = torch.func.vmap(energy)(numbers, positions, lattice, periodic)

    assert pytest.approx(ref.cpu(), abs=tol) == out.cpu()

    # and the same as the batched call without any transform
    batched = dftd3(
        Structure(
            numbers=numbers,
            positions=positions,
            lattice=lattice,
            periodic=periodic,
        ),
        param,
        cutoff=cutoff,
    ).sum(-1)
    assert pytest.approx(batched.cpu(), abs=tol) == out.cpu()


@pytest.mark.parametrize("mixed_periodicity", [False, True])
@pytest.mark.parametrize("jac", ["jacrev", "jacfwd"])
def test_vmap_jac(mixed_periodicity: bool, jac: str) -> None:
    """Gradients with respect to positions and lattice under `vmap`."""
    batch = setup(mixed_periodicity)
    numbers, positions, lattice, periodic, pairs = batch

    grad = getattr(torch.func, jac)(energy_fn(pairs), argnums=(1, 2))
    out_pos, out_lat = torch.func.vmap(grad)(
        numbers, positions, lattice, periodic
    )

    for i, (ref_pos, ref_lat) in enumerate(autograd_gradients(batch)):
        assert pytest.approx(ref_pos.cpu(), abs=tol) == out_pos[i].cpu()
        assert pytest.approx(ref_lat.cpu(), abs=tol) == out_lat[i].cpu()

    # nothing reaches the padding atoms
    assert (out_pos[numbers == 0] == 0).all()


@pytest.mark.parametrize("jac", ["jacrev", "jacfwd"])
def test_jac_single(jac: str) -> None:
    """Forward and reverse mode agree on one cell, without `vmap`."""
    batch = setup()
    numbers, positions, lattice, periodic, pairs = batch

    grad = getattr(torch.func, jac)(energy_fn(pairs), argnums=(1, 2))
    out_pos, out_lat = grad(numbers[0], positions[0], lattice[0], periodic[0])

    ref_pos, ref_lat = autograd_gradients(batch)[0]
    assert pytest.approx(ref_pos.cpu(), abs=tol) == out_pos.cpu()
    assert pytest.approx(ref_lat.cpu(), abs=tol) == out_lat.cpu()


@pytest.mark.parametrize("jac", ["jacrev", "jacfwd"])
def test_jac_of_vmap(jac: str) -> None:
    """`jac(vmap(...))` over the whole batch (outer derivative)."""
    batch = setup()
    numbers, positions, lattice, periodic, pairs = batch
    energy = energy_fn(pairs)

    def total(p: Tensor, lat: Tensor) -> Tensor:
        return torch.func.vmap(energy)(numbers, p, lat, periodic).sum()

    out_pos, out_lat = getattr(torch.func, jac)(total, argnums=(0, 1))(
        positions, lattice
    )

    for i, (ref_pos, ref_lat) in enumerate(autograd_gradients(batch)):
        assert pytest.approx(ref_pos.cpu(), abs=tol) == out_pos[i].cpu()
        assert pytest.approx(ref_lat.cpu(), abs=tol) == out_lat[i].cpu()


@pytest.mark.parametrize("outer", ["jacrev", "jacfwd"])
@pytest.mark.parametrize("inner", ["jacrev", "jacfwd"])
@pytest.mark.parametrize("argnum", [1, 2])
def test_vmap_hessian(outer: str, inner: str, argnum: int) -> None:
    """
    Second derivatives with respect to the positions (1) or the lattice
    (2), under `vmap`, for all forward/reverse mixes.
    """
    batch = setup(mixed_periodicity=True)
    numbers, positions, lattice, periodic, pairs = batch
    energy = energy_fn(pairs)

    def hess(a: str, b: str) -> Callable[..., Tensor]:
        first = getattr(torch.func, b)(energy, argnums=argnum)
        return getattr(torch.func, a)(first, argnums=argnum)

    # `jacrev(jacrev)` of each cell alone is the reference
    ref = torch.stack(per_cell(hess("jacrev", "jacrev"), batch))
    out = torch.func.vmap(hess(outer, inner))(
        numbers, positions, lattice, periodic
    )

    assert out.shape == ref.shape
    assert pytest.approx(ref.cpu(), abs=tol) == out.cpu()


@pytest.mark.parametrize("jac", ["jacrev", "jacfwd"])
@pytest.mark.parametrize("name", ["rcov", "r4r2"])
def test_vmap_jac_table(jac: str, name: str) -> None:
    """Per-element gradients of a padded batch of cells, shared table."""
    batch = setup()
    numbers, positions, lattice, periodic, pairs = batch
    dd: DD = {"device": DEVICE, "dtype": torch.double}

    table = {"rcov": radii.COV_D3, "r4r2": data.R4R2}[name](**dd)  # type: ignore[operator]

    def energy(n: Tensor, p: Tensor, lat: Tensor, t: Tensor) -> Tensor:
        return dftd3(
            Structure(numbers=n, positions=p, lattice=lat),
            param,
            pairs=pairs,
            cutoff=cutoff,
            **{f"{name}_table": t},  # type: ignore[arg-type]
        ).sum()

    rev = torch.func.jacrev(energy, argnums=3)
    ref = torch.stack(
        [rev(numbers[i], positions[i], lattice[i], table) for i in range(2)]
    )

    grad = getattr(torch.func, jac)(energy, argnums=3)
    out = torch.func.vmap(grad, in_dims=(0, 0, 0, None))(
        numbers, positions, lattice, table
    )

    assert torch.isfinite(out).all()
    assert pytest.approx(ref.cpu(), abs=tol) == out.cpu()
    assert (out[:, 0] == 0).all()


def test_vmap_without_shifts() -> None:
    """
    Over positions only, with a fixed lattice, the shifts need not be
    given: they are built from the lattice, which is not batched. A cell
    without pairs is sparse by default, whose lists are built eagerly, so
    this asks for the dense path.
    """
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    structure = random_cell(TRICLINIC, 4, dd, seed=22)
    other = random_cell(TRICLINIC, 4, dd, seed=23)
    positions = torch.stack([structure.positions, other.positions])

    def energy(p: Tensor) -> Tensor:
        cell = structure.replace(positions=p)
        return dftd3(cell, param, cutoff=cutoff, pairs=DensePairs()).sum()

    out = torch.func.vmap(torch.func.jacrev(energy))(positions)
    ref = torch.stack([torch.func.jacrev(energy)(p) for p in positions])

    assert pytest.approx(ref.cpu(), abs=tol) == out.cpu()


@pytest.mark.parametrize("jac", ["jacrev", "jacfwd"])
def test_vmap_structure(jac: str) -> None:
    """
    `vmap` directly over a padded batch of cells as one `Structure`, with
    derivatives with respect to positions and lattice by replacing them in
    the structure.
    """
    batch = setup(mixed_periodicity=True)
    numbers, positions, lattice, periodic, pairs = batch
    cells_ = Structure(
        numbers=numbers, positions=positions, lattice=lattice, periodic=periodic
    )

    def grad(structure: Structure) -> tuple[Tensor, Tensor]:
        def energy(pos: Tensor, lat: Tensor) -> Tensor:
            replaced = structure.replace(positions=pos, lattice=lat)
            return dftd3(replaced, param, pairs=pairs, cutoff=cutoff).sum()

        assert structure.lattice is not None
        transform = getattr(torch.func, jac)
        grad_pos = transform(energy, argnums=0)(
            structure.positions, structure.lattice
        )
        grad_lat = transform(energy, argnums=1)(
            structure.positions, structure.lattice
        )
        return grad_pos, grad_lat

    out_pos, out_lat = torch.func.vmap(grad)(cells_)

    for i, (ref_pos, ref_lat) in enumerate(autograd_gradients(batch)):
        assert pytest.approx(ref_pos.cpu(), abs=tol) == out_pos[i].cpu()
        assert pytest.approx(ref_lat.cpu(), abs=tol) == out_lat[i].cpu()
