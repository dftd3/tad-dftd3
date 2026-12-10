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
periodic energy, with respect to the positions and the lattice.

Under `vmap`, the pairs of each cell are built beforehand, since building
them reads the positions and the lattice, and stacked
(:meth:`~tad_dftd3.pairs.Pairs.build_stacked`); they are mapped over with
the cells. Batched results are compared to the same quantity from plain
autograd, cell by cell, over the pairs of each cell built on its own.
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
from tad_dftd3.pairs import Pairs

from ..cells import TRICLINIC, cells, param, random_cell
from ..conftest import DEVICE

tol = 1e-10

cutoff = Cutoff(cn=10.0, disp2=12.0)

Batch = tuple[Tensor, Tensor, Tensor, Tensor, Pairs]


def setup(mixed_periodicity: bool = False) -> Batch:
    """
    Two cells of different shape and size, the smaller one padded, and
    their pairs, stacked: ``(numbers, positions, lattice, periodic,
    pairs)``.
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

    return (
        batch.numbers,
        batch.positions,
        batch.lattice,
        batch.periodic,
        Pairs.build_stacked(batch, cutoff, three_body=False),
    )


def energy(
    n: Tensor, p: Tensor, lat: Tensor, per: Tensor, pairs: Pairs
) -> Tensor:
    """Total energy of one cell, ``(numbers, positions, lattice, periodic,
    pairs)``."""
    return dftd3(
        Structure(numbers=n, positions=p, lattice=lat, periodic=per),
        param,
        pairs=pairs,
        cutoff=cutoff,
    ).sum()


def cell_args(
    batch: Batch, i: int
) -> tuple[Tensor, Tensor, Tensor, Tensor, Pairs]:
    """
    The arguments of :func:`energy` of cell `i` alone, with the padding
    atoms (zero) still in place, so the shapes match the batched result,
    and its pairs built on their own.
    """
    numbers, positions, lattice, periodic, _ = batch
    cell = Structure(
        numbers=numbers[i],
        positions=positions[i],
        lattice=lattice[i],
        periodic=periodic[i],
    )
    pairs = Pairs.build(cell, cutoff, three_body=False)
    return numbers[i], positions[i], lattice[i], periodic[i], pairs


def per_cell(fn: Callable[..., Tensor], batch: Batch) -> list[Tensor]:
    """`fn` of each cell alone, in plain eager mode, see :func:`cell_args`."""
    return [fn(*cell_args(batch, i)) for i in range(batch[0].shape[0])]


def autograd_gradients(batch: Batch) -> list[tuple[Tensor, Tensor]]:
    """
    Reference derivatives with respect to positions and lattice, by plain
    autograd without any transform, cell by cell.
    """
    gradients = []
    for i in range(batch[0].shape[0]):
        n, p, lat, per, pairs = cell_args(batch, i)
        pos = p.clone().requires_grad_(True)
        lat = lat.clone().requires_grad_(True)
        e = energy(n, pos, lat, per, pairs)

        grad_pos, grad_lat = torch.autograd.grad(e, (pos, lat))
        gradients.append((grad_pos, grad_lat))

    return gradients


def test_vmap_energy() -> None:
    """A cell and a slab, under `vmap`."""
    batch = setup(mixed_periodicity=True)
    numbers, positions, lattice, periodic, pairs = batch

    ref = torch.stack(per_cell(energy, batch))
    out = torch.func.vmap(energy)(numbers, positions, lattice, periodic, pairs)

    torch.testing.assert_close(out, ref, atol=tol, rtol=0.0)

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
    torch.testing.assert_close(out, batched, atol=tol, rtol=0.0)


@pytest.mark.parametrize(
    "jac, mixed_periodicity", [("jacrev", False), ("jacfwd", True)]
)
def test_vmap_jac(jac: str, mixed_periodicity: bool) -> None:
    """Gradients with respect to positions and lattice under `vmap`."""
    batch = setup(mixed_periodicity)
    numbers = batch[0]

    grad = getattr(torch.func, jac)(energy, argnums=(1, 2))
    out_pos, out_lat = torch.func.vmap(grad)(*batch)

    for i, (ref_pos, ref_lat) in enumerate(autograd_gradients(batch)):
        torch.testing.assert_close(out_pos[i], ref_pos, atol=tol, rtol=0.0)
        torch.testing.assert_close(out_lat[i], ref_lat, atol=tol, rtol=0.0)

    # nothing reaches the padding atoms
    assert (out_pos[numbers == 0] == 0).all()


def test_jac_of_vmap() -> None:
    """`jacrev(vmap(...))` over the whole batch (outer derivative)."""
    batch = setup()
    numbers, positions, lattice, periodic, pairs = batch

    def total(p: Tensor, lat: Tensor) -> Tensor:
        return torch.func.vmap(energy)(numbers, p, lat, periodic, pairs).sum()

    out_pos, out_lat = torch.func.jacrev(total, argnums=(0, 1))(
        positions, lattice
    )

    for i, (ref_pos, ref_lat) in enumerate(autograd_gradients(batch)):
        torch.testing.assert_close(out_pos[i], ref_pos, atol=tol, rtol=0.0)
        torch.testing.assert_close(out_lat[i], ref_lat, atol=tol, rtol=0.0)


@pytest.mark.parametrize(
    "outer, inner, argnum",
    [("jacfwd", "jacrev", 1), ("jacrev", "jacfwd", 2), ("jacfwd", "jacfwd", 2)],
)
def test_vmap_hessian(outer: str, inner: str, argnum: int) -> None:
    """
    Second derivatives with respect to the positions (1) or the lattice
    (2), under `vmap`, for forward/reverse mixes.
    """
    batch = setup(mixed_periodicity=True)

    def hess(a: str, b: str) -> Callable[..., Tensor]:
        first = getattr(torch.func, b)(energy, argnums=argnum)
        return getattr(torch.func, a)(first, argnums=argnum)

    # `jacrev(jacrev)` of each cell alone is the reference
    ref = torch.stack(per_cell(hess("jacrev", "jacrev"), batch))
    out = torch.func.vmap(hess(outer, inner))(*batch)

    assert out.shape == ref.shape
    torch.testing.assert_close(out, ref, atol=tol, rtol=0.0)


@pytest.mark.parametrize("jac, name", [("jacrev", "rcov"), ("jacfwd", "r4r2")])
def test_vmap_jac_table(jac: str, name: str) -> None:
    """Per-element gradients of a padded batch of cells, shared table."""
    batch = setup()
    dd: DD = {"device": DEVICE, "dtype": torch.double}

    table = {"rcov": radii.COV_D3, "r4r2": data.R4R2}[name](**dd)  # type: ignore[operator]

    def energy_of_table(
        n: Tensor, p: Tensor, lat: Tensor, per: Tensor, pairs: Pairs, t: Tensor
    ) -> Tensor:
        return dftd3(
            Structure(numbers=n, positions=p, lattice=lat, periodic=per),
            param,
            pairs=pairs,
            cutoff=cutoff,
            **{f"{name}_table": t},  # type: ignore[arg-type]
        ).sum()

    rev = torch.func.jacrev(energy_of_table, argnums=5)
    ref = torch.stack([rev(*cell_args(batch, i), table) for i in range(2)])

    grad = getattr(torch.func, jac)(energy_of_table, argnums=5)
    out = torch.func.vmap(grad, in_dims=(0, 0, 0, 0, 0, None))(*batch, table)

    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, ref, atol=tol, rtol=0.0)
    assert (out[:, 0] == 0).all()


def test_vmap_structure() -> None:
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

    def grad(structure: Structure, pairs: Pairs) -> tuple[Tensor, Tensor]:
        def energy(pos: Tensor, lat: Tensor) -> Tensor:
            replaced = structure.replace(positions=pos, lattice=lat)
            return dftd3(replaced, param, pairs=pairs, cutoff=cutoff).sum()

        assert structure.lattice is not None
        transform = torch.func.jacrev
        grad_pos = transform(energy, argnums=0)(
            structure.positions, structure.lattice
        )
        grad_lat = transform(energy, argnums=1)(
            structure.positions, structure.lattice
        )
        return grad_pos, grad_lat

    out_pos, out_lat = torch.func.vmap(grad)(cells_, pairs)

    for i, (ref_pos, ref_lat) in enumerate(autograd_gradients(batch)):
        torch.testing.assert_close(out_pos[i], ref_pos, atol=tol, rtol=0.0)
        torch.testing.assert_close(out_lat[i], ref_lat, atol=tol, rtol=0.0)
