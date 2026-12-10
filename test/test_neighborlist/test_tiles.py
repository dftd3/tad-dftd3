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
The tiles of the three-body term (:class:`~tad_dftd3.tiles.Tiles`) and its
evaluation over them (:func:`~tad_dftd3.threebody.dispersion_atm`): the
tiles hold every pair of an atom-level list (on any device); the blocks in PyTorch, which the s-dftd3
comparisons of the rest of the suite check, go where the kernels cannot
run, in chunks and under every transform; and on a GPU the energy, forces,
stress and parameter gradients of the Triton kernels are those of the
blocks, also for a second derivative and compiled.
"""

from __future__ import annotations

from collections.abc import Callable
from unittest import mock

import pytest
import torch
from tad_mctc import Structure
from tad_mctc.autograd import jac
from tad_mctc.io.structure import pack_structures
from tad_mctc.neighbor.list import build_neighborlist
from tad_mctc.typing import DD, Tensor
from torch.autograd import forward_ad

from tad_dftd3 import threebody
from tad_dftd3.cutoff import Cutoff
from tad_dftd3.damping import (
    DampingParam,
    KoideThreeBody,
    RationalThreeBody,
    ThreeBodyDamping,
    ZeroThreeBodyD3,
    as_damping_param,
    damping_from_name,
)
from tad_dftd3.disp import dftd3, dispersion3
from tad_dftd3.model import AtomicC6
from tad_dftd3.pairs import Pairs
from tad_dftd3.threebody import (
    _dispersion_atm_blocks,
    _kernel_energy,
    _tile_factors,
)
from tad_dftd3.tiles import Tiles

from ..cells import TRICLINIC, cells, param_atm_on, param_on, random_cell
from ..conftest import DEVICE
from ..reference import reference_energy_per_atom, reference_gradient
from ..utils import c6_of, load_structure, requires_triton

cutoff = Cutoff(cn=15.0, disp2=20.0, disp3=12.0)

DD64: DD = {"device": DEVICE, "dtype": torch.double}

NAMES = ["molecule", "batch", "cell", "cells", "slab", "tiny"]

# every system at the plain setting, and the cells with a skin or a width
WIDE = [(name, False) for name in NAMES] + [("cell", True), ("cells", True)]


def _structure(name: str, dd: DD = DD64) -> Structure:
    if name == "molecule":
        return load_structure("other", "C6H5I-CH3SH", dd)
    if name == "batch":
        return pack_structures(
            [
                load_structure("heavy28", "pbh4_bih3", dd),
                load_structure("other", "C6H5I-CH3SH", dd),
            ]
        )
    if name == "slab":
        cell = cells["periodic_triclinic"].to(**dd)
        periodic = torch.tensor([True, True, False], device=dd["device"])
        return cell.replace(periodic=periodic)
    if name == "tiny":
        return Structure(
            numbers=torch.tensor([6, 1], device=dd["device"]),
            positions=torch.tensor([[0.0, 0.0, 0.0], [1.1, 0.3, 0.2]], **dd),
            lattice=torch.tensor(
                [[2.5, 0.0, 0.0], [0.7, 2.6, 0.0], [0.4, 0.5, 2.9]], **dd
            ),
            periodic=torch.tensor([True, True, True], device=dd["device"]),
        )
    if name == "cells":
        return pack_structures(
            [
                cells["periodic_triclinic"].to(**dd),
                random_cell(TRICLINIC, 3, dd, seed=21),
            ]
        )
    return cells["periodic_triclinic"].to(**dd)


@pytest.mark.parametrize("name, wide", WIDE)
def test_tiles_hold_every_pair(name: str, wide: bool) -> None:
    """Every atom is in one cluster, and every pair of a list at the same
    reach is in a tile, or in the own block of a cluster."""
    structure = _structure(name)
    skin = 1.5 if wide else 0.0
    tiles = Tiles.build(structure, cutoff.disp3, skin=skin)
    n = structure.numbers.numel()
    real = structure.numbers.reshape(-1) != 0

    members = tiles.clusters[tiles.clusters < n]
    assert torch.equal(
        members.sort().values.cpu(), real.nonzero().squeeze(-1).cpu()
    )

    # the cluster of each atom
    flat = tiles.clusters.reshape(-1)
    held = flat < n
    of = (
        torch.arange(flat.shape[0], device=flat.device)
        // tiles.clusters.shape[1]
    )
    cluster = torch.full((n,), -1, dtype=torch.long, device=flat.device)
    cluster[flat[held]] = of[held]

    def rows(i: Tensor, j: Tensor, shift: Tensor) -> set[tuple[int, ...]]:
        return {
            tuple(row)
            for row in torch.cat([i[:, None], j[:, None], shift], 1)
            .cpu()
            .tolist()
        }

    index = tiles.index
    centre, other, shift = index.centre, index.other, tiles.shift
    have = rows(centre, other, shift) | rows(other, centre, -shift)

    nbl = build_neighborlist(structure, cutoff.disp3, skin=skin)
    i, j, s = nbl.real_entries()
    ci, cj, s = cluster[i.long()], cluster[j.long()], s.long()
    own = (ci == cj) & (s == 0).all(-1)
    need = rows(ci[~own], cj[~own], s[~own])
    assert need, "a list with pairs between clusters"
    assert need <= have


def test_stale() -> None:
    """Stale at once without a skin; with one, after an atom has moved by
    more than half of it, or the cell has changed."""
    structure = _structure("cell")
    assert bool(Tiles.build(structure, cutoff.disp3).stale(structure))

    tiles = Tiles.build(structure, cutoff.disp3, skin=2.0)
    assert not bool(tiles.stale(structure))

    positions = structure.positions.clone()
    positions[0, 0] += 0.9
    assert not bool(tiles.stale(structure.replace(positions=positions)))
    positions[0, 0] += 0.2
    assert bool(tiles.stale(structure.replace(positions=positions)))

    assert structure.lattice is not None
    strained = structure.replace(lattice=structure.lattice * 1.001)
    assert bool(tiles.stale(strained))


def test_incompatible() -> None:
    """Tiles of another structure, or of a smaller cutoff, raise."""
    structure = _structure("cell")
    tiles = Tiles.build(structure, cutoff.disp3)
    with pytest.raises(ValueError, match="atoms"):
        tiles.check_compatible(_structure("molecule"), cutoff.disp3)
    with pytest.raises(ValueError, match="periodicity"):
        tiles.check_compatible(
            structure.replace(lattice=None, periodic=None), cutoff.disp3
        )
    with pytest.raises(ValueError, match="cutoff"):
        tiles.check_compatible(structure, cutoff.disp3 + 1.0)


@pytest.mark.parametrize("where", ["cpu", "koide"])
def test_blocks_where_kernels_cannot_run(where: str) -> None:
    """On a CPU, or for a damping the kernels lack (Koide's), the term over
    tiles is evaluated in the blocks in PyTorch, and no kernel runs."""
    dd = DD64
    damping: ThreeBodyDamping = ZeroThreeBodyD3()
    if where == "cpu":
        dd = {"device": torch.device("cpu"), "dtype": torch.double}
    else:
        damping = KoideThreeBody()
    structure = _structure("molecule", dd)
    param = as_damping_param(param_atm_on(dd) | {"rs9": 1.1})
    tiles = Tiles.build(structure, cutoff.disp3)
    c6 = c6_of(structure, cutoff)

    def unused(*args: object) -> Tensor:
        raise AssertionError("the kernels ran")

    with mock.patch.object(threebody, "_dispersion_atm_tiles", unused):
        got = dispersion3(
            structure, param, c6, pairs=tiles, damping=damping, cutoff=cutoff
        )
    want = _blocks(structure, c6, param, tiles, damping=damping)
    torch.testing.assert_close(
        got, want, atol=1e-12 * float(want.abs().max()), rtol=0.0
    )


###############################################################################
# The blocks in torch, on any device


def _blocks(
    structure: Structure,
    c6: Tensor | AtomicC6,
    param: DampingParam,
    tiles: Tiles,
    cut: Cutoff = cutoff,
    damping: ThreeBodyDamping = ZeroThreeBodyD3(),
    max_triples: int | None = None,
    checkpoint: bool = False,
) -> Tensor:
    """The term over the blocks of `tiles` in PyTorch."""
    return _dispersion_atm_blocks(
        structure,
        c6,
        param,
        tiles,
        damping,
        None,
        None,
        cut.disp3,
        cut.width3,
        max_triples,
        checkpoint,
    )


def _systems(structure: Structure) -> list[Structure]:
    """The systems of a batch, without padding; a single system as it is."""
    if structure.numbers.dim() == 1:
        return [structure]
    systems = []
    for b, numbers in enumerate(structure.numbers):
        nat = int((numbers != 0).sum())
        lattice, periodic = structure.lattice, structure.periodic
        systems.append(
            Structure(
                numbers=numbers[:nat],
                positions=structure.positions[b, :nat],
                lattice=None if lattice is None else lattice[b],
                periodic=None if periodic is None else periodic[b],
            )
        )
    return systems


@pytest.mark.parametrize("name, wide", WIDE)
def test_blocks_hold_every_triangle(name: str, wide: bool) -> None:
    """Over the four kinds of block, in PyTorch (on any device), every
    triangle is summed once: the energy, gradient and virial of each system
    are those of s-dftd3's three-body term (the difference of its runs with
    and without it), also over tiles with a skin and with a smooth
    cutoff."""
    structure = _structure(name)
    cut = Cutoff(cn=15.0, disp2=20.0, disp3=12.0, width3=2.0 if wide else 0.0)
    param = param_atm_on(DD64)

    positions = structure.positions.detach().requires_grad_(True)
    lattice = structure.lattice
    if lattice is not None:
        lattice = lattice.detach().requires_grad_(True)
    moved = structure.replace(positions=positions, lattice=lattice)
    tiles = Tiles.build(moved, cut.disp3, skin=1.5 if wide else 0.0)
    c6 = c6_of(moved, cut)
    energy = _blocks(moved, c6, as_damping_param(param), tiles, cut)

    inputs = [positions] + ([lattice] if lattice is not None else [])
    grads = torch.autograd.grad(energy.sum(), inputs)
    energy = energy.detach().reshape(-1, energy.shape[-1])
    grad = grads[0].reshape(-1, *positions.shape[-2:])

    for b, system in enumerate(_systems(structure)):
        nat = system.numbers.shape[0]
        e_on = reference_energy_per_atom(system, param, cutoff=cut)
        e_off = reference_energy_per_atom(system, param_on(DD64), cutoff=cut)
        g_on, v_on = reference_gradient(system, param, cutoff=cut)
        g_off, v_off = reference_gradient(system, param_on(DD64), cutoff=cut)
        torch.testing.assert_close(
            energy[b, :nat], e_on - e_off, atol=1e-12, rtol=0.0
        )
        torch.testing.assert_close(
            grad[b, :nat], g_on - g_off, atol=1e-12, rtol=0.0
        )
        assert (energy[b, nat:] == 0).all()
        if lattice is not None:
            lat = lattice.detach().reshape(-1, 3, 3)[b]
            grad_lat = grads[1].reshape(-1, 3, 3)[b]
            virial = (
                positions.detach().reshape(-1, *positions.shape[-2:])[b].T
                @ grad[b]
                + lat.T @ grad_lat
            )
            torch.testing.assert_close(
                virial, v_on - v_off, atol=1e-12, rtol=0.0
            )


@pytest.mark.parametrize(
    "damping", [ZeroThreeBodyD3(), RationalThreeBody()], ids=["zero", "product"]
)
def test_kernel_energy(damping: ThreeBodyDamping) -> None:
    """The energies of the kernels in PyTorch, which their backward pass
    differentiates under ``create_graph=True``, from the factors with the
    damping folded in (``z`` of the averaged zero damping, ``g`` of one that
    is a product): those of the blocks, and their Hessian-vector product."""
    structure = _structure("cell")
    param = as_damping_param(param_atm_on(DD64))
    tiles = Tiles.build(structure, cutoff.disp3)
    n_atom = structure.numbers.numel()
    generator = torch.Generator().manual_seed(7)
    # drawn on the CPU, also under `--cuda`, which makes CUDA the default
    vector = torch.rand(
        structure.positions.shape, generator=generator, device="cpu"
    ).to(structure.positions)

    def energy(positions: Tensor, kernel: bool) -> Tensor:
        moved = structure.replace(positions=positions)
        c6 = c6_of(moved, cutoff)
        if not kernel:
            return _blocks(moved, c6, param, tiles, damping=damping)
        factors = _tile_factors(
            moved, c6, param, tiles, damping, None, None, cutoff.disp3, 0.0, 1
        )
        s9 = damping.value(param, "s9")
        energy = _kernel_energy(tiles.clusters, tiles.index, n_atom, *factors)
        return energy[:n_atom] * (s9 / 3.0)

    results = []
    for kernel in (False, True):
        positions = structure.positions.detach().requires_grad_(True)
        value = energy(positions, kernel)
        (grad,) = torch.autograd.grad(value.sum(), positions, create_graph=True)
        (product,) = torch.autograd.grad((grad * vector).sum(), positions)
        results.append((value.detach(), product))
    for got, want in zip(results[1], results[0]):
        torch.testing.assert_close(
            got, want, atol=1e-11 * float(want.abs().max()), rtol=0.0
        )


@pytest.mark.parametrize("checkpoint", [False, True])
def test_blocks_in_chunks(checkpoint: bool) -> None:
    """In chunks of a few blocks, and recomputed in the backward pass, the
    blocks give the energy and forces of all blocks at once."""
    structure = _structure("cell")
    param = as_damping_param(param_atm_on(DD64))
    tiles = Tiles.build(structure, cutoff.disp3)
    c6 = c6_of(structure, cutoff)

    results = []
    for max_triples, ckpt in ((None, False), (2 * 8**3, checkpoint)):
        positions = structure.positions.detach().requires_grad_(True)
        moved = structure.replace(positions=positions)
        energy = _blocks(
            moved, c6, param, tiles, max_triples=max_triples, checkpoint=ckpt
        )
        (grad,) = torch.autograd.grad(energy.sum(), positions)
        results.append((energy.detach(), grad))
    (e0, g0), (e1, g1) = results
    torch.testing.assert_close(e1, e0, atol=1e-14, rtol=0.0)
    torch.testing.assert_close(g1, g0, atol=1e-14, rtol=0.0)


@pytest.mark.parametrize(
    "transform",
    ["vmap", "jacrev", "jacfwd", "hessian", "create_graph", "compile"],
)
def test_blocks_under_transforms(transform: str) -> None:
    """Under every transform, the second derivative included, and compiled
    with ``fullgraph``, the blocks in PyTorch give what plain autograd
    gives eagerly."""
    structure = _structure("molecule")
    param = as_damping_param(param_atm_on(DD64))
    tiles = Tiles.build(structure, cutoff.disp3)
    c6 = c6_of(structure, cutoff)
    positions = structure.positions

    def energy(positions: Tensor) -> Tensor:
        moved = structure.replace(positions=positions)
        return _blocks(moved, c6, param, tiles).sum()

    def grad(x: Tensor) -> Tensor:
        x = x.detach().requires_grad_(True)
        (g,) = torch.autograd.grad(energy(x), x)
        return g

    def hessian(x: Tensor) -> Tensor:
        x = x.detach().requires_grad_(True)
        (g,) = torch.autograd.grad(energy(x), x, create_graph=True)
        return jac(g, x).reshape(*x.shape, *x.shape)

    def hvp(x: Tensor) -> Tensor:
        x = x.detach().requires_grad_(True)
        (g,) = torch.autograd.grad(energy(x), x, create_graph=True)
        (product,) = torch.autograd.grad(g.sum(), x)
        return product

    stack = torch.stack([positions, positions * 1.01])
    cases = {
        "vmap": (
            lambda: torch.func.vmap(energy)(stack),
            lambda: torch.stack([energy(x) for x in stack]),
        ),
        "jacrev": (
            lambda: torch.func.jacrev(energy)(positions),
            lambda: grad(positions),
        ),
        "jacfwd": (
            lambda: torch.func.jacfwd(energy)(positions),
            lambda: grad(positions),
        ),
        "hessian": (
            lambda: torch.func.hessian(energy)(positions),
            lambda: hessian(positions),
        ),
        "create_graph": (
            lambda: hvp(positions),
            lambda: torch.func.jvp(
                torch.func.grad(energy),
                (positions,),
                (torch.ones_like(positions),),
            )[1],
        ),
        "compile": (
            lambda: torch.compile(energy, fullgraph=True)(positions),
            lambda: energy(positions),
        ),
    }
    transformed, plain = cases[transform]
    want = plain()
    torch.testing.assert_close(
        transformed(), want, atol=1e-10 * float(want.abs().max()), rtol=0.0
    )


@pytest.mark.parametrize("transform", ["jacrev", "jacfwd", "hessian"])
def test_built_under_transforms(transform: str) -> None:
    """Pairs built inline under ``jacrev``, ``jacfwd`` and ``hessian`` (tiles
    of the positions under the transform) give the derivative over pairs
    built beforehand."""
    structure = _structure("cell")
    param = param_atm_on(DD64)
    pairs = Pairs.build(structure, cutoff)

    def energy(positions: Tensor, pairs: Pairs | None = None) -> Tensor:
        moved = structure.replace(positions=positions)
        return dftd3(moved, param, cutoff=cutoff, pairs=pairs).sum()

    function = getattr(torch.func, transform)
    got = function(energy)(structure.positions)
    want = function(energy)(structure.positions, pairs)
    torch.testing.assert_close(got, want, atol=1e-12, rtol=0.0)


def test_chunks_second_derivative(monkeypatch: pytest.MonkeyPatch) -> None:
    """The factors formed in chunks, and again in the backward pass, are
    differentiable twice, as formed at once: also through the coefficients,
    an input of the chunks formed from another one (the positions)."""
    structure = _structure("molecule")
    param = as_damping_param(param_atm_on(DD64))
    tiles = Tiles.build(structure, cutoff.disp3)
    generator = torch.Generator().manual_seed(11)
    # drawn on the CPU, also under `--cuda`, which makes CUDA the default
    vector = torch.rand(
        structure.positions.shape, generator=generator, device="cpu"
    ).to(structure.positions)

    def hvp() -> Tensor:
        positions = structure.positions.detach().requires_grad_(True)
        moved = structure.replace(positions=positions)
        ut, gt, zt, *_ = _tile_factors(
            moved,
            c6_of(moved, cutoff),
            param,
            tiles,
            ZeroThreeBodyD3(),
            None,
            None,
            cutoff.disp3,
            0.0,
            1,
        )
        value = (ut * gt * zt).sum()
        (grad,) = torch.autograd.grad(value, positions, create_graph=True)
        (product,) = torch.autograd.grad((grad * vector).sum(), positions)
        return product

    assert tiles.index.centre.shape[0] > 1
    got = hvp()
    monkeypatch.setattr(
        threebody, "_chunked", lambda fn, n, chunk, args: fn(0, n, args)
    )
    # products of the order of 1e3, summed in another order
    torch.testing.assert_close(hvp(), got, rtol=1e-12, atol=1e-12)


###############################################################################
# On a GPU


CUDA = torch.device("cuda")


def _atm(
    structure: Structure,
    cut: Cutoff,
    kernels: bool,
    param: dict[str, Tensor | float],
    weights: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """The ATM energy of `structure` in the kernels or in the blocks in
    PyTorch, and its gradient by the positions and the lattice, with C6
    through the coordination number: of the total energy, or of the sum of
    the atomic energies times `weights`."""
    positions = structure.positions.detach().requires_grad_(True)
    lattice = structure.lattice
    if lattice is not None:
        lattice = lattice.detach().requires_grad_(True)
    moved = structure.replace(positions=positions, lattice=lattice)
    energy = _term(moved, cut, kernels, param)
    inputs = [positions] + ([lattice] if lattice is not None else [])
    total = energy.sum() if weights is None else (energy * weights).sum()
    grads = torch.autograd.grad(total, inputs)
    return energy.detach(), grads[0], grads[1] if len(grads) > 1 else None


def _term(
    structure: Structure,
    cut: Cutoff,
    kernels: bool,
    param: dict[str, Tensor | float],
    damping: ThreeBodyDamping = ZeroThreeBodyD3(),
) -> Tensor:
    """The ATM energy of `structure` over its tiles, in the kernels or in the
    blocks in PyTorch, the reference, with C6 through the coordination
    number."""
    pairs = Pairs.build(structure, cut)
    c6 = c6_of(structure, cut, pairs.cn)
    assert pairs.disp3 is not None
    if kernels:
        return dispersion3(
            structure, param, c6, pairs=pairs.disp3, damping=damping, cutoff=cut
        )
    p = as_damping_param(param)
    return _blocks(structure, c6, p, pairs.disp3, cut, damping)


@pytest.mark.cuda
@requires_triton
@pytest.mark.parametrize("name, wide", WIDE)
def test_kernels_same_as_blocks(name: str, wide: bool) -> None:
    """Energy, forces and stress of the kernels are those of the blocks, in
    ``float64``."""
    dd: DD = {"device": CUDA, "dtype": torch.double}
    structure = _structure(name, dd)
    cut = Cutoff(cn=15.0, disp2=20.0, disp3=12.0, width3=2.0 if wide else 0.0)
    param = param_atm_on(dd)

    e0, f0, s0 = _atm(structure, cut, False, param)
    e1, f1, s1 = _atm(structure, cut, True, param)
    scale = float(e0.abs().max())
    assert scale > 0
    torch.testing.assert_close(e1, e0, atol=1e-11 * scale, rtol=0.0)
    torch.testing.assert_close(
        f1, f0, atol=1e-10 * float(f0.abs().max()), rtol=0.0
    )
    if s0 is not None:
        assert s1 is not None
        torch.testing.assert_close(
            s1, s0, atol=1e-10 * float(s0.abs().max()), rtol=0.0
        )


@pytest.mark.cuda
@requires_triton
@pytest.mark.parametrize(
    "name", ["zero_d4", "rational", "screened", "zero_product"]
)
def test_other_dampings(name: str) -> None:
    """The averaged zero damping on other radii (D4's) and the dampings that
    are a product over the pairs (their factor folded into ``g``): energy,
    forces and the gradient by the parameters are those of the blocks."""
    dd: DD = {"device": CUDA, "dtype": torch.double}
    structure = _structure("cell", dd)
    damping = damping_from_name("rational", name).three
    assert damping is not None
    values = {"s9": 1.0, "a1": 0.45, "a2": 4.2, "a3": 0.9, "a4": 1.1}
    values |= {"rs9": 1.1, "alp": 16.0}

    results: list[list[Tensor | None]] = []
    for kernels in (False, True):
        param = {
            k: torch.tensor(v, **dd, requires_grad=True)
            for k, v in values.items()
        }
        positions = structure.positions.detach().requires_grad_(True)
        moved = structure.replace(positions=positions)
        energy = _term(moved, cutoff, kernels, dict(param), damping)
        leaves = [positions, *param.values()]
        grads = torch.autograd.grad(energy.sum(), leaves, allow_unused=True)
        results.append([energy.detach(), *grads])

    for got, want in zip(results[1], results[0]):
        if want is None:
            assert got is None
            continue
        torch.testing.assert_close(
            got, want, atol=1e-10 * float(want.abs().max()), rtol=0.0
        )


@pytest.mark.cuda
@requires_triton
def test_weighted_gradient() -> None:
    """The gradient of the atomic energies times weights, not the same on
    all atoms as that of the total energy, for which the kernels walk the
    blocks again, is that of the blocks."""
    dd: DD = {"device": CUDA, "dtype": torch.double}
    structure = _structure("cell", dd)
    param = param_atm_on(dd)
    generator = torch.Generator().manual_seed(5)
    # drawn on the CPU, also under `--cuda`, which makes CUDA the default
    weights = torch.rand(
        structure.numbers.shape, generator=generator, device="cpu"
    ).to(**dd)

    _, f0, s0 = _atm(structure, cutoff, False, param, weights)
    _, f1, s1 = _atm(structure, cutoff, True, param, weights)
    assert s0 is not None and s1 is not None
    for got, want in ((f1, f0), (s1, s0)):
        torch.testing.assert_close(
            got, want, atol=1e-10 * float(want.abs().max()), rtol=0.0
        )


@pytest.mark.cuda
@requires_triton
def test_retained_graph() -> None:
    """Forces and then stress from one kept graph (``retain_graph=True``):
    the second backward pass through the kernels gives the stress of the
    blocks, as the backward pass leaves the sums of the forward pass as they
    are."""
    dd: DD = {"device": CUDA, "dtype": torch.double}
    structure = _structure("cell", dd)
    param = param_atm_on(dd)
    _, f0, s0 = _atm(structure, cutoff, False, param)
    assert s0 is not None

    positions = structure.positions.detach().requires_grad_(True)
    assert structure.lattice is not None
    lattice = structure.lattice.detach().requires_grad_(True)
    moved = structure.replace(positions=positions, lattice=lattice)
    energy = _term(moved, cutoff, True, param)

    (f1,) = torch.autograd.grad(energy.sum(), positions, retain_graph=True)
    (s1,) = torch.autograd.grad(energy.sum(), lattice)
    for got, want in ((f1, f0), (s1, s0)):
        torch.testing.assert_close(
            got, want, atol=1e-10 * float(want.abs().max()), rtol=0.0
        )


@pytest.mark.cuda
@requires_triton
@pytest.mark.parametrize("name", ["molecule", "cell"])
def test_float32(name: str) -> None:
    """In ``float32`` throughout, the kernels are as close to ``float64``
    as the blocks are."""
    dd64: DD = {"device": CUDA, "dtype": torch.double}
    dd32: DD = {"device": CUDA, "dtype": torch.float}
    ref, fref, _ = _atm(
        _structure(name, dd64), cutoff, False, param_atm_on(dd64)
    )
    for kernels in (False, True):
        e, f, _ = _atm(
            _structure(name, dd32), cutoff, kernels, param_atm_on(dd32)
        )
        assert e.dtype == torch.float
        err = float((e.double() - ref).abs().max() / ref.abs().max())
        ferr = float((f.double() - fref).abs().max() / fref.abs().max())
        assert err < 1e-5 and ferr < 1e-4


@pytest.mark.cuda
@requires_triton
def test_parameter_gradient() -> None:
    """The gradient by ``s9``, ``rs9`` and ``alp`` is that of the blocks."""
    dd: DD = {"device": CUDA, "dtype": torch.double}
    structure = _structure("cell", dd)
    grads = []
    for kernels in (False, True):
        param: dict[str, Tensor | float] = {
            "s9": torch.tensor(1.0, **dd, requires_grad=True),
            "rs9": torch.tensor(4.0 / 3.0, **dd, requires_grad=True),
            "alp": torch.tensor(14.0, **dd, requires_grad=True),
        }
        energy = _term(structure, cutoff, kernels, param)
        leaves = [v for v in param.values() if isinstance(v, Tensor)]
        grads.append(torch.stack(torch.autograd.grad(energy.sum(), leaves)))
    torch.testing.assert_close(grads[1], grads[0], atol=1e-12, rtol=1e-10)


@pytest.mark.cuda
@requires_triton
@pytest.mark.parametrize("name", ["molecule", "cell"])
def test_second_derivative(name: str) -> None:
    """Differentiable twice: with ``create_graph=True``, the backward pass
    of the kernels goes through the blocks in PyTorch, and a Hessian-vector
    product, with C6 through the coordination number, is that of the
    blocks."""
    dd: DD = {"device": CUDA, "dtype": torch.double}
    structure = _structure(name, dd)
    param = param_atm_on(dd)
    generator = torch.Generator().manual_seed(5)
    # drawn on the CPU, also under `--cuda`, which makes CUDA the default
    vector = torch.rand(
        structure.positions.shape, generator=generator, device="cpu"
    ).to(**dd)

    def hvp(kernels: bool) -> Tensor:
        positions = structure.positions.detach().requires_grad_(True)
        moved = structure.replace(positions=positions)
        energy = _term(moved, cutoff, kernels, param)
        (grad,) = torch.autograd.grad(
            energy.sum(), positions, create_graph=True
        )
        (product,) = torch.autograd.grad((grad * vector).sum(), positions)
        return product

    want = hvp(kernels=False)
    torch.testing.assert_close(
        hvp(kernels=True), want, atol=1e-10 * float(want.abs().max()), rtol=0.0
    )


@pytest.mark.cuda
@requires_triton
@pytest.mark.parametrize(
    "transform",
    [
        "vmap",
        "grad",
        "jacrev",
        "jacfwd",
        "forward_ad",
        "compile",
        "compile_vmap",
        "compile_grad",
        "compile_jacfwd",
    ],
)
def test_transforms(transform: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Under each transform, the term over tiles is that of the blocks: under
    a ``torch.func`` transform or in forward mode, also compiled, by the
    blocks in PyTorch (an operator of the kernels would raise or give a zero
    derivative), and compiled with ``fullgraph`` by the kernels, an operator
    opaque to the compiler, with its gradient."""
    dd: DD = {"device": CUDA, "dtype": torch.double}
    structure = _structure("molecule", dd)
    param = param_atm_on(dd)
    p = as_damping_param(param)
    tiles = Tiles.build(structure, cutoff.disp3)
    c6 = c6_of(structure, cutoff)
    positions = structure.positions

    def energy(positions: Tensor, blocks: bool = False) -> Tensor:
        moved = structure.replace(positions=positions)
        if blocks:
            return _blocks(moved, c6, p, tiles).sum()
        return dispersion3(moved, param, c6, pairs=tiles, cutoff=cutoff).sum()

    def compiled(fn: Callable[[Tensor], Tensor]) -> Tensor:
        x = positions.detach().requires_grad_(True)
        value = torch.compile(fn, fullgraph=True)(x)
        (grad,) = torch.autograd.grad(value, x)
        return torch.cat([value.detach().reshape(1), grad.flatten()])

    def tangent(fn: Callable[[Tensor], Tensor]) -> Tensor:
        with forward_ad.dual_level():
            x = forward_ad.make_dual(positions, torch.ones_like(positions))
            return forward_ad.unpack_dual(fn(x)).tangent

    stack = torch.stack([positions, positions * 1.01])
    functions = {
        "vmap": lambda f: torch.func.vmap(f)(stack),
        "grad": lambda f: torch.func.grad(f)(positions),
        "jacrev": lambda f: torch.func.jacrev(f)(positions),
        "jacfwd": lambda f: torch.func.jacfwd(f)(positions),
        "forward_ad": tangent,
        "compile": compiled,
        "compile_vmap": lambda f: torch.compile(
            torch.func.vmap(f), fullgraph=True
        )(stack),
        "compile_grad": lambda f: torch.compile(
            torch.func.grad(f), fullgraph=True
        )(positions),
        "compile_jacfwd": lambda f: torch.compile(
            torch.func.jacfwd(f), fullgraph=True
        )(positions),
    }
    want = functions[transform](lambda x: energy(x, blocks=True))
    if transform == "compile":
        # neither the forward nor the backward pass in PyTorch
        def unused(*args: object, **kwargs: object) -> Tensor:
            raise AssertionError("the blocks in PyTorch ran")

        monkeypatch.setattr(threebody, "_dispersion_atm_blocks", unused)
        monkeypatch.setattr(threebody, "_kernel_energy", unused)
    got = functions[transform](energy)
    torch.testing.assert_close(
        got, want, atol=1e-10 * float(want.abs().max()), rtol=0.0
    )
