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
Three-body (ATM) term over tiles, in blocks in PyTorch (and by tad-mctc's
native sum), against s-dftd3: molecules, tiles wider than the cutoff, and
chunks and checkpoints for the gradient and virial of a cell. The energy of
cells is in ``test/test_periodic/test_energy.py``; the Triton kernels are
in ``test_tiles.py``.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from tad_mctc import Structure
from tad_mctc.autograd import vmap_matches_loop
from tad_mctc.io.structure import pack_structures
from tad_mctc.neighbor.list import NeighborList, build_neighborlist
from tad_mctc.typing import DD, Tensor

from tad_dftd3 import DampingParam, dftd3, threebody
from tad_dftd3.cutoff import Cutoff
from tad_dftd3.damping import damping_from_name
from tad_dftd3.model import AtomicC6
from tad_dftd3.pairs import Pairs
from tad_dftd3.threebody import dispersion_atm
from tad_dftd3.tiles import Tiles

from ..cells import cells, param_atm_on, param_on
from ..conftest import DEVICE
from ..reference import reference_energy_per_atom, reference_gradient
from ..utils import c6_of, load_structure

# a cutoff of the three-body term below the default, which keeps it cheap
cutoff = Cutoff(cn=15.0, disp2=20.0, disp3=12.0)

tol = 1e-12

DD64: DD = {"device": DEVICE, "dtype": torch.double}

ATM = DampingParam(s9=1.0)
"""The three-body term with its default damping parameters."""


def _molecule(source: tuple[str, str]) -> Structure:
    return load_structure(*source, DD64)


def _reference(structure: Structure, cut: Cutoff = cutoff) -> Tensor:
    return reference_energy_per_atom(structure, param_atm_on(DD64), cutoff=cut)


def test_batch_matches_reference() -> None:
    """Two molecules, on their own and in a padded batch; padding is
    zero."""
    molecules = [
        _molecule(("heavy28", "pbh4_bih3")),
        _molecule(("other", "C6H5I-CH3SH")),
    ]
    batch = pack_structures(molecules)
    energy = dftd3(batch, param_atm_on(DD64), cutoff=cutoff)

    for row, molecule in zip(energy, molecules):
        nat = molecule.numbers.shape[-1]
        ref = _reference(molecule)
        single = dftd3(molecule, param_atm_on(DD64), cutoff=cutoff)
        torch.testing.assert_close(single, ref, atol=tol, rtol=0.0)
        torch.testing.assert_close(row[:nat], ref, atol=tol, rtol=0.0)
        assert (row[nat:] == 0).all()


def test_wide_list_matches_reference() -> None:
    """Tiles at a larger cutoff, with a skin: their triangles reach beyond
    the cutoff and are masked at it."""
    structure = _molecule(("other", "C6H5I-CH3SH"))
    wide = Cutoff(cn=cutoff.cn, disp2=cutoff.disp2, disp3=cutoff.disp3 + 4.0)
    pairs = Pairs.build(structure, wide, skin=1.0)

    energy = dftd3(structure, param_atm_on(DD64), cutoff=cutoff, pairs=pairs)
    torch.testing.assert_close(
        energy, _reference(structure), atol=tol, rtol=0.0
    )


@pytest.mark.parametrize(
    "checkpoint, max_triples", [(False, 2_000_000), (True, 50)]
)
def test_cell_gradient_and_strain_match_reference(
    checkpoint: bool, max_triples: int
) -> None:
    """
    The term alone, over tiles and with the C6 matrix, in one chunk of
    blocks or in many, recomputed in the backward pass: the gradient with
    respect to the positions and to the lattice, the latter through the
    virial.
    """
    structure = cells["periodic_triclinic"].to(DEVICE)
    assert structure.lattice is not None
    nbl_cn = build_neighborlist(structure, cutoff.cn)
    tiles = Tiles.build(structure, cutoff.disp3)

    pos = structure.positions.clone().requires_grad_(True)
    lat = structure.lattice.clone().requires_grad_(True)
    moved = structure.replace(positions=pos, lattice=lat)
    c6 = c6_of(moved, cutoff, nbl_cn).dense()
    energy = dispersion_atm(
        moved,
        c6,
        ATM,
        tiles,
        cutoff=cutoff.disp3,
        max_triples=max_triples,
        checkpoint=checkpoint,
    )
    grad_pos, grad_lat = torch.autograd.grad(energy.sum(), (pos, lat))
    virial = pos.detach().T @ grad_pos + lat.detach().T @ grad_lat

    # the three-body term alone, as the difference of two s-dftd3 runs
    grad, ref_virial = reference_gradient(
        structure, param_atm_on(DD64), cutoff=cutoff
    )
    grad2, virial2 = reference_gradient(
        structure, param_on(DD64), cutoff=cutoff
    )
    torch.testing.assert_close(grad_pos, (grad - grad2), atol=tol, rtol=0.0)
    torch.testing.assert_close(
        virial, (ref_virial - virial2), atol=tol, rtol=0.0
    )


def test_checkpoint_gradient_matches_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    `checkpoint` and `max_triples` reach every term from `dftd3`: each
    chunk of pairs of the coordination number and the two-body term, and
    each chunk of triples, is recomputed, and the gradient is that of
    s-dftd3.
    """
    chunk = 64
    monkeypatch.setattr("tad_mctc.ncoord.common._CHUNK_SIZE_CPU", chunk)
    monkeypatch.setattr("tad_mctc.ncoord.common._CHUNK_SIZE_GPU", chunk)

    # the pair walk looks `torch.utils.checkpoint.checkpoint` up on each
    # call, the three-body term holds its own reference
    calls = {"pairs": 0, "triples": 0}

    def counting(key: str, function: Any) -> Any:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            calls[key] += 1
            return function(*args, **kwargs)

        return wrapper

    monkeypatch.setattr(
        torch.utils.checkpoint,
        "checkpoint",
        counting("pairs", torch.utils.checkpoint.checkpoint),
    )
    monkeypatch.setattr(
        threebody,
        "_torch_checkpoint",
        counting("triples", threebody._torch_checkpoint),
    )

    # the blocks in PyTorch, also on a GPU: the kernels keep nothing per
    # triangle, and take no `checkpoint`
    monkeypatch.setattr(threebody, "_in_kernels", lambda *args: False)

    structure = _molecule(("other", "C6H5I-CH3SH"))
    p = param_atm_on(DD64)
    pairs = Pairs.build(structure, cutoff)

    pos = structure.positions.clone().requires_grad_(True)
    energy = dftd3(
        structure.replace(positions=pos),
        p,
        cutoff=cutoff,
        pairs=pairs,
        max_triples=50,
        checkpoint=True,
    )
    (grad,) = torch.autograd.grad(energy.sum(), pos)

    ref, _ = reference_gradient(structure, p, cutoff=cutoff)
    torch.testing.assert_close(grad, ref, atol=tol, rtol=0.0)

    def n_chunks(nbl: NeighborList) -> int:
        return -(-max(nbl.idx_i.shape[0], 1) // chunk)

    assert calls["pairs"] == n_chunks(pairs.cn) + n_chunks(pairs.disp2)
    assert calls["triples"] > 1


def test_no_triangles_keeps_graph() -> None:
    """Without any triangle, the energy is still a (zero) function of the
    positions."""
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]], **DD64)
    pos.requires_grad_(True)
    structure = Structure(
        numbers=torch.tensor([1, 1], device=DEVICE), positions=pos
    )
    tiles = Tiles.build(structure, cutoff.disp3)
    c6 = torch.ones(2, 2, **DD64)

    energy = dispersion_atm(structure, c6, ATM, tiles, cutoff=cutoff.disp3)
    (grad,) = torch.autograd.grad(energy.sum(), pos)

    assert tiles.index.capacity == 0
    assert (energy == 0).all() and (grad == 0).all()


def test_no_c6_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    `dftd3` never builds the C6 matrix, with pairs given or built on the
    call: over a list, a lookup in it would create a gradient of its full
    size per chunk.
    """
    structure = _molecule(("other", "C6H5I-CH3SH"))
    p = param_atm_on(DD64)

    calls: list[int] = []
    dense = AtomicC6.dense

    def counting(self: AtomicC6) -> torch.Tensor:
        calls.append(1)
        return dense(self)

    monkeypatch.setattr(AtomicC6, "dense", counting)

    dftd3(structure, p, cutoff=cutoff)
    dftd3(structure, p, cutoff=cutoff, pairs=Pairs.build(structure, cutoff))
    assert len(calls) == 0


def test_vmap_over_s9() -> None:
    """With a tensor `s9` batched by `vmap`, only the three-body term is
    batched; each entry is the energy at that `s9`."""
    structure = _molecule(("other", "C6H5I-CH3SH"))
    pairs = Pairs.build(structure, cutoff)
    s9 = torch.tensor([0.5, 1.0, 2.0], **DD64)

    def energy(s9: Tensor) -> Tensor:
        param = {**param_on(DD64), "s9": s9}
        return dftd3(structure, param, cutoff=cutoff, pairs=pairs)

    assert vmap_matches_loop(energy, s9, atol=tol)


def test_vmap_system_without_pairs() -> None:
    """Under `vmap` over stacked pairs, where the candidates are not cut to
    the triangles, a system without tiles (whose entries are padding,
    between its padding cluster and itself) has a zero energy and gradient,
    not NaN."""
    molecule = _molecule(("mb16_43", "SiH4"))
    atom = Structure(
        numbers=torch.tensor([2], device=DEVICE),
        positions=torch.zeros(1, 3, **DD64),
    )
    batch = pack_structures([molecule, atom])
    pairs = Pairs.build_stacked(batch, cutoff)
    p = param_atm_on(DD64)

    def energy(numbers: Tensor, positions: Tensor, pairs: Pairs) -> Tensor:
        system = Structure(numbers=numbers, positions=positions)
        return dftd3(system, p, cutoff=cutoff, pairs=pairs).sum()

    args = (batch.numbers, batch.positions, pairs)
    got = torch.func.vmap(energy)(*args)
    grad = torch.func.vmap(torch.func.grad(energy, argnums=1))(*args)

    ref = dftd3(molecule, p, cutoff=cutoff).sum()
    torch.testing.assert_close(got[0], ref, atol=tol, rtol=0.0)
    assert got[1] == 0.0
    assert torch.isfinite(grad).all() and (grad[1] == 0.0).all()


@pytest.fixture(name="native")
def fixture_native(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """
    Opts in to tad-mctc's native extension (``TAD_MCTC_NATIVE``), skipped
    where it does not compile or the tests run on another device than the
    CPU, and records for each three-body term whether it summed its
    triangles natively. The pair factors are formed in several chunks.
    """
    from tad_mctc.neighbor import _native

    if DEVICE is not None and DEVICE.type != "cpu":
        pytest.skip("The native extension runs on the CPU only.")
    monkeypatch.setenv("TAD_MCTC_NATIVE", "1")
    monkeypatch.delenv("TAD_MCTC_DISABLE_NATIVE", raising=False)
    if not _native.is_available():
        pytest.skip("tad-mctc's native extension did not compile.")
    # chunks of the pair factors of as many entries as atoms (`_chunked`)
    monkeypatch.setattr(threebody, "_ENTRY_CHUNK", 1)

    summed: list[bool] = []
    native_sum = threebody.atm_energy

    def spy(*args: Any) -> Tensor | None:
        energy = native_sum(*args)
        summed.append(energy is not None)
        return energy

    monkeypatch.setattr(threebody, "atm_energy", spy)
    return summed


def test_native_matches_reference(native: list[bool]) -> None:
    """
    Summed by tad-mctc's native extension (eagerly, on a CPU): the energy of
    a padded batch of molecules, and the gradient and virial of a cell, the
    derivatives by the factors of the pairs from the extension.
    """
    molecules = [
        _molecule(("heavy28", "pbh4_bih3")),
        _molecule(("other", "C6H5I-CH3SH")),
    ]
    energy = dftd3(
        pack_structures(molecules), param_atm_on(DD64), cutoff=cutoff
    )
    for row, molecule in zip(energy, molecules):
        nat = molecule.numbers.shape[-1]
        torch.testing.assert_close(
            row[:nat], _reference(molecule), atol=tol, rtol=0.0
        )
        assert (row[nat:] == 0).all()

    structure = cells["periodic_triclinic"].to(DEVICE)
    assert structure.lattice is not None
    pos = structure.positions.clone().requires_grad_(True)
    lat = structure.lattice.clone().requires_grad_(True)
    moved = structure.replace(positions=pos, lattice=lat)
    c6 = c6_of(moved, cutoff, build_neighborlist(moved, cutoff.cn))
    tiles = Tiles.build(moved, cutoff.disp3)
    atm = dispersion_atm(moved, c6, ATM, tiles, cutoff=cutoff.disp3)
    grad_pos, grad_lat = torch.autograd.grad(atm.sum(), (pos, lat))
    virial = pos.detach().T @ grad_pos + lat.detach().T @ grad_lat

    grad, ref_virial = reference_gradient(
        structure, param_atm_on(DD64), cutoff=cutoff
    )
    grad2, virial2 = reference_gradient(
        structure, param_on(DD64), cutoff=cutoff
    )
    torch.testing.assert_close(grad_pos, (grad - grad2), atol=tol, rtol=0.0)
    torch.testing.assert_close(
        virial, (ref_virial - virial2), atol=tol, rtol=0.0
    )
    assert native and all(native)


def test_native_second_derivative(
    native: list[bool], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Hessian-vector product through the native sum, whose backward pass
    is differentiable by PyTorch, is the one of the PyTorch evaluation."""
    structure = _molecule(("other", "C6H5I-CH3SH"))
    vector = torch.rand_like(structure.positions)

    def hvp() -> Tensor:
        pos = structure.positions.clone().requires_grad_(True)
        energy = dftd3(
            structure.replace(positions=pos), param_atm_on(DD64), cutoff=cutoff
        )
        (grad,) = torch.autograd.grad(energy.sum(), pos, create_graph=True)
        (product,) = torch.autograd.grad((grad * vector).sum(), pos)
        return product

    got = hvp()
    assert native and all(native)
    monkeypatch.setenv("TAD_MCTC_DISABLE_NATIVE", "1")
    torch.testing.assert_close(got, hvp(), atol=tol, rtol=0.0)


@pytest.mark.parametrize("name", ["rational", "screened", "zero_product"])
def test_native_product_damping(
    native: list[bool], monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """A three-body damping that is a product over the pairs, whose factor
    the native sum takes as one of ``g``: the energy and the gradient of the
    PyTorch evaluation (by the positions and by the damping parameters)."""
    structure = _molecule(("other", "C6H5I-CH3SH"))
    damping = damping_from_name("rational", name)
    values = {"s6": 1.0, "s8": 0.8, "s9": 1.0, "a1": 0.45, "a2": 4.2}
    values |= {"a3": 0.9, "a4": 1.1, "rs9": 1.1, "alp": 16.0}

    def run() -> tuple[Tensor, ...]:
        tensors: dict[str, Any] = {
            k: torch.tensor(v, **DD64, requires_grad=True)
            for k, v in values.items()
        }
        pos = structure.positions.clone().requires_grad_(True)
        energy = dftd3(
            structure.replace(positions=pos),
            DampingParam(**tensors),
            damping=damping,
            cutoff=cutoff,
        )
        leaves = (pos, tensors["s9"], tensors["a1"], tensors["a2"])
        grads = torch.autograd.grad(energy.sum(), leaves)
        return (energy.detach(), *grads)

    got = run()
    assert native and all(native)
    monkeypatch.setenv("TAD_MCTC_DISABLE_NATIVE", "1")
    for a, b in zip(got, run()):
        torch.testing.assert_close(a, b, atol=tol, rtol=0.0)
