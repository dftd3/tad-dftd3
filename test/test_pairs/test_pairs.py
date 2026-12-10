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
How the pairs of each term are enumerated (:mod:`tad_dftd3.pairs`): what a
build holds, when it is stale, that ``dftd3`` reads it for every term and
builds it if not given, and the stacked build for ``vmap`` over a batch.
"""

from __future__ import annotations

import contextlib
from typing import Any

import pytest
import torch
from tad_mctc import Structure
from tad_mctc.io.structure import pack_structures
from tad_mctc.tools.testing import requires_compile
from tad_mctc.typing import DD, Tensor

from tad_dftd3 import dftd3
from tad_dftd3.cutoff import Cutoff
from tad_dftd3.pairs import Pairs, Tiles

from ..cells import TRICLINIC, cells, param_atm_on, param_on, random_cell
from ..conftest import DEVICE, compile_test
from ..reference import reference_energy_per_atom
from ..utils import load_structure

cutoff = Cutoff(cn=15.0, disp2=20.0, disp3=12.0)

tol = 1e-12

DD64: DD = {"device": DEVICE, "dtype": torch.double}


def _molecule() -> Structure:
    return load_structure("other", "C6H5I-CH3SH", DD64)


def _cell() -> Structure:
    return cells["urea"].to(DEVICE)


def _structure(system: str) -> Structure:
    return _molecule() if system == "molecule" else _cell()


########################################################################
# Building


@pytest.mark.parametrize("three_body", [True, False])
@pytest.mark.parametrize("system", ["molecule", "cell"])
def test_one_list_per_term(three_body: bool, system: str) -> None:
    """One list per pair term at its own cutoff, and for the three-body term
    tiles at its cutoff."""
    pairs = Pairs.build(_structure(system), cutoff, three_body=three_body)

    assert pairs.cn.cutoff == cutoff.cn
    assert pairs.disp2.cutoff == cutoff.disp2
    if three_body:
        assert isinstance(pairs.disp3, Tiles)
        assert pairs.disp3.cutoff == cutoff.disp3
    else:
        assert pairs.disp3 is None


def test_stage_labels() -> None:
    """Every step of a build is entered through `stage`, for a profiler."""
    labels: list[str] = []

    def stage(label: str) -> contextlib.AbstractContextManager[None]:
        labels.append(label)
        return contextlib.nullcontext()

    Pairs.build(_cell(), cutoff, stage=stage)
    assert any(label.startswith("nlist: ") for label in labels)
    assert labels[-1] == "tiles"


########################################################################
# Staleness


@pytest.mark.parametrize("term", ["cn", "disp2", "disp3"])
def test_stale_after_moving_beyond_the_skin(term: str) -> None:
    """Stale as soon as any of its lists is: all are checked."""
    structure = _molecule()
    skin = 1.0
    pairs = Pairs.build(structure, cutoff, skin=skin)
    assert not bool(pairs.stale(structure))

    positions = structure.positions.clone()
    positions[0, 0] += 0.4 * skin
    assert not bool(pairs.stale(structure.replace(positions=positions)))

    positions[0, 0] += 0.2 * skin
    assert bool(pairs.stale(structure.replace(positions=positions)))

    # one list built without a skin is always stale
    unskinned = Pairs.build(structure, cutoff)
    lists = {"cn": unskinned.cn, "disp2": unskinned.disp2}
    lists["disp3"] = unskinned.disp3  # type: ignore[assignment]
    mixed = pairs.replace(**{term: lists[term]})
    assert bool(mixed.stale(structure))


def test_without_skin_is_stale() -> None:
    structure = _molecule()
    pairs = Pairs.build(structure, cutoff)
    assert bool(pairs.stale(structure))


########################################################################
# Use by `dftd3`


@pytest.mark.parametrize("system, s9", [("molecule", True), ("cell", False)])
def test_default_builds_pairs(
    monkeypatch: pytest.MonkeyPatch, system: str, s9: bool
) -> None:
    """Without pairs, a molecule or a cell is evaluated over pairs built on
    the call, once, with tiles only for a three-body term."""
    structure = _structure(system)
    p = param_atm_on(DD64) if s9 else param_on(DD64)

    calls: list[bool] = []
    build = Pairs.build

    def counting(*args: Any, three_body: bool = True, **kwargs: Any) -> Pairs:
        calls.append(three_body)
        return build(*args, three_body=three_body, **kwargs)

    monkeypatch.setattr(Pairs, "build", counting)

    energy = dftd3(structure, p, cutoff=cutoff)
    assert calls == [s9]

    ref = reference_energy_per_atom(structure, p, cutoff=cutoff)
    torch.testing.assert_close(energy, ref, atol=tol, rtol=0.0)


def test_without_triples_for_a_three_body_damping() -> None:
    """Pairs without tiles are rejected for a three-body damping."""
    structure = _molecule()
    pairs = Pairs.build(structure, cutoff, three_body=False)

    with pytest.raises(ValueError, match="three-body"):
        dftd3(structure, param_atm_on(DD64), cutoff=cutoff, pairs=pairs)

    # without a three-body term, they are enough
    dftd3(structure, param_on(DD64), cutoff=cutoff, pairs=pairs)


def test_reused_over_steps() -> None:
    """Pairs built with a skin give the energy of s-dftd3 while they are not
    stale, as over the steps of a molecular dynamics."""
    structure = _cell()
    p = param_atm_on(DD64)
    pairs = Pairs.build(structure, cutoff, skin=1.0)

    gen = torch.Generator().manual_seed(7)
    # drawn on the CPU, also under `--cuda`, which makes CUDA the default
    shift = 0.1 * torch.rand(
        structure.positions.shape, generator=gen, device="cpu"
    )
    moved = structure.replace(positions=structure.positions + shift.to(**DD64))
    assert not bool(pairs.stale(moved))

    ref = reference_energy_per_atom(moved, p, cutoff=cutoff)
    reused = dftd3(moved, p, cutoff=cutoff, pairs=pairs)
    torch.testing.assert_close(reused, ref, atol=tol, rtol=0.0)


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_fullgraph_with_pairs_as_argument() -> None:
    """Pairs are a pytree: passed to a compiled function as an argument."""
    structure = cells["periodic_triclinic"].to(DEVICE)
    p = param_atm_on(DD64)
    pairs = Pairs.build(structure, cutoff)

    def energy(s: Structure, pairs: Pairs) -> Tensor:
        return dftd3(s, p, cutoff=cutoff, pairs=pairs)

    out = compile_test(energy, fullgraph=True)(structure, pairs)
    torch.testing.assert_close(
        out, energy(structure, pairs), atol=tol, rtol=0.0
    )


########################################################################
# Stacked, for `vmap` over the systems of a batch


def _batch(system: str) -> list[Structure]:
    if system == "molecule":
        return [
            load_structure("heavy28", "pbh4_bih3", DD64),
            load_structure("other", "C6H5I-CH3SH", DD64),
        ]
    return [
        cells["urea"].to(DEVICE),
        cells["periodic_triclinic"].to(DEVICE),
        random_cell(TRICLINIC, 3, DD64, seed=4),
    ]


@pytest.mark.parametrize(
    "system, three_body", [("molecule", False), ("cell", True)]
)
def test_stacked_has_a_leading_batch_dimension(
    system: str, three_body: bool
) -> None:
    """One set of pairs per system, padded to common sizes, and the elements
    of the batch, padding (zero) included, for the C6 under ``vmap``."""
    systems = _batch(system)
    batch = pack_structures(systems)
    pairs = Pairs.build_stacked(batch, cutoff, three_body=three_body)
    assert pairs.elements == tuple(torch.unique(batch.numbers).tolist())
    assert 0 in pairs.elements

    for nbl in pairs.lists().values():
        assert nbl.idx_i.shape[0] == len(systems)
        assert nbl.idx_i.shape == nbl.idx_j.shape == nbl.mask.shape
    if three_body:
        assert isinstance(pairs.disp3, Tiles)
        assert pairs.disp3.clusters.shape[0] == len(systems)
        assert pairs.disp3.index.slot.shape[0] == len(systems)
    else:
        assert pairs.disp3 is None


@pytest.mark.parametrize("system, s9", [("molecule", True), ("cell", False)])
def test_vmap_over_stacked_pairs(system: str, s9: bool) -> None:
    """`vmap` over the systems of a padded batch, with their stacked pairs,
    gives the energy of each system on its own; padding is zero."""
    systems = _batch(system)
    batch = pack_structures(systems)
    p = param_atm_on(DD64) if s9 else param_on(DD64)
    pairs = Pairs.build_stacked(batch, cutoff, three_body=s9)

    def energy(structure: Structure, pairs: Pairs) -> Tensor:
        return dftd3(structure, p, cutoff=cutoff, pairs=pairs)

    got = torch.func.vmap(energy)(batch, pairs)
    for row, structure in zip(got, systems):
        nat = structure.numbers.shape[-1]
        ref = reference_energy_per_atom(structure, p, cutoff=cutoff)
        torch.testing.assert_close(row[:nat], ref, atol=tol, rtol=0.0)
        assert (row[nat:] == 0).all()
