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
How the pairs of each term are enumerated (:mod:`tad_dftd3.pairs`): what the
dense and sparse builds hold, when they are stale, and that ``dftd3`` reads
them for every term, including its default.
"""

from __future__ import annotations

import contextlib
from typing import Any

import pytest
import torch
from tad_mctc import Structure
from tad_mctc.neighbor.triples import TripleList
from tad_mctc.tools.testing import requires_compile
from tad_mctc.typing import DD

from tad_dftd3 import dftd3
from tad_dftd3 import disp as disp_module
from tad_dftd3.cutoff import Cutoff
from tad_dftd3.pairs import DensePairs, SparsePairs

from ..cells import cells, param_atm_on, param_on
from ..conftest import DEVICE, compile_test
from ..utils import load_structure

cutoff = Cutoff(cn=15.0, disp2=20.0, disp3=12.0)

tol = 1e-12

DD64: DD = {"device": DEVICE, "dtype": torch.double}


def _molecule() -> Structure:
    return load_structure("other", "C6H5I-CH3SH", DD64)


def _cell() -> Structure:
    return cells["urea"].to(DEVICE)


########################################################################
# Building


def test_dense_molecule_builds_nothing() -> None:
    pairs = DensePairs.build(_molecule(), cutoff)
    assert (pairs.cn, pairs.disp2, pairs.disp3) == (None, None, None)


@pytest.mark.parametrize("three_body", [True, False])
def test_dense_cell_one_table_per_term(three_body: bool) -> None:
    """Each term gets a table at its own cutoff, as s-dftd3's lattice
    points."""
    pairs = DensePairs.build(_cell(), cutoff, three_body=three_body)

    assert pairs.cn is not None and pairs.disp2 is not None
    assert pairs.cn.cutoff == cutoff.cn
    assert pairs.disp2.cutoff == cutoff.disp2
    if three_body:
        assert pairs.disp3 is not None
        assert pairs.disp3.cutoff == cutoff.disp3
    else:
        assert pairs.disp3 is None


def test_dense_fill_keeps_complete_pairs() -> None:
    """Complete pairs come back as they are, so that a call on pairs built
    beforehand builds nothing (nor replaces, which does not trace)."""
    empty = DensePairs()
    assert empty.fill(_molecule(), cutoff) is empty

    built = DensePairs.build(_cell(), cutoff)
    assert built.fill(_cell(), cutoff) is built


@pytest.mark.parametrize("three_body", [True, False])
def test_dense_fill_builds_only_missing(three_body: bool) -> None:
    """A table that is there is kept; the missing ones of the terms are
    built at their own cutoff."""
    given = DensePairs.build(_cell(), Cutoff(disp2=30.0)).disp2
    pairs = DensePairs(disp2=given).fill(_cell(), cutoff, three_body=three_body)

    assert pairs.disp2 is given
    assert pairs.cn is not None and pairs.cn.cutoff == cutoff.cn
    if three_body:
        assert pairs.disp3 is not None
        assert pairs.disp3.cutoff == cutoff.disp3
    else:
        assert pairs.disp3 is None


@pytest.mark.parametrize("three_body", [True, False])
@pytest.mark.parametrize("system", ["molecule", "cell"])
def test_sparse_one_list_per_term(three_body: bool, system: str) -> None:
    """One list per term at its own cutoff, and for the three-body term the
    triangles of its list."""
    structure = _molecule() if system == "molecule" else _cell()
    pairs = SparsePairs.build(structure, cutoff, three_body=three_body)

    assert pairs.cn.cutoff == cutoff.cn
    assert pairs.disp2.cutoff == cutoff.disp2
    if three_body:
        assert isinstance(pairs.disp3, TripleList)
        assert pairs.disp3.pairs.cutoff == cutoff.disp3
    else:
        assert pairs.disp3 is None


def test_stage_labels() -> None:
    """Every step of a build is entered through `stage`, for a profiler."""
    labels: list[str] = []

    def stage(label: str) -> contextlib.AbstractContextManager[None]:
        labels.append(label)
        return contextlib.nullcontext()

    DensePairs.build(_cell(), cutoff, stage=stage)
    assert labels == [
        f"periodic shifts ({t})" for t in ("cn", "disp2", "disp3")
    ]

    labels.clear()
    SparsePairs.build(_cell(), cutoff, stage=stage)
    assert any(label.startswith("nlist: ") for label in labels)
    assert labels[-1] == "triples"


########################################################################
# Staleness


def test_dense_is_never_stale() -> None:
    structure = _cell()
    pairs = DensePairs.build(structure, cutoff)
    moved = structure.replace(positions=structure.positions + 5.0)
    assert not bool(pairs.stale(moved))


@pytest.mark.parametrize("term", ["cn", "disp2", "disp3"])
def test_sparse_stale_after_moving_beyond_the_skin(term: str) -> None:
    """Stale as soon as any of its lists is: all are checked."""
    structure = _molecule()
    skin = 1.0
    pairs = SparsePairs.build(structure, cutoff, skin=skin)
    assert not bool(pairs.stale(structure))

    positions = structure.positions.clone()
    positions[0, 0] += 0.4 * skin
    assert not bool(pairs.stale(structure.replace(positions=positions)))

    positions[0, 0] += 0.2 * skin
    assert bool(pairs.stale(structure.replace(positions=positions)))

    # one list built without a skin is always stale
    unskinned = SparsePairs.build(structure, cutoff)
    lists = {"cn": unskinned.cn, "disp2": unskinned.disp2}
    lists["disp3"] = unskinned.disp3  # type: ignore[assignment]
    mixed = pairs.replace(**{term: lists[term]})
    assert bool(mixed.stale(structure))


def test_sparse_without_skin_is_stale() -> None:
    structure = _molecule()
    pairs = SparsePairs.build(structure, cutoff)
    assert bool(pairs.stale(structure))


########################################################################
# Use by `dftd3`


@pytest.mark.parametrize("system", ["molecule", "cell"])
def test_dense_and_sparse_agree(system: str) -> None:
    structure = _molecule() if system == "molecule" else _cell()
    p = param_atm_on(DD64)

    dense = dftd3(structure, p, cutoff=cutoff, pairs=DensePairs())
    built = dftd3(
        structure, p, cutoff=cutoff, pairs=DensePairs.build(structure, cutoff)
    )
    sparse = dftd3(
        structure, p, cutoff=cutoff, pairs=SparsePairs.build(structure, cutoff)
    )
    assert pytest.approx(dense.cpu(), abs=tol) == built.cpu()
    assert pytest.approx(dense.cpu(), abs=tol) == sparse.cpu()


def test_default_is_sparse_for_a_cell(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without pairs, a cell is evaluated over sparse pairs built on the
    call, the three-body term included."""
    structure = _cell()
    p = param_atm_on(DD64)
    dense = dftd3(structure, p, cutoff=cutoff, pairs=DensePairs())

    def fail(*_: Any, **__: Any) -> Any:
        raise AssertionError("dense term")

    monkeypatch.setattr(disp_module, "_dispersion2_dense", fail)
    monkeypatch.setattr(disp_module, "dispersion_atm_periodic", fail)

    energy = dftd3(structure, p, cutoff=cutoff)
    assert pytest.approx(dense.cpu(), abs=tol) == energy.cpu()


def test_default_is_dense_for_a_molecule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    structure = _molecule()
    p = param_atm_on(DD64)
    sparse = dftd3(
        structure, p, cutoff=cutoff, pairs=SparsePairs.build(structure, cutoff)
    )

    def fail(*_: Any, **__: Any) -> Any:
        raise AssertionError("sparse term")

    monkeypatch.setattr(disp_module, "dispersion2_sparse", fail)
    monkeypatch.setattr(disp_module, "dispersion_atm_sparse", fail)

    energy = dftd3(structure, p, cutoff=cutoff)
    assert pytest.approx(sparse.cpu(), abs=tol) == energy.cpu()


def test_sparse_without_triples_for_a_three_body_damping() -> None:
    """The three-body term would silently fall back to the dense one."""
    structure = _molecule()
    pairs = SparsePairs.build(structure, cutoff, three_body=False)

    with pytest.raises(ValueError, match="three-body"):
        dftd3(structure, param_atm_on(DD64), cutoff=cutoff, pairs=pairs)

    # without a three-body term, they are enough
    dftd3(structure, param_on(DD64), cutoff=cutoff, pairs=pairs)


def test_reused_over_steps() -> None:
    """Pairs built with a skin give the energy of fresh ones while they are
    not stale, as over the steps of a molecular dynamics."""
    structure = _cell()
    p = param_atm_on(DD64)
    pairs = SparsePairs.build(structure, cutoff, skin=1.0)

    gen = torch.Generator().manual_seed(7)
    shift = 0.1 * torch.rand(structure.positions.shape, generator=gen)
    moved = structure.replace(positions=structure.positions + shift.to(**DD64))
    assert not bool(pairs.stale(moved))

    fresh = dftd3(moved, p, cutoff=cutoff, pairs=DensePairs())
    reused = dftd3(moved, p, cutoff=cutoff, pairs=pairs)
    assert pytest.approx(fresh.cpu(), abs=tol) == reused.cpu()


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
@pytest.mark.parametrize("kind", ["dense", "sparse"])
def test_fullgraph_with_pairs_as_argument(kind: str) -> None:
    """Pairs are a pytree: passed to a compiled function as an argument."""
    structure = cells["periodic_triclinic"].to(DEVICE)
    p = param_on(DD64)  # the dense ATM term of a cell does not trace
    build = DensePairs.build if kind == "dense" else SparsePairs.build
    pairs = build(structure, cutoff, three_body=False)

    def energy(s: Structure, pairs: DensePairs | SparsePairs) -> torch.Tensor:
        return dftd3(s, p, cutoff=cutoff, pairs=pairs)

    out = compile_test(energy, fullgraph=True)(structure, pairs)
    assert pytest.approx(energy(structure, pairs).cpu(), abs=tol) == out.cpu()
