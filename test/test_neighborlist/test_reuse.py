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
The three-body term over pairs built once and reused: the shapes kept over
the rebuilds of a molecular dynamics (so a compiled step is traced once),
also those of the lists, and `vmap` over replicas that share the pairs.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from tad_mctc import Structure
from tad_mctc.autograd import vmap_matches_loop
from tad_mctc.io.structure import pack_structures
from tad_mctc.tools.testing import requires_compile
from tad_mctc.typing import DD, Tensor
from torch._dynamo.utils import counters

from tad_dftd3 import dftd3
from tad_dftd3.cutoff import Cutoff
from tad_dftd3.pairs import Pairs

from ..cells import cells, param_atm_on
from ..conftest import DEVICE, compile_test

cutoff = Cutoff(cn=15.0, disp2=20.0, disp3=12.0)

tol = 1e-12

DD64: DD = {"device": DEVICE, "dtype": torch.double}


def _energy_over(
    structure: Structure, pairs: Pairs, cut: Cutoff = cutoff
) -> Callable[[Tensor], Tensor]:
    """Total energy as a function of the positions, over given pairs."""
    param = param_atm_on(DD64)

    def energy(positions: Tensor) -> Tensor:
        moved = structure.replace(positions=positions)
        return dftd3(moved, param, cutoff=cut, pairs=pairs).sum()

    return energy


def _jittered(structure: Structure, seed: int) -> Structure:
    generator = torch.Generator().manual_seed(seed)
    # drawn on the CPU, also under `--cuda`, which makes CUDA the default
    noise = torch.randn(
        structure.positions.shape, generator=generator, device="cpu"
    )
    return structure.replace(
        positions=structure.positions + 0.1 * noise.to(**DD64)
    )


@requires_compile
@pytest.mark.usefixtures("reset_dynamo")
def test_compiled_once_over_rebuilds() -> None:
    """The forces of a compiled step over pairs rebuilt for moved atoms, as
    in a molecular dynamics, each with the sizes of the pairs before
    (``like``), where the number of tiles changes: traced once, and as
    without compiling."""
    structure = cells["urea"].to(**DD64)

    def forces(positions: Tensor, pairs: Pairs) -> Tensor:
        return -torch.func.grad(_energy_over(structure, pairs))(positions)

    compiled = compile_test(forces, fullgraph=True)
    counters.clear()
    pairs: Pairs | None = None
    tiles = set()
    for seed in range(4):
        moved = _jittered(structure, seed)
        pairs = Pairs.build(moved, cutoff, skin=1.0, like=pairs)
        fresh = Pairs.build(moved, cutoff).disp3
        assert fresh is not None
        tiles.add(fresh.index.slot.shape[0])
        got = compiled(moved.positions, pairs)
        want = forces(moved.positions, pairs)
        torch.testing.assert_close(got, want, atol=tol, rtol=0.0)

    assert len(tiles) > 1, "rebuilds that change the tiles"
    assert counters["stats"]["unique_graphs"] == 1


@pytest.mark.parametrize("stacked", [False, True])
def test_lists_keep_their_capacities(stacked: bool) -> None:
    """Built like pairs with longer lists, the lists keep their capacities,
    also those split by system."""
    structure = cells["urea"].to(**DD64)
    build: Callable[..., Pairs] = Pairs.build
    if stacked:
        structure = pack_structures([structure, _jittered(structure, 0)])
        build = Pairs.build_stacked

    longer = Cutoff(cn=30.0, disp2=40.0, disp3=cutoff.disp3)
    wide = build(structure, longer, three_body=False)
    plain = build(structure, cutoff, three_body=False)
    pairs = build(structure, cutoff, three_body=False, like=wide)
    for term, nbl in pairs.lists().items():
        capacity = nbl.idx_i.shape[-1]
        assert capacity == wide.lists()[term].idx_i.shape[-1]
        assert capacity > plain.lists()[term].idx_i.shape[-1]


def test_vmap_over_replicas() -> None:
    """Replicas that share one set of pairs, built with a skin that covers
    them, each give their own energy: the chunks are cut to their
    triangles, which `vmap` over the positions allows, since the index is
    not batched."""
    structure = cells["periodic_triclinic"].to(**DD64)
    pairs = Pairs.build(structure, cutoff, skin=1.0)
    replicas = torch.stack(
        [_jittered(structure, seed).positions for seed in range(3)]
    )
    assert vmap_matches_loop(_energy_over(structure, pairs), replicas, atol=tol)
