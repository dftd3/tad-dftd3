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
Utility functions for testing.
"""

from __future__ import annotations

import importlib.util

import pytest
import torch
from tad_mctc.data.structures import get_structure
from tad_mctc.io.structure import Structure
from tad_mctc.neighbor.list import NeighborList, build_neighborlist
from tad_mctc.typing import DD, Tensor

from tad_dftd3 import Cutoff, D3Model
from tad_dftd3.model import AtomicC6

__all__ = [
    "c6_of",
    "load_sample",
    "load_structure",
    "ref_tol",
    "requires_triton",
]

requires_triton = pytest.mark.skipif(
    importlib.util.find_spec("triton") is None,
    reason="Triton is not installed.",
)
"""For the tiled three-body term; with ``pytest.mark.cuda``, which skips
without a GPU."""


def c6_of(
    structure: Structure,
    cutoff: Cutoff = Cutoff(),
    pairs: NeighborList | None = None,
) -> AtomicC6:
    """
    Atomic C6 coefficients of `structure`, factored per atom, through the
    steps of :class:`~tad_dftd3.disp.D3Model` (environment, weights,
    coefficients), over the list of the coordination number `pairs` (built
    here if not given); ``.dense()`` is the matrix.
    """
    if pairs is None:
        pairs = build_neighborlist(structure, cutoff.cn)
    d3 = D3Model(cutoff=cutoff)
    weights = d3.weights(structure, d3.environment(structure, pairs))
    return d3.coefficients(structure, weights)


def load_structure(collection: str, record: str, dd: DD) -> Structure:
    """Look up `(collection, record)` via `get_structure`, moved to `dd`."""
    return get_structure(
        collection, record, device=dd["device"], dtype=dd["dtype"]
    )


def load_sample(collection: str, record: str, dd: DD) -> tuple[Tensor, Tensor]:
    """`load_structure`, keeping only `numbers`/`positions`."""
    structure = load_structure(collection, record, dd)
    return structure.numbers, structure.positions


_REF_TOL = {
    torch.float64: {"atol": 1e-12, "rtol": 1e-12},
    torch.float32: {"atol": 1e-8, "rtol": 1e-4},
}


def ref_tol(dtype: torch.dtype) -> dict[str, float]:
    """
    Absolute and relative tolerance of `torch.testing.assert_close` against
    the s-dftd3 references, per dtype.

    Measured against s-dftd3 in float64, energies, gradients, Hessians, C6
    and weights agree to 1e-15 absolute or better (C6, up to 5e2, to 2e-16
    relative), so 1e-12 leaves three orders of magnitude of margin for other
    platforms and still catches any real change. In float32 the agreement is
    limited by the precision of the dtype (relative 2e-7 to 8e-6 measured).
    """
    return _REF_TOL[dtype]
