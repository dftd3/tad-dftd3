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
The three-body damping is called by every evaluation of the ATM term.

s-dftd3 has a single three-body damping, so the comparisons against it
cannot tell whether a damping that is passed is used. Twice the zero damping
does, given tiles, and through `dftd3`. The dampings ported from dftd are tested in
``test_dftd_ports.py``.
"""

from __future__ import annotations

import pytest
import torch
from tad_mctc import Structure
from tad_mctc.typing import DD, Tensor

from tad_dftd3 import Cutoff, Damping, DampingParam, dftd3
from tad_dftd3.damping import (
    PairData,
    RationalTwoBody,
    ThreeBodyDamping,
    ZeroThreeBodyD3,
)
from tad_dftd3.threebody import dispersion_atm
from tad_dftd3.tiles import Tiles

from ..cells import cells
from ..conftest import DEVICE
from ..utils import c6_of, load_structure

DD64: DD = {"device": DEVICE, "dtype": torch.double}

cutoff = Cutoff(cn=15.0, disp2=20.0, disp3=10.0)

param = DampingParam(
    s8=torch.tensor(1.0, **DD64),
    a1=torch.tensor(0.4, **DD64),
    a2=torch.tensor(5.0, **DD64),
    s9=torch.tensor(1.0, **DD64),
)


class Doubled(ZeroThreeBodyD3):
    """Twice the zero damping."""

    def __call__(
        self, products: tuple[Tensor, ...], param: DampingParam
    ) -> Tensor:
        return 2.0 * super().__call__(products, param)


def molecule() -> Structure:
    return load_structure("mb16_43", "SiH4", DD64)


def cell() -> Structure:
    return cells["urea"].to(DEVICE)


def _c6(structure: Structure) -> Tensor:
    return c6_of(structure, cutoff).dense()


@pytest.mark.parametrize("kind", ["molecule", "cell"])
def test_tiles(kind: str) -> None:
    """The evaluation over tiles calls the damping."""
    structure = molecule() if kind == "molecule" else cell()
    c6 = _c6(structure)
    pairs = Tiles.build(structure, cutoff.disp3)
    ref = dispersion_atm(structure, c6, param, pairs, cutoff=cutoff.disp3)
    out = dispersion_atm(
        structure, c6, param, pairs, damping=Doubled(), cutoff=cutoff.disp3
    )
    assert ref.abs().sum() > 0.0
    torch.testing.assert_close(out, 2.0 * ref, atol=1e-14, rtol=1e-12)


@pytest.mark.parametrize("kind", ["molecule", "cell"])
def test_dftd3(kind: str) -> None:
    """A three-body damping given to `dftd3` reaches the ATM term."""
    structure = molecule() if kind == "molecule" else cell()
    two = RationalTwoBody()

    no_atm = dftd3(structure, param, cutoff=cutoff, damping=Damping(two))
    default = dftd3(structure, param, cutoff=cutoff)
    doubled = dftd3(
        structure, param, cutoff=cutoff, damping=Damping(two, Doubled())
    )
    e3 = default - no_atm
    assert e3.abs().sum() > 0.0
    torch.testing.assert_close(
        (doubled - no_atm), 2.0 * e3, atol=1e-14, rtol=0.0
    )


class WithFactor(ZeroThreeBodyD3):
    """The zero damping of D3 times the product of a second factor of each
    pair, two times the damping radius over itself (which must be finite and
    positive): eight times the zero damping of each triple."""

    def factors(
        self, pairs: PairData, param: DampingParam
    ) -> tuple[Tensor, ...]:
        (zero,) = super().factors(pairs, param)
        return zero, 2.0 * pairs.rdamp / pairs.rdamp

    def __call__(
        self, products: tuple[Tensor, ...], param: DampingParam
    ) -> Tensor:
        zero, second = products
        return super().__call__((zero,), param) * second


def test_factors() -> None:
    """Each factor of a damping is multiplied over the three pairs of a
    triple on its own, in its order."""
    structure = molecule()
    two = RationalTwoBody()
    no_atm = dftd3(structure, param, cutoff=cutoff, damping=Damping(two))
    e3 = dftd3(structure, param, cutoff=cutoff) - no_atm
    out = dftd3(
        structure, param, cutoff=cutoff, damping=Damping(two, WithFactor())
    )
    assert e3.abs().sum() > 0.0
    torch.testing.assert_close((out - no_atm), 8.0 * e3, atol=1e-14, rtol=0.0)
