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
The damped kernel of a pair, which every enumeration of the two-body term
calls, on its own: without any enumeration of pairs.
"""

from __future__ import annotations

import pytest
import torch
from tad_mctc.data.radii import VDW_PAIRWISE
from tad_mctc.typing import DD, Tensor

from tad_dftd3.cutoff import smooth_cutoff
from tad_dftd3.damping import (
    DampingParam,
    PairData,
    RationalTwoBody,
    TwoBodyDamping,
    ZeroTwoBody,
)
from tad_dftd3.data import R4R2
from tad_dftd3.pairvalues import PairRadii, pair_radii_of
from tad_dftd3.twobody import pair_term

from ..conftest import DEVICE

DD64: DD = {"device": DEVICE, "dtype": torch.double}

param = DampingParam(
    s8=torch.tensor(1.0, **DD64),
    a1=torch.tensor(0.4, **DD64),
    a2=torch.tensor(5.0, **DD64),
    rs6=torch.tensor(1.2, **DD64),
)


def _pairs() -> tuple[Tensor, Tensor, Tensor, PairRadii]:
    # H-C, C-O beyond the cutoff, and a padded pair (0, 0) at distance one
    z_i = torch.tensor([1, 6, 0], device=DEVICE)
    z_j = torch.tensor([6, 8, 0], device=DEVICE)
    rvdw, r4r2 = VDW_PAIRWISE(**DD64), R4R2(**DD64)
    radii = pair_radii_of(z_i, z_j, rvdw, r4r2)
    c6 = torch.tensor([5.0, 20.0, 1.0], **DD64)
    distances = torch.tensor([3.0, 12.0, 1.0], **DD64, requires_grad=True)
    keep = torch.tensor([True, False, False], device=DEVICE)
    return distances, keep, c6, radii


@pytest.mark.parametrize("damping", [RationalTwoBody(), ZeroTwoBody()])
@pytest.mark.parametrize("width", [0.0, 1.0])
def test_damping_and_switch_of_kept_pairs(
    damping: TwoBodyDamping, width: float
) -> None:
    distances, keep, c6, radii = _pairs()
    cutoff = 3.5

    kernel = pair_term(
        distances, keep, c6, radii, damping, param, cutoff, width
    )

    data = PairData(
        distances, radii.qq, c6, radii.rvdw, radii.znum, radii.rdamp
    )
    expected = damping(data, param)
    if width > 0.0:
        expected = expected * smooth_cutoff(distances, cutoff, width)

    assert torch.allclose(kernel[0], expected[0])
    assert (kernel[1:] == 0.0).all()


@pytest.mark.parametrize("damping", [RationalTwoBody(), ZeroTwoBody()])
def test_dropped_pairs_have_a_zero_gradient(damping: TwoBodyDamping) -> None:
    distances, keep, c6, radii = _pairs()

    kernel = pair_term(distances, keep, c6, radii, damping, param, 3.5, 1.0)
    (grad,) = torch.autograd.grad(kernel.sum(), distances)

    assert torch.isfinite(grad).all()
    assert (grad[1:] == 0.0).all()
