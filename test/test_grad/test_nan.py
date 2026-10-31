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
Testing dispersion gradient (autodiff).
"""

from __future__ import annotations

import pytest
import torch
from tad_mctc import Structure
from tad_mctc.batch import pack
from tad_mctc.typing import DD

from tad_dftd3 import Cutoff, dftd3

from ..conftest import DEVICE
from ..utils import load_sample, pairs_for

tol = 1e-8


# sample, which previously failed with NaN's
numbers = torch.tensor([6, 6, 6, 6, 6, 6, 6, 6, 1, 1, 1, 1, 1, 7, 8, 8, 8])
positions = torch.tensor(
    [
        [-1.0981, +0.1496, +0.1346],
        [-0.4155, +1.2768, +0.3967],
        [+0.9426, +0.7848, +0.1307],
        [+2.1708, +1.3814, -0.0347],
        [+3.3234, +0.5924, -0.1535],
        [+3.1564, -0.8110, -0.0285],
        [+1.8929, -1.4673, +0.0373],
        [+0.8498, -0.5613, +0.0109],
        [-0.7751, +2.2970, +0.5540],
        [+2.3079, +2.4725, -0.1905],
        [+4.3031, +0.9815, -0.4599],
        [+4.0011, -1.4666, -0.0514],
        [+1.8340, -2.5476, -0.1587],
        [-2.5629, -0.0306, -0.1458],
        [-3.0792, +1.0280, -0.3225],
        [-3.0526, -1.1594, +0.1038],
        [-0.4839, -0.9612, -0.0048],
    ],
)

param = {
    "s6": torch.tensor(1.00000000),
    "s8": torch.tensor(0.78981345),
    "s9": torch.tensor(1.00000000),
    "a1": torch.tensor(0.49484001),
    "a2": torch.tensor(5.73083694),
}


@pytest.mark.grad
@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_single(dtype: torch.dtype) -> None:
    dd: DD = {"device": DEVICE, "dtype": dtype}

    nums = numbers.to(DEVICE)
    pos = positions.to(**dd)
    par = {k: v.to(**dd) for k, v in param.items()}

    pos.requires_grad_(True)

    energy = dftd3(Structure(numbers=nums, positions=pos), par)
    assert not torch.isnan(energy).any(), "Energy contains NaN values"

    energy.sum().backward()

    assert pos.grad is not None
    grad_backward = pos.grad.clone()

    # also zero out gradients when using `.backward()`
    pos.detach_()
    pos.grad.data.zero_()

    assert not torch.isnan(grad_backward).any(), "Gradient contains NaN values"


@pytest.mark.grad
@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("source", [("mb16_43", "LiH"), ("mb16_43", "SiH4")])
def test_batch(dtype: torch.dtype, source: tuple[str, str]) -> None:
    dd: DD = {"device": DEVICE, "dtype": dtype}

    nums = pack(
        (
            numbers.to(DEVICE),
            load_sample(*source, dd)[0],
        )
    )
    pos = pack(
        (
            positions.to(**dd),
            load_sample(*source, dd)[1],
        )
    )
    par = {k: v.to(**dd) for k, v in param.items()}

    pos.requires_grad_(True)

    energy = dftd3(Structure(numbers=nums, positions=pos), par)
    assert not torch.isnan(energy).any(), "Energy contains NaN values"

    energy.sum().backward()

    assert pos.grad is not None
    grad_backward = pos.grad.clone()

    # also zero out gradients when using `.backward()`
    pos.detach_()
    pos.grad.data.zero_()

    assert not torch.isnan(grad_backward).any(), "Gradient contains NaN values"


@pytest.mark.grad
@pytest.mark.parametrize("sparse", [False, True])
def test_param_zero_damping_float32(sparse: bool) -> None:
    """The masked diagonal must not overflow `(rs6 * r0 / r)**14`."""
    from tad_dftd3.damping import Damping, DampingParam, ZeroTwoBody

    dd: DD = {"device": DEVICE, "dtype": torch.float}
    nums, pos = load_sample("mb16_43", "01", dd)

    s8 = torch.tensor(0.722, **dd, requires_grad=True)
    rs6 = torch.tensor(1.217, **dd, requires_grad=True)
    par = DampingParam(s8=s8, rs6=rs6)
    structure = Structure(numbers=nums, positions=pos)
    pairs = pairs_for(structure, Cutoff(), sparse)
    energy = dftd3(structure, par, damping=Damping(ZeroTwoBody()), pairs=pairs)
    energy.sum().backward()

    for g in (s8.grad, rs6.grad):
        assert g is not None
        assert not torch.isnan(g).any(), "Gradient contains NaN values"
