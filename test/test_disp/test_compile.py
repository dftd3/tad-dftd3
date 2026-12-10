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
Testing `torch.compile` of the DFT-D3 energy.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from tad_mctc import Structure
from tad_mctc.batch import pack
from tad_mctc.tools.testing import requires_compile
from tad_mctc.typing import DD, Tensor

from tad_dftd3 import data, dftd3, disp
from tad_dftd3.cutoff import Cutoff
from tad_dftd3.pairs import Pairs

from ..conftest import DEVICE, compile_test
from ..utils import load_sample


@pytest.fixture(name="dispersion3_calls")
def fixture_dispersion3_calls(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """
    Count the evaluations (or traces) of the three-body term. A plain
    function, since Dynamo cannot trace a `unittest.mock` object.
    """
    calls: list[int] = []
    original = disp.dispersion3

    def counting(*args: Any, **kwargs: Any) -> Tensor:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(disp, "dispersion3", counting)
    return calls


pytestmark = pytest.mark.usefixtures("reset_dynamo")


tol = 1e-8

DD64: DD = {"device": DEVICE, "dtype": torch.double}

names = [("mb16_43", "SiH4")]


def _setup(
    source: tuple[str, str], s9: float = 1.0
) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    """
    A molecule and its parameters, `s9` as a tensor: whatever its value,
    the three-body term is traced.
    """
    dd: DD = {"device": DEVICE, "dtype": torch.double}

    numbers, positions = load_sample(*source, dd)

    param = {
        "s6": torch.tensor(1.00000000, **dd),
        "s8": torch.tensor(0.78981345, **dd),
        "s9": torch.tensor(s9, **dd),
        "a1": torch.tensor(0.49484001, **dd),
        "a2": torch.tensor(5.73083694, **dd),
    }
    return numbers, positions, param


@requires_compile
@pytest.mark.parametrize("source", names)
def test_fullgraph(source: tuple[str, str]) -> None:
    """
    A single graph, from a cold start (a graph-breaking compile earlier in
    the same process runs the untraceable code eagerly and can leave state
    behind that lets a later `fullgraph=True` pass), with cutoffs short
    enough to cut pairs and triples of this molecule: the cutoffs reach the
    coordination number and both dispersion terms.
    """
    numbers, positions, param = _setup(source)
    cutoff = Cutoff(cn=4.0, disp2=6.0, disp3=6.0)
    structure = Structure(numbers=numbers, positions=positions)

    # built beforehand: data dependent
    pairs = Pairs.build(structure, cutoff)

    ref = dftd3(structure, param, cutoff=cutoff)
    compiled = compile_test(
        lambda n, p, pr: dftd3(
            Structure(numbers=n, positions=p), param, cutoff=cutoff, pairs=pr
        ),
        fullgraph=True,
    )
    out = compiled(numbers, positions, pairs)

    torch.testing.assert_close(out, ref, atol=tol, rtol=0.0)

    # only meaningful if the cutoffs change the result
    default = dftd3(structure, param)
    assert not torch.allclose(ref, default, atol=1e-10, rtol=0)


@requires_compile
def test_fullgraph_vmap_jacrev() -> None:
    """
    Compiled gradients of a padded batch, with respect to the positions and
    a shared per-element table.
    """

    dd: DD = {"device": DEVICE, "dtype": torch.double}
    _, _, param = _setup(("mb16_43", "SiH4"))

    sources = [("mb16_43", "LiH"), ("mb16_43", "SiH4")]
    numbers = pack([load_sample(*src, dd)[0] for src in sources])
    positions = pack([load_sample(*src, dd)[1] for src in sources])
    r4r2 = data.R4R2(**dd)

    # the pairs of each system, built beforehand and batched with it
    pairs = Pairs.build_stacked(
        Structure(numbers=numbers, positions=positions), Cutoff()
    )

    def energy(n: Tensor, p: Tensor, t: Tensor, pr: Pairs) -> Tensor:
        return dftd3(
            Structure(numbers=n, positions=p), param, r4r2_table=t, pairs=pr
        ).sum(-1)

    grad = torch.func.vmap(
        torch.func.jacrev(energy, argnums=(1, 2)), in_dims=(0, 0, None, 0)
    )
    ref = grad(numbers, positions, r4r2, pairs)
    out = compile_test(grad, fullgraph=True)(numbers, positions, r4r2, pairs)

    for r, o in zip(ref, out):
        torch.testing.assert_close(o, r, atol=tol, rtol=0.0)


@requires_compile
@pytest.mark.parametrize("source", names)
def test_fullgraph_float_s9(
    source: tuple[str, str], dispersion3_calls: list[int]
) -> None:
    """
    A Python number `s9` is a constant to the trace: for `s9 = 0.0` the
    three-body term is not evaluated under `fullgraph=True`, unlike for a
    tensor `s9` of zero, and `s9 = 1.0` gives the energy of a tensor.
    """
    numbers, positions, param = _setup(source, 0.0)
    structure = Structure(numbers=numbers, positions=positions)
    ref = dftd3(structure, param)
    dispersion3_calls.clear()  # a tensor `s9`, even zero, has the term

    # the triangles too, which only a tensor `s9` uses
    pairs = Pairs.build(structure, Cutoff())

    param_float = {**param, "s9": 0.0}
    compiled = compile_test(
        lambda n, p, pr: dftd3(
            Structure(numbers=n, positions=p), param_float, pairs=pr
        ),
        fullgraph=True,
    )
    out = compiled(numbers, positions, pairs)

    torch.testing.assert_close(out, ref, atol=tol, rtol=0.0)
    assert len(dispersion3_calls) == 0

    # a tensor `s9` of zero is traced, so the term is evaluated
    torch._dynamo.reset()  # pylint: disable=protected-access
    compiled = compile_test(
        lambda n, p, pr: dftd3(
            Structure(numbers=n, positions=p), param, pairs=pr
        ),
        fullgraph=True,
    )
    out = compiled(numbers, positions, pairs)

    torch.testing.assert_close(out, ref, atol=tol, rtol=0.0)
    assert len(dispersion3_calls) > 0

    # `s9 = 1.0` as a number, against the tensor
    torch._dynamo.reset()  # pylint: disable=protected-access
    param_one = {**param, "s9": torch.tensor(1.0, **DD64)}
    ref = dftd3(structure, param_one)
    compiled = compile_test(
        lambda n, p, pr: dftd3(
            Structure(numbers=n, positions=p), {**param, "s9": 1.0}, pairs=pr
        ),
        fullgraph=True,
    )
    out = compiled(numbers, positions, pairs)
    torch.testing.assert_close(out, ref, atol=tol, rtol=0.0)


@requires_compile
@pytest.mark.parametrize("source", names)
def test_float_s9_as_argument(
    source: tuple[str, str], dispersion3_calls: list[int]
) -> None:
    """
    As in the README, the `Structure`, `param` with `s9 = 0.0` and the
    pairs (built beforehand, without the three-body term) are arguments of
    the compiled function, not captured: the three-body term is still
    skipped.
    """
    numbers, positions, param = _setup(source, 0.0)
    structure = Structure(numbers=numbers, positions=positions)
    ref = dftd3(structure, param)
    dispersion3_calls.clear()  # a tensor `s9`, even zero, has the term

    pairs = Pairs.build(structure, Cutoff(), three_body=False)
    compiled = compile_test(dftd3, fullgraph=True)
    out = compiled(structure, {**param, "s9": 0.0}, pairs=pairs)

    torch.testing.assert_close(out, ref, atol=tol, rtol=0.0)
    assert len(dispersion3_calls) == 0
