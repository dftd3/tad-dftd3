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
Testing composition of `torch.func` transforms (`vmap`, `jacrev`, `jacfwd`)
with the full `dftd3` energy.

Batched results are compared to the same quantity evaluated sample by sample.
Building the pairs is data dependent, so under `vmap` the pairs of each
system are built beforehand and batched with it.
"""

from __future__ import annotations

import pytest
import torch
from tad_mctc import Structure
from tad_mctc.batch import pack
from tad_mctc.data import radii
from tad_mctc.typing import DD, Callable, Tensor

from tad_dftd3 import data, dftd3
from tad_dftd3.cutoff import Cutoff
from tad_dftd3.pairs import Pairs

from ..conftest import DEVICE
from ..utils import load_sample

tol = 1e-8


names: tuple[tuple[str, str], tuple[str, str]] = (
    ("mb16_43", "LiH"),
    ("mb16_43", "SiH4"),
)
"""Two molecules of different sizes, so that the batch is padded."""


def setup(
    dtype: torch.dtype,
    s9: float | None,
) -> tuple[Tensor, Tensor, list[Tensor], list[Tensor], dict[str, Tensor]]:
    """
    A padded batch, its samples, and the parameters. Without `s9` there is
    no three-body term; a tensor `s9` always has it, whatever its value.
    """
    dd: DD = {"device": DEVICE, "dtype": dtype}

    nums = [load_sample(*src, dd)[0] for src in names]
    pos = [load_sample(*src, dd)[1] for src in names]

    param = {
        "s6": torch.tensor(1.00000000, **dd),
        "s8": torch.tensor(0.78981345, **dd),
        "a1": torch.tensor(0.49484001, **dd),
        "a2": torch.tensor(5.73083694, **dd),
    }
    if s9 is not None:
        param["s9"] = torch.tensor(s9, **dd)
    return pack(nums), pack(pos), nums, pos, param


def batch_pairs(
    numbers: Tensor, positions: Tensor, s9: float | None, cutoff: Cutoff
) -> Pairs:
    """
    The pairs of each system of the padded batch, stacked for `vmap`, with
    the three-body term if `s9` is set.
    """
    return Pairs.build_stacked(
        Structure(numbers=numbers, positions=positions),
        cutoff,
        three_body=s9 is not None,
    )


def per_sample(
    fn: Callable[[Tensor, Tensor], Tensor],
    nums: list[Tensor],
    pos: list[Tensor],
) -> Tensor:
    """Evaluate `fn` for each sample separately and pad to a common shape."""
    return pack([fn(n, p) for n, p in zip(nums, pos)])


@pytest.mark.parametrize("s9", [None, 1.0])
def test_vmap_energy(s9: float | None) -> None:
    numbers, positions, nums, pos, param = setup(torch.double, s9)
    pairs = batch_pairs(numbers, positions, s9, Cutoff())

    def energy(n: Tensor, p: Tensor, pr: Pairs | None = None) -> Tensor:
        return dftd3(Structure(numbers=n, positions=p), param, pairs=pr)

    ref = per_sample(energy, nums, pos)
    out = torch.func.vmap(energy, in_dims=(0, 0, 0))(numbers, positions, pairs)

    assert out.shape == ref.shape
    torch.testing.assert_close(out, ref, atol=tol, rtol=0.0)


@pytest.mark.parametrize("s9", [None, 1.0])
@pytest.mark.parametrize("jac", ["jacrev", "jacfwd"])
def test_vmap_jac(s9: float | None, jac: str) -> None:
    numbers, positions, nums, pos, param = setup(torch.double, s9)
    jacfn = getattr(torch.func, jac)
    pairs = batch_pairs(numbers, positions, s9, Cutoff())

    def energy(n: Tensor, p: Tensor, pr: Pairs | None = None) -> Tensor:
        structure = Structure(numbers=n, positions=p)
        return dftd3(structure, param, pairs=pr).sum(-1)

    grad = jacfn(energy, argnums=1)
    ref = per_sample(grad, nums, pos)
    out = torch.func.vmap(grad, in_dims=(0, 0, 0))(numbers, positions, pairs)

    assert out.shape == ref.shape
    torch.testing.assert_close(out, ref, atol=tol, rtol=0.0)


@pytest.mark.parametrize("jac, s9", [("jacrev", 1.0), ("jacfwd", None)])
def test_jac_of_vmap(s9: float | None, jac: str) -> None:
    """`jac(vmap(...))` over the whole batch (outer derivative)."""
    numbers, positions, nums, pos, param = setup(torch.double, s9)
    jacfn = getattr(torch.func, jac)
    pairs = batch_pairs(numbers, positions, s9, Cutoff())

    def energy(n: Tensor, p: Tensor, pr: Pairs | None = None) -> Tensor:
        structure = Structure(numbers=n, positions=p)
        return dftd3(structure, param, pairs=pr).sum(-1)

    def total(p: Tensor) -> Tensor:
        return torch.func.vmap(energy, in_dims=(0, 0, 0))(
            numbers, p, pairs
        ).sum()

    ref = per_sample(torch.func.jacrev(energy, argnums=1), nums, pos)
    out = jacfn(total)(positions)

    assert out.shape == ref.shape
    torch.testing.assert_close(out, ref, atol=tol, rtol=0.0)


@pytest.mark.parametrize(
    "outer, inner, s9",
    [
        ("jacfwd", "jacrev", 1.0),
        ("jacrev", "jacfwd", None),
        ("jacfwd", "jacfwd", 1.0),
    ],
)
def test_vmap_hessian(
    s9: float | None,
    outer: str,
    inner: str,
) -> None:
    """Second derivatives under `vmap` for all forward/reverse mixes."""
    numbers, positions, nums, pos, param = setup(torch.double, s9)
    pairs = batch_pairs(numbers, positions, s9, Cutoff())

    def energy(n: Tensor, p: Tensor, pr: Pairs | None = None) -> Tensor:
        structure = Structure(numbers=n, positions=p)
        return dftd3(structure, param, pairs=pr).sum(-1)

    def hess(f: Callable[..., Tensor], a: str, b: str) -> Callable[..., Tensor]:
        return getattr(torch.func, a)(
            getattr(torch.func, b)(f, argnums=1), argnums=1
        )

    # `jacrev(jacrev)` of the unbatched energy is the reference
    ref = per_sample(hess(energy, "jacrev", "jacrev"), nums, pos)
    out = torch.func.vmap(hess(energy, outer, inner), in_dims=(0, 0, 0))(
        numbers, positions, pairs
    )

    assert out.shape == ref.shape
    torch.testing.assert_close(out, ref, atol=tol, rtol=0.0)


# Forward mode over the (Z, Z) `rvdw` table pushes ~10⁴ tangents.
@pytest.mark.parametrize(
    "jac, name, s9",
    [
        ("jacrev", "rcov", 1.0),
        ("jacrev", "rvdw", 1.0),
        ("jacrev", "r4r2", None),
        ("jacfwd", "rcov", None),
        ("jacfwd", "r4r2", 1.0),
    ],
)
def test_vmap_jac_table(
    s9: float | None,
    jac: str,
    name: str,
) -> None:
    """
    Per-element gradients of a padded batch, with the table shared by all
    systems. The padding atoms must neither turn the gradients non-finite
    nor send a gradient to the dummy entry 0 of the table.
    """
    numbers, positions, nums, pos, param = setup(torch.double, s9)
    dd: DD = {"device": DEVICE, "dtype": torch.double}

    table = {  # type: ignore[operator]
        "rcov": radii.COV_D3,
        "rvdw": radii.VDW_PAIRWISE,
        "r4r2": data.R4R2,
    }[name](**dd)
    pairs = batch_pairs(numbers, positions, s9, Cutoff())

    def energy(
        n: Tensor, p: Tensor, t: Tensor, pr: Pairs | None = None
    ) -> Tensor:
        return dftd3(
            Structure(numbers=n, positions=p),
            param,
            pairs=pr,
            **{f"{name}_table": t},  # type: ignore[arg-type]
        ).sum(-1)

    # `jacrev` of the unbatched energy is the reference
    rev = torch.func.jacrev(energy, argnums=(1, 2))
    ref_pos = per_sample(lambda n, p: rev(n, p, table)[0], nums, pos)
    ref_table = torch.stack([rev(n, p, table)[1] for n, p in zip(nums, pos)])

    grad = getattr(torch.func, jac)(energy, argnums=(1, 2))

    out_pos, out_table = torch.func.vmap(grad, in_dims=(0, 0, None, 0))(
        numbers, positions, table, pairs
    )

    assert torch.isfinite(out_pos).all()
    assert torch.isfinite(out_table).all()

    assert out_table.shape == (numbers.shape[0], *table.shape)
    torch.testing.assert_close(out_table, ref_table, atol=tol, rtol=0.0)
    torch.testing.assert_close(out_pos, ref_pos, atol=tol, rtol=0.0)

    # nothing reaches the dummy entry or the padding atoms
    assert (out_table[:, 0] == 0).all()
    if name == "rvdw":
        assert (out_table[:, :, 0] == 0).all()
    assert (out_pos[numbers == 0] == 0).all()


def test_vmap_jacrev_changed_cutoff() -> None:
    """
    `vmap(jacrev)` with cutoffs short enough to cut pairs and triples of
    these molecules, so the cutoffs reach the coordination number and both
    dispersion terms in the traced graph.
    """
    s9 = 1.0
    numbers, positions, nums, pos, param = setup(torch.double, s9)
    cutoff = Cutoff(cn=4.0, disp2=6.0, disp3=6.0)

    def energy(
        n: Tensor, p: Tensor, c: Cutoff, pr: Pairs | None = None
    ) -> Tensor:
        return dftd3(
            Structure(numbers=n, positions=p), param, cutoff=c, pairs=pr
        ).sum(-1)

    def grad(c: Cutoff) -> Callable[..., Tensor]:
        return torch.func.jacrev(
            lambda n, p, pr=None: energy(n, p, c, pr), argnums=1
        )

    def batched(c: Cutoff) -> Tensor:
        pairs = batch_pairs(numbers, positions, s9, c)
        return torch.func.vmap(grad(c), in_dims=(0, 0, 0))(
            numbers, positions, pairs
        )

    ref = per_sample(grad(cutoff), nums, pos)
    out = batched(cutoff)

    assert out.shape == ref.shape
    torch.testing.assert_close(out, ref, atol=tol, rtol=0.0)

    # only meaningful if the cutoffs change the result
    default = batched(Cutoff())
    assert not torch.allclose(out, default, atol=1e-10, rtol=0)


def test_vmap_structure() -> None:
    """
    `vmap` directly over a padded batch of `Structure`s, and derivatives by
    replacing the positions in the structure.
    """
    s9 = 1.0
    numbers, positions, nums, pos, param = setup(torch.double, s9)
    batch = Structure(numbers=numbers, positions=positions)
    pairs = batch_pairs(numbers, positions, s9, Cutoff())

    def energy(structure: Structure, pr: Pairs | None = None) -> Tensor:
        return dftd3(structure, param, pairs=pr).sum(-1)

    def grad(structure: Structure, pr: Pairs) -> Tensor:
        def from_positions(p: Tensor) -> Tensor:
            return energy(structure.replace(positions=p), pr)

        return torch.func.jacrev(from_positions)(structure.positions)

    def ref_energy(n: Tensor, p: Tensor) -> Tensor:
        return energy(Structure(numbers=n, positions=p))

    ref = torch.stack([ref_energy(n, p) for n, p in zip(nums, pos)])
    out = torch.func.vmap(energy)(batch, pairs)
    torch.testing.assert_close(out, ref, atol=tol, rtol=0.0)

    ref_grad = per_sample(torch.func.jacrev(ref_energy, argnums=1), nums, pos)
    out_grad = torch.func.vmap(grad)(batch, pairs)
    torch.testing.assert_close(out_grad, ref_grad, atol=tol, rtol=0.0)
