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
Test calculation of two-body and three-body dispersion terms.
"""

from typing import Any, cast

import pytest
import torch
from tad_mctc import Structure
from tad_mctc.batch import pack
from tad_mctc.data import radii
from tad_mctc.io.structure import pack_structures
from tad_mctc.typing import DD, Tensor

from tad_dftd3 import Cutoff, DampingParam, data, disp
from tad_dftd3.pairs import Pairs

from ..conftest import DEVICE
from ..reference import reference_pairwise
from ..references import reference_c6
from ..utils import load_structure, ref_tol

sample_list: list[tuple[str, str]] = [
    ("other", "AmF3"),
    ("mb16_43", "SiH4"),
    ("heavy28", "pbh4_bih3"),
    ("other", "C6H5I-CH3SH"),
    ("mb16_43", "01"),
]

DD64: DD = {"device": DEVICE, "dtype": torch.double}

# TPSS0-D3BJ-ATM parameters
param = {
    "s6": torch.tensor(1.0000),
    "s8": torch.tensor(1.2576),
    "s9": torch.tensor(1.0000),
    "alp": torch.tensor(14.00),
    "a1": torch.tensor(0.3768),
    "a2": torch.tensor(4.5865),
}


def _reference_terms(
    source: tuple[str, str], dd: DD, cutoff: Cutoff | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Atom-resolved two-body and three-body energies of a sample from the
    s-dftd3 Fortran library, in the dtype and on the device of `dd`.
    """
    structure = load_structure(*source, DD64)
    two_body, three_body = reference_pairwise(structure, param, cutoff=cutoff)
    return two_body.sum(-1).to(**dd), three_body.sum(-1).to(**dd)


def test_fail() -> None:
    positions = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    c6 = torch.ones((2, 2))

    # wrong numbers, rejected by `Structure` itself
    with pytest.raises(RuntimeError):
        Structure(numbers=torch.tensor([1]), positions=positions)

    # unsupported element, beyond the tables: an `IndexError` on the CPU,
    # also under `--cuda`, where the lookup would be a device-side assert,
    # which cannot be caught and breaks the device for every later test
    cpu = torch.device("cpu")
    with pytest.raises(IndexError):
        disp.dispersion(
            Structure(
                numbers=torch.tensor([1, 105], device=cpu),
                positions=positions.to(cpu),
            ),
            {key: value.to(cpu) for key, value in param.items()},
            c6.to(cpu),
        )


@pytest.mark.parametrize("name", ["rvdw_table", "r4r2_table"])
def test_fail_table(name: str) -> None:
    """Per-atom (or per-pair) values and truncated tables are rejected."""
    numbers = torch.tensor([1, 1])
    positions = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    c6 = torch.ones((2, 2))

    table = {"rvdw_table": radii.VDW_PAIRWISE, "r4r2_table": data.R4R2}[name](  # type: ignore[operator]
        dtype=torch.float, device=DEVICE
    )
    wrong = {
        "per atom": (
            table[numbers.unsqueeze(-1), numbers.unsqueeze(-2)]
            if name == "rvdw_table"
            else table[numbers]
        ),
        "truncated": table[..., :-1],
        "batched": table.expand(2, *table.shape),
    }
    for t in wrong.values():
        with pytest.raises(ValueError, match=name):
            disp.dispersion(
                Structure(numbers=numbers, positions=positions),
                param,
                c6,
                **{name: t}
            )


def test_keyword_only() -> None:
    """Everything after `c6` is keyword-only, as are all the tables."""
    numbers = torch.tensor([1, 1])
    positions = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    structure = Structure(numbers=numbers, positions=positions)
    c6 = torch.ones((2, 2))
    r4r2 = data.R4R2(dtype=torch.float)
    rvdw = radii.VDW_PAIRWISE(dtype=torch.float)

    # The calls are wrong on purpose, so they are not type-checked.
    with pytest.raises(TypeError, match="positional"):
        cast(Any, disp.dispersion)(structure, param, c6, rvdw, None)
    with pytest.raises(TypeError, match="positional"):
        cast(Any, disp.dispersion2)(structure, param, c6, r4r2, None, 50.0)
    with pytest.raises(TypeError, match="positional"):
        cast(Any, disp.dispersion3)(structure, param, c6, rvdw, 50.0)


def test_float_s9() -> None:
    """`s9`, `rs9` and `alp` may be Python numbers."""
    dd: DD = {"device": DEVICE, "dtype": torch.double}
    structure = load_structure("mb16_43", "SiH4", dd)
    c6 = reference_c6("mb16_43", "SiH4", dd)

    par = {k: v.to(**dd) for k, v in param.items()}
    ref = disp.dispersion(structure, par, c6)

    par_float: dict[str, Tensor | float] = {**par, "s9": 1.0, "alp": 14.0}
    energy = disp.dispersion(structure, par_float, c6)
    torch.testing.assert_close(energy, ref, atol=1e-14, rtol=0.0)

    triangles = Pairs.build(structure, Cutoff()).disp3
    assert triangles is not None
    atm = disp.dispersion3(
        structure,
        DampingParam(s9=1.0, rs9=4.0 / 3.0, alp=14.0),
        c6,
        pairs=triangles,
    )
    atm_ref = disp.dispersion3(
        structure,
        DampingParam(s9=par["s9"], alp=par["alp"]),
        c6,
        pairs=triangles,
    )
    torch.testing.assert_close(atm, atm_ref, atol=1e-14, rtol=0.0)

    # `s9 = 0.0` skips the three-body term
    no_atm = disp.dispersion(structure, {**par, "s9": 0.0}, c6)
    torch.testing.assert_close(no_atm, ref - atm_ref, atol=1e-14, rtol=0.0)


def _terms(
    structure: Structure, c6: Tensor, dd: DD, cutoff: Cutoff
) -> tuple[Tensor, Tensor, Tensor]:
    """The two-body term, the three-body term and the full energy, from the
    given C6, with the tables passed explicitly."""
    rvdw = radii.VDW_PAIRWISE(**dd)
    r4r2 = data.R4R2(**dd)
    par = {k: v.to(**dd) for k, v in param.items()}
    two_body = disp.dispersion(
        structure,
        {**par, "s9": torch.tensor(0.0, **dd)},
        c6,
        rvdw_table=rvdw,
        r4r2_table=r4r2,
        cutoff=cutoff,
    )
    triangles = Pairs.build(structure, cutoff).disp3
    assert triangles is not None
    three_body = disp.dispersion3(
        structure,
        DampingParam(s9=par["s9"], alp=par["alp"]),
        c6,
        pairs=triangles,
        rvdw_table=rvdw,
        cutoff=cutoff,
    )
    full = disp.dispersion(structure, par, c6, cutoff=cutoff)
    return two_body, three_body, full


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
@pytest.mark.parametrize("source", sample_list)
def test_single(dtype: torch.dtype, source: tuple[str, str]) -> None:
    """Each term from the C6 of s-dftd3, and their sum, against s-dftd3's
    pairwise energies, at non-default cutoffs."""
    dd: DD = {"device": DEVICE, "dtype": dtype}
    cutoff = Cutoff(disp2=50.0, disp3=50.0)
    structure = load_structure(*source, dd)
    c6 = reference_c6(*source, dd)
    ref2, ref3 = _reference_terms(source, dd, cutoff)

    two_body, three_body, full = _terms(structure, c6, dd, cutoff)

    assert full.dtype == dtype
    torch.testing.assert_close(two_body, ref2, **ref_tol(dtype))
    torch.testing.assert_close(three_body, ref3, **ref_tol(dtype))
    torch.testing.assert_close(full, (ref2 + ref3), **ref_tol(dtype))


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_batch(dtype: torch.dtype) -> None:
    """All samples in one padded batch, at the default cutoffs."""
    dd: DD = {"device": DEVICE, "dtype": dtype}
    structure = pack_structures([load_structure(*s, dd) for s in sample_list])
    c6 = pack([reference_c6(*s, dd) for s in sample_list])
    refs = [_reference_terms(s, dd) for s in sample_list]

    two_body, three_body, full = _terms(structure, c6, dd, Cutoff())

    ref2 = pack([ref[0] for ref in refs])
    ref3 = pack([ref[1] for ref in refs])
    torch.testing.assert_close(two_body, ref2, **ref_tol(dtype))
    torch.testing.assert_close(three_body, ref3, **ref_tol(dtype))
    torch.testing.assert_close(full, (ref2 + ref3), **ref_tol(dtype))
