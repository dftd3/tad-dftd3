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
Setup for pytest.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch
from tad_mctc.tools import get_compile_backend
from tad_mctc.tools.testing import fixture_reset_dynamo  # noqa: F401

# avoid randomness and non-deterministic algorithms
np.random.seed(0)
torch.manual_seed(0)
torch.use_deterministic_algorithms(True)

torch.set_printoptions(precision=10)

FAST_MODE: bool = True
"""Flag for fast gradient tests."""

DEVICE: torch.device | None = None
"""Name of Device."""

COMPILE_BACKEND = get_compile_backend()
"""
The `torch.compile` backend for tests. The tests check that the energy traces
as one graph, which Dynamo decides before any backend runs. Without a C++
compiler, `aot_eager` still traces and runs AOTAutograd, just without
generating C++ code.
"""


FORWARD_MODE_BACKEND = "aot_eager"
"""
The backend for compiled forward mode (`jacfwd`). Inductor of PyTorch 2.10
generates wrong code for the forward derivative of a scatter, which every
sum over a neighbour list is: compiled `jacfwd` of
``x.new_zeros(3).index_add(0, idx, f(x)).sum()`` raises "ZeroTensors are
immutable" (with deterministic algorithms, segfaults without), with
`scatter_add` it segfaults, and with `index_put(..., accumulate=True)` it
returns a wrong number. Dynamo and AOTAutograd trace it correctly, and that
the energy traces as one graph is what the tests check; `aot_eager` runs
that graph without Inductor's code generation.
"""


def compile_test(
    fn: Callable[..., Any], *, backend: str | None = None, **kwargs: Any
) -> Callable[..., Any]:
    """
    `torch.compile` on `backend` (default `COMPILE_BACKEND`), called without
    a default device.

    Under `--cuda`, the default device is set, a torch-function mode that
    Dynamo cannot trace through `jacfwd` (PyTorch 2.10, `super().unflatten`),
    even for ``(x**3).sum()``. The inputs are on the device already and the
    package passes devices explicitly, so the compiled code needs no default.
    """
    compiled = torch.compile(fn, backend=backend or COMPILE_BACKEND, **kwargs)

    def call(*args: Any, **kw: Any) -> Any:
        if DEVICE is None:
            return compiled(*args, **kw)

        torch.set_default_device(None)
        try:
            return compiled(*args, **kw)
        finally:
            torch.set_default_device(DEVICE)

    return call


def pytest_addoption(parser: pytest.Parser) -> None:
    """Set up additional command line options."""

    parser.addoption(
        "--cuda",
        action="store_true",
        help="Use GPU as default device.",
    )

    parser.addoption(
        "--detect-anomaly",
        "--da",
        action="store_true",
        help="Enable PyTorch's debug mode for gradient tests.",
    )

    parser.addoption(
        "--fast",
        action="store_true",
        help="Use `fast_mode` for gradient checks (default = True).",
    )

    parser.addoption(
        "--slow",
        action="store_true",
        help="Do *not* use `fast_mode` for gradient checks (default = False).",
    )

    parser.addoption(
        "--tpo-linewidth",
        action="store",
        default=400,
        type=int,
        help=(
            "The number of characters per line for the purpose of inserting "
            "line breaks (default = 80). Thresholded matrices will ignore "
            "this parameter."
        ),
    )

    parser.addoption(
        "--tpo-precision",
        action="store",
        default=6,
        type=int,
        help=(
            "Number of digits of precision for floating point output "
            "(default = 4)."
        ),
    )

    parser.addoption(
        "--tpo-threshold",
        action="store",
        default=1000,
        type=int,
        help=(
            "Total number of array elements which trigger summarization "
            "rather than full `repr` (default = 1000)."
        ),
    )


def pytest_configure(config: pytest.Config) -> None:
    """Pytest configuration hook."""
    global DEVICE, FAST_MODE

    if config.getoption("--detect-anomaly"):
        torch.autograd.anomaly_mode.set_detect_anomaly(True)

    if config.getoption("--fast"):
        FAST_MODE = True
    if config.getoption("--slow"):
        FAST_MODE = False

    if config.getoption("--cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("No cuda devices available.")

        if FAST_MODE is True:
            FAST_MODE = False

            from warnings import warn

            warn(
                "Fast mode for gradient checks not compatible with GPU "
                "execution. Switching to slow mode. Use the '--slow' flag "
                "for GPU tests ('--cuda') to avoid this warning."
                "(Issue: https://github.com/pytorch/pytorch/issues/114536)"
            )

        # deterministic algorithms stay on (set above): some tests compare
        # bitwise or run gradcheck without a tolerance for nondeterminism
        DEVICE = torch.device("cuda:0")
        torch.set_default_device(DEVICE)
    else:
        DEVICE = None

    if config.getoption("--tpo-linewidth"):
        torch.set_printoptions(linewidth=config.getoption("--tpo-linewidth"))

    if config.getoption("--tpo-precision"):
        torch.set_printoptions(precision=config.getoption("--tpo-precision"))

    if config.getoption("--tpo-threshold"):
        torch.set_printoptions(threshold=config.getoption("--tpo-threshold"))

    # register an additional marker
    config.addinivalue_line("markers", "cuda: mark test that require CUDA.")


def pytest_runtest_setup(item: pytest.Function) -> None:
    """Custom marker for tests requiring CUDA."""

    for _ in item.iter_markers(name="cuda"):
        if not torch.cuda.is_available():
            pytest.skip(
                "Torch not compiled with CUDA or no CUDA device available."
            )
