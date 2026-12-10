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
Command line interface: the run
===============================

Reads the structure, builds the pairs of the chosen path, evaluates the
dispersion energy through the steps of :class:`~tad_dftd3.disp.D3Model`,
each timed (and compiled) on its own, and prints the results.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from typing import Any, TypeVar

import torch
from tad_mctc.cli._main import _torch_threads
from tad_mctc.cli._output import print_native_build, print_system_info
from tad_mctc.cli._timing import Timings
from tad_mctc.io.checks import coldfusion_check
from tad_mctc.io.checks.structure import _coldfusion_uses_neighborlist
from tad_mctc.io.read import read_structure
from tad_mctc.io.structure import Structure
from tad_mctc.neighbor import _native
from tad_mctc.typing import Tensor

from ..cutoff import Cutoff
from ..damping import Damping, DampingParam
from ..disp import D3Model, default_damping
from ..pairs import Pairs
from ..reference import _default_reference
from ._args import DTYPES, build_parser
from ._output import (
    print_energy,
    print_gradient,
    print_neighborlists,
    print_parameters,
)

__all__ = ["main"]

T = TypeVar("T")


def _cutoff(args: argparse.Namespace) -> Cutoff:
    """The real-space cutoffs the arguments set."""
    return Cutoff(
        cn=args.cutoff_cn,
        disp2=args.cutoff_disp2,
        disp3=args.cutoff_disp3,
        width2=args.width2,
        width3=args.width3,
    )


class _Compile:
    """
    Compiles each step with ``fullgraph=True``, once per step and shared by
    the runs, or returns it as it is if not `enabled`.
    """

    def __init__(self, enabled: bool) -> None:
        self.compiled: dict[str, Callable[..., Any]] | None = (
            {} if enabled else None
        )

    def __call__(self, fn: Callable[..., T]) -> Callable[..., T]:
        if self.compiled is None:
            return fn
        if fn.__name__ not in self.compiled:
            self.compiled[fn.__name__] = torch.compile(fn, fullgraph=True)
        return self.compiled[fn.__name__]


def _evaluate(
    args: argparse.Namespace,
    d3: D3Model,
    param: DampingParam,
    damping: Damping,
    pairs: Pairs,
    structure: Structure,
    timings: Timings,
    compiled: _Compile,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """
    The atom-resolved two- and three-body energy (``None`` without a
    three-body damping) and, with ``--grad``, the gradient with respect to
    the positions: the steps of :class:`~tad_dftd3.disp.D3Model`, in the
    order its call runs them, each timed (and compiled) on its own.
    """
    positions = structure.positions
    if args.grad:
        positions = positions.detach().requires_grad_(True)
        structure = structure.replace(positions=positions)

    with timings.stage("coordination number"):
        env = compiled(d3.environment)(structure, pairs.cn)
    with timings.stage("reference weights"):
        weights = compiled(d3.weights)(structure, env)
    with timings.stage("atomic C6"):
        c6 = compiled(d3.coefficients)(structure, weights, pairs.elements)

    with timings.stage("two-body"):
        energy2 = compiled(d3.dispersion2)(
            structure, param, c6, pairs.disp2, damping.two
        )
    energy3 = None
    if damping.three is not None:
        assert pairs.disp3 is not None, "built with the three-body term"
        with timings.stage("three-body"):
            energy3 = compiled(d3.dispersion3)(
                structure, param, c6, pairs.disp3, damping.three
            )

    gradient = None
    if args.grad:
        energy = energy2 if energy3 is None else energy2 + energy3
        with timings.stage("gradient (backward)"):
            (gradient,) = torch.autograd.grad(energy.sum(), positions)

    return energy2, energy3, gradient


def _load_parameters(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> DampingParam:
    """The damping parameters of the functional, with an unknown functional
    or a damping variant it does not have reported as a usage error."""
    try:
        return DampingParam.from_functional(
            args.func,
            damping=args.damping,
            atm=args.atm,
            dtype=DTYPES[args.dtype],
            device=torch.device("cuda") if args.cuda else None,
        )
    except (KeyError, ValueError) as e:
        # A `KeyError` quotes its message, which is a sentence here.
        message = e.args[0] if e.args else str(e)
        parser.error(f"--func {args.func}: {message}")


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``tad_dftd3`` command line tool."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.nlist_only and args.grad:
        parser.error("--nlist-only computes no energy to differentiate.")
    if args.compile and args.mode == "recompute":
        parser.error(
            "--mode recompute checkpoints in the backward pass, which "
            "does not trace, so it cannot be combined with --compile."
        )

    if args.cuda and not torch.cuda.is_available():
        raise SystemExit("--cuda given but no CUDA device is available.")

    param = _load_parameters(parser, args)

    with _torch_threads(args.omp):
        _run(args, param)
    return 0


def _run(args: argparse.Namespace, param: DampingParam) -> None:
    """Carry out the run the parsed arguments describe."""
    timings = Timings(args.timing)
    d3 = D3Model(
        cutoff=_cutoff(args),
        max_triples=args.max_triples,
        checkpoint=args.mode == "recompute",
    )
    damping = default_damping(param)
    three_body = damping.three is not None

    with timings.stage("read structure"):
        structure = read_structure(args.structure, dtype=DTYPES[args.dtype])

    # A neighbour search on the CPU runs through tad-mctc's native
    # extension, as does the three-body term (its sum with the default
    # damping) and the optional
    # check on the structure just read, unless it is a small molecule
    # compared directly. Loading the extension
    # can mean compiling it, so it is its own step rather than part of
    # whichever search happens to come first.
    checks_with_native = args.coldfusion_check and (
        _coldfusion_uses_neighborlist(structure)
    )
    uses_native = checks_with_native or not args.cuda
    if uses_native:
        with timings.stage("native extension"):
            _native.is_available()

    if args.coldfusion_check:
        with timings.stage("cold-fusion check"):
            coldfusion_check(structure)
    if args.cuda:
        with timings.stage("move to device"):
            structure = structure.to(torch.device("cuda"))

    if args.nlist_only:
        # the search alone, without the tiles of the three-body term
        lists = Pairs.search(structure, d3.cutoff, stage=timings.stage)
        print_system_info(args.structure, structure)
        if uses_native:
            print_native_build(_native.build_info())
        print_neighborlists(lists)
        timings.report()
        return

    # as `dftd3` builds them, with each step of the build timed
    pairs = Pairs.build(
        structure,
        d3.cutoff,
        three_body=three_body,
        stage=timings.stage,
    )
    with timings.stage("load reference"):
        d3 = d3.replace(ref=_default_reference(structure.positions))

    compiled = _Compile(args.compile)
    if args.compile:
        # A first run compiles every step (and its backward pass), so that
        # the timed run below shows the compiled steps only.
        with timings.stage("compile (warm-up)"):
            _evaluate(
                args,
                d3,
                param,
                damping,
                pairs,
                structure,
                Timings(False),
                compiled,
            )

    energy2, energy3, gradient = _evaluate(
        args, d3, param, damping, pairs, structure, timings, compiled
    )

    print_system_info(args.structure, structure)
    if uses_native:
        print_native_build(_native.build_info())
    print_parameters(args.func, param, damping)
    print_neighborlists(pairs.lists())
    print_energy(
        energy2.detach(), None if energy3 is None else energy3.detach()
    )
    if gradient is not None:
        print_gradient(gradient, structure)
    timings.report()
