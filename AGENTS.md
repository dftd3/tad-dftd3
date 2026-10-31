# AGENTS.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository. (`CLAUDE.md` in this repo is just `@AGENTS.md`, so this is the file that is actually loaded.)

## Project overview

`tad_dftd3` is a PyTorch (re-)implementation of the DFT-D3 dispersion
correction, differentiable end-to-end for single structures or batches. It
depends on the sibling package `tad-mctc` for tensor utilities, coordination
numbers, batching, and data — the public functions here
take a `tad_mctc.io.structure.Structure` (atomic numbers and coordinates in
Bohr), single or batched.

Molecules, batches and periodic cells are supported (a `Structure` with a
`lattice`), including the three-body (ATM) term, which for a cell sums over
an atom of the cell with two images, like s-dftd3. How the pairs of each
term (coordination number `cn`, two-body `disp2`, ATM `disp3`) are
enumerated is one `pairs.Pairs` value (see `CONTEXT.md`), the analogue of
s-dftd3's `get_lattice_points`, built eagerly before the energy and either
`DensePairs` (all pairs; for a cell one `PeriodicShifts` per term at its own
cutoff) or `SparsePairs` (one `NeighborList` per term from one shared search,
and for `disp3` the `TripleList` of its list), never mixed. `dftd3`/
`D3Model`/`dispersion` take it as `pairs` (default: sparse for a cell,
dense for a molecule, built per call); `dispersion2`/`dispersion3` take one
entry (`TermPairs`) and dispatch on its type. Nothing in `pairs.py` is
D3-specific: it is meant to be shared with D4. `SparsePairs.build` uses
tad-mctc's `build_neighborlists` for its `stage` hook (the CLI
timer). The triples grow as `cutoff**6`, but the dense molecular ATM is
O(nat³) whatever the cutoff. `D3Model` passes C6 factored per atom
(`model.AtomicC6`) and builds the `(nat, nat)` matrix only for dense pairs:
over a list, a lookup in a matrix that needs a gradient creates one of its
full size per chunk in the backward pass, so the sparse kernels take
`pair(i, j)` (they still accept a matrix from a direct caller).
The sparse ATM term runs over the triangles of its list: each triple holds
its three sides as slots of the list, so distance, C6 and radii are formed
once per pair, not per triple side (about 3x faster per MD step, eagerly,
than recomputing them per triple). Built with the pairs, they are reused
while `SparsePairs.stale` is false and are fixed-shape for
`fullgraph`/`vmap`; `dispersion3` also accepts a bare list from a direct
caller and builds them when called.
Sparse and dense must agree; `test/test_neighborlist/` checks
that, split into sparse molecular / periodic / ATM like tad-mctc's tests.

## Transform compatibility

Everything in this package must be compatible with `torch.func.vmap`,
`torch.compile(fullgraph=True)`, `torch.func.jacrev` and
`torch.func.jacfwd`, in addition to plain autograd. Concretely:

- Do not read tensor values to decide control flow or shapes (`.item()`,
  `bool(tensor)`, `.any()`, data-dependent shapes), and do not branch on
  whether a tensor is zero. Use `torch.where` and masks, or make the choice
  static: a Python number or `None` is a constant to the trace, as for `s9`
  (see `disp.default_damping`) and the unset fields of `DampingParam`.
- Keep configuration in `tad_mctc.tree.Node` values (tensors as leaves, the
  rest as static context) and do not rebuild them with `replace` inside code
  that must be traced; Dynamo cannot trace `Node.replace`, nor methods like
  `dict.items()` on class-level dicts (use tuples).
- Data-dependent work, such as building periodic image shifts or neighbour
  lists, happens eagerly outside the graph and is passed in (`pairs`). Only
  the pairs builds (`DensePairs.build`/`fill`, `SparsePairs.build`) call
  `build_periodic_shifts`; `D3Model` fills missing dense shifts before the
  first step, and the two- and three-body terms never build them (for them,
  `None` means a molecule, and a cell without shifts raises). Only the
  coordination number, given `None` for a cell, defers to tad-mctc's
  `CNModel`, which builds them (as `test/utils.c6_of` relies on).
- A new feature needs a test under each transform where it applies (see
  `test/test_disp/test_compile.py`, `test/test_grad/`,
  `test/test_periodic/test_compile.py`).

## Validation

Keep a check only if, without it, a wrong number would come out silently
(a per-atom array passed as an element table, shifts or a neighbour list too
short for a cutoff, a damping parameter that is not set). Where Python or
torch already raises, even less politely (wrong types, unknown keywords,
an element beyond the tables), let it raise. A check reads shapes, types and
`None`-ness only, or goes through tad-mctc's `check_compatible`, which skips
itself under transforms.

## Commands

### Environment

Create a conda env from `environment.yaml`, then install this project with
`pip install -e .[dev]` (pulls in `tad-mctc`, black, covdefaults, the `dftd3`
Python bindings, mypy, pre-commit, pylint, pytest, pytest-cov,
pytest-random-order, pytest-xdist, tox).

### Tests

```sh
pytest -q

# a single test file / test
pytest test/test_disp/test_dftd3.py
pytest test/test_disp/test_dftd3.py::test_name -vv

# by marker or keyword
pytest -m grad           # gradcheck tests (slow)
pytest -m large           # large-molecule tests (slow)
pytest -k weight_references -vv

# full matrix across supported Python/PyTorch pairs
tox                       # random order, skips "large" tests
tox -- test               # include "large" tests too
```

`pytest.ini_options` sets `addopts = --doctest-modules` — every `>>>` example
in a module docstring is executed as a test and must match its printed output
exactly (see `python-style` skill). `conftest.py` seeds `numpy`/`torch` RNGs
and enables `torch.use_deterministic_algorithms(True)` by default; `--cuda`,
`--slow`, `--detect-anomaly`/`--da`, and `--jit` toggle GPU/slow-gradcheck/
anomaly-detection/JIT modes.

Never finish a task with fewer tests passing than before you started; check
the pass/skip/xfail counts against a run before your change.

### Type checking, linting, coverage

```sh
mypy                                    # disallow_untyped_defs, strict flags
pre-commit run --files <files touched>  # isort, black (line length 80),
                                         # pyupgrade, setup-cfg-fmt, zizmor,
                                         # mypy (skipped in pre-commit.ci)
```

Coverage gate is 90% (`covdefaults` + `fail_under = 90`).

### Testing against s-dftd3

Rather than hardcoded reference tensors, tests compare against values
computed live by the Fortran `s-dftd3` implementation through its Python
bindings. `dftd3` (the PyPI package) is a **required** test dependency — it
is pulled in by the `[dev]`/`[tox]` extras — and ships a self-contained wheel
with the compiled library bundled, so no from-source build or
`LD_LIBRARY_PATH` is needed. When a test needs a new reference quantity,
extend `test/reference.py` — it holds exactly the functions its callers use
(`reference_energy_per_atom`, `reference_pairwise`,
`reference_gradient`, `reference_hessian`), not a general-purpose framework.
`cutoff=None` (its default) leaves s-dftd3 at its own compiled-in cutoffs, so
a comparison against tad-dftd3's own defaults checks *which values* those
are; pass a `tad_dftd3.cutoff.Cutoff` to pin s-dftd3 to a specific one
instead.

Prefer extending this pattern (edit `test/reference.py` / the existing test
modules) over building a parallel benchmark or demo script.

## Architecture

Public API is re-exported from `src/tad_dftd3/__init__.py`:
`dftd3` (the top-level entry point), `Cutoff`, and the submodules `cutoff`,
`damping`, `data`, `defaults`, `disp`, `model`, `ncoord`, `pairs`,
`pairvalues`, `reference`, `threebody`, `twobody`.

The `tad_dftd3` command line (`cli/`) reuses tad-mctc's private
`tad_mctc.cli` timer and sections, so it depends on the exact tad-mctc pin.
It calls the steps of `D3Model` itself, in the order of `D3Model.__call__`,
each in its own timed stage (and with `--compile` compiled once), over pairs
built by the same `DensePairs.build`/`SparsePairs.build` (with their `stage`
hook). So the order of the steps is written out twice, in `__call__` and in
the CLI; `test/test_cli/` checks the CLI's printed numbers against `dftd3`,
which catches the two drifting apart. The library has no timing hook.

The dispersion energy is assembled as a pipeline, each stage its own module.
`D3Model.__call__` runs it step by step in s-dftd3's order (`environment`,
`weights`, `coefficients`, the C6 matrix for dense pairs, `dispersion2`,
`dispersion3`), each step a plain public method that can be called on its
own, and adds the two terms. Evaluation settings (`cutoff`, `max_triples`,
`checkpoint`) are fields of the model, so the step calls read like the
Fortran ones. `environment` returns an `Environment`, for D3 the
coordination number, so that D4 can add its charges there.

1. **Coordination number** — `ncoord` re-exports `tad_mctc.ncoord`'s
   `coordination_number`/`cn_d3`/`exp_count`, but with the D3-specific cutoff
   default (`defaults.D3_CN_CUTOFF`) rather than `tad_mctc`'s own generic one
   — pass `cutoff` explicitly to reproduce `disp.dftd3`'s behavior if calling
   `tad_mctc.ncoord` directly.
2. **Gaussian weighting of D3 references** — `model.weight_references`, using
   `reference.Reference` (bundled reference C6/CN data, backed by
   `reference-c6.pt`) and a weighting function such as
   `model.gaussian_log_weight`, which returns log-weights so that the
   normalization is a softmax (no float64 detour, no underflow).
3. **Atomic C6** — `model.factored_c6` combines the weights with the
   reference table into per-atom factors (`AtomicC6`); `dense()` (=
   `model.atomic_c6`) is the `(nat, nat)` matrix the dense terms take.
4. **Damping** — a `damping.Damping` pairs a `TwoBodyDamping` (one class per
   s-dftd3 variant, e.g. `RationalTwoBody`, `ZeroTwoBody`) with an optional
   `ThreeBodyDamping`; both read one `DampingParam` through `value()`, which
   supplies the variant's defaults and raises for a missing parameter. Both
   are called by the kernels, per pair with a `PairData` and per triple with
   a `TripleData` (like dftd's `get_3b_damp`, `s9` included); the kernels
   own only geometry, masks and cutoffs. Every enumeration calls the
   damping through one shared kernel, `twobody.pair_term` per pair and
   `threebody.atm_term` per triple (damping, switch, mask; the dense
   molecular ATM term too, its oracle is s-dftd3), so a change to how a
   pair or triple is damped is made once. `ZeroThreeBodyD3` is the only
   three-body damping of s-dftd3 (dftd's `zero_avg` on D3's `rvdw` radii).
   The data tuples carry two radii per pair, and each damping reads the one
   it is defined with: `rvdw` (s-dftd3's zero, mzero, `ZeroThreeBodyD3`) or the
   model radius `rdamp = sqrt(3 r4r2_i r4r2_j)`, as in D4 (the dampings
   ported from the Fortran `dftd` project, which scale it to
   `a1 * rdamp + a2` with dftd's defaults 1 and 0). This prepares a general
   tad-dftd where each model supplies `rdamp`. The C6 and radii of the pairs
   are formed in one module, `pairvalues`, for both terms and every
   enumeration: `pair_radii` for all pairs (dense), `slot_values` for the
   slots of a list (sparse, with its conventions: flat batch, phantom atom).
   The radii stay a named `PairRadii` up to `TripleData`/`PairData`; never
   stack them into an unnamed axis. dftd is work in progress: its
   ports have no reference values and Koide is untested, on purpose; tests
   must not depend on dftd output yet.
5. **Assembly** — `disp.dispersion` (from given C6) runs the term steps of
   `D3Model`: `dispersion2` and, if the damping has a three-body part,
   `dispersion3`; `disp.dftd3` (= `D3Model()(...)`) runs all steps. Each term has
   one function per way of enumerating its pairs, with no dispatch inside
   them, in one module per term next to its shared kernel: `twobody` (the
   dense sum and `dispersion2_sparse`) and `threebody` (`dispersion_atm`
   for a molecule, `dispersion_atm_periodic` and `dispersion_atm_sparse`).
   `disp` is the flow only: `dispersion2`/`dispersion3` there choose among them by the
   type of `pairs` only. `damping/` holds only the dampings
   (`damping.dispersion_atm` is a re-export of the name released in 0.7.0).

`cutoff.Cutoff` holds one real-space cutoff per term (`cn`, `disp2`, `disp3`)
since they decay at different rates (exponential, R⁻⁶, R⁻⁹ respectively) —
mirrors s-dftd3's `realspace_cutoff` so both implementations discard the same
pairs/triples at the same distance.
`width2`/`width3` switch the two- and three-body terms off smoothly over the
last `width` Bohr (`cutoff.smooth_cutoff`, s-dftd3's quintic); the default of
zero is the hard cutoff. Tests pin both to s-dftd3 through
`test/reference.py`.

Because the dispersion energy is fully differentiable, forces are a plain
`torch.autograd.grad` backward pass and the Hessian is two backward passes
(see `examples/forces.py`, `examples/hessian.py`); there is no analytic
gradient code path to keep in sync by hand.

### Regenerating test reference data

`test/references/<collection>/<record>.json` (coordination number, reference
weights, C6 fixtures, keyed by the `(collection, record)` of `get_structure`) is
generated by `tools/refs/gen_refs.py`, which drives a from-source Fortran
build of `s-dftd3` (via `fpm` or `meson`, see `tools/refs/README.md`) —
needed only because these three quantities have no accessor in the `dftd3`
Python package's C API. The structures are listed in `SAMPLE_LIST` as `(collection, record)` pairs for `tad_mctc.data.structures.get_structure`; the tests use the same pairs. Do not
hand-edit the generated JSON files. Used by `test/test_model/` (C6 and
weights are fed in from here, not from tad-dftd3's own code).
