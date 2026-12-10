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
an atom of the cell with two images, like s-dftd3. The pairs of each term
(coordination number `cn`, two-body `disp2`, ATM `disp3`) are one
`pairs.Pairs` value (see `CONTEXT.md`), the analogue of s-dftd3's
`get_lattice_points`, built eagerly before the energy: one `NeighborList`
for each pair term from one shared search, and for `disp3` its
`tiles.Tiles`. There is no all-pairs (dense) evaluation: it was removed,
for molecules too, in favour of one code path, and so was the three-body
term over the triangles of a neighbour list (tad-mctc's `Triangles` of
atoms), which the tiles replaced. `dftd3`/`D3Model`/`dispersion` take it as
`pairs` (default: built per call); `dispersion2`/`dispersion3` take one
entry (a `NeighborList` or the `Tiles`), which they require. For `vmap` over the systems of a
batch, `Pairs.build_stacked` splits the lists of the one search of the
batch by system (tad-mctc's `split_by_system`, padded to the largest
system) and builds the tiles of every system at once, each numbered from
zero, stacked at common sizes (`Tiles.build_stacked`, through tad-mctc's
`Triangles.from_pairs` with a `system` per pair). Both builds record the
elements of the structure as static `Pairs.elements`, which `D3Model` hands
to the C6 step: under `vmap` and `torch.compile` it cannot find them
(`torch.unique`), and without them it groups over all elements (about 2x
slower forces under `vmap`). Nothing in `pairs.py` or `tiles.py` is
D3-specific: they are meant to be shared with D4. `Pairs.build` uses
tad-mctc's `build_neighborlists` for its `stage` hook (the CLI timer). The
triangles grow as `cutoff**6` per atom. `D3Model` passes C6 factored per
atom (`model.AtomicC6`): over a list, a lookup in a matrix that needs a
gradient creates one of its full size per chunk in the backward pass, so
the kernels take `pair(i, j)` (they still accept a matrix from a direct
caller; `AtomicC6.dense()` is the matrix, a model output tested against
s-dftd3).

The tiles are clusters of at most eight atoms (recursive coordinate
bisection within each system) and the pairs of clusters, with an image
shift, of which a pair of atoms lies within the cutoff plus skin, built
eagerly with their own `stale`. The clusters' graph is indexed by tad-mctc's
`neighbor.triangles.Triangles` (`from_pairs`), and a triangle of atoms is an
entry of one dense `8x8x8` block: of a triangle of clusters, of a tile with
two of its atoms in one cluster, or of a cluster alone. Cluster 0 is
padding only, and the padding entries of the index point at it, so they
add nothing; the number of clusters follows from the number of atoms, and
that of the tiles and of the clusters' triangles is rounded up. One atom
crossing into another cluster adds or drops a whole tile, so rounding alone
does not keep the shapes over the rebuilds of an MD: `Pairs.build(...,
like=pairs)` keeps the sizes of the tiles before where the new ones fit
and the capacities of the lists before as their least ones (tad-mctc's
`min_capacity`), so they only grow, and a compiled MD step is not traced
again for them (`test_reuse.py::test_compiled_once_over_rebuilds`, on
urea, whose tiles change). `build_stacked` expands a lattice shared by the
batch to one per system.
`threebody.dispersion_atm` (the one function of the term, which
`dispersion3` calls) evaluates it in one of three ways:

- **Triton kernels** (`_tiled_kernels.py`, imported lazily, Triton is the
  optional `[cuda]` extra), on CUDA, for the dampings of the native sum
  (`threebody._native_damping`: the averaged zero
  damping with its coefficient folded into `z`, and those that are a
  product over the pairs, folded into `g`), forward and backward, as a
  custom operator (`_tiled_kernels.tiled_atm`, `torch.library.custom_op`
  `tad_dftd3::tiled_atm` with `register_autograd` and a backward operator,
  opaque to `torch.compile`, also `fullgraph`) whose derivative is by the
  pair factors `u`, `g`, `z` only; the factors themselves are formed in
  torch, in chunks recomputed in the backward pass (`_Chunked`; compiled,
  at once), so autograd still does C6, CN, lattice and parameters.
- **The same blocks in PyTorch** (`threebody._dispersion_atm_blocks`),
  wherever the kernels cannot run, chosen at the call
  (`threebody._in_kernels`): on a CPU, without Triton, for another damping
  (Koide), and under a `torch.func` transform or in forward mode
  (`threebody._transformed`: `vmap`, `grad`, `jacrev`, `jacfwd`, `jvp`,
  `hessian`, `forward_ad`, also around a compiled function), which the
  operators have no rule for (`vmap` would raise, and forward mode give a
  zero derivative without a word). It reads PyTorch's private counters
  `torch._C._functorch.get_dynamic_layer_stack_depth()` and
  `forward_ad._current_level`, which Dynamo reads too (a tensor's transform
  cannot be seen under `torch.compile`). They take any damping (through
  `atm_term`, broadcast over a block) and work under every transform and to
  any order, on any device, in chunks of `max_triples` triangles
  (`defaults.MAX_TRIPLES_CPU`/`_GPU`), each recomputed in the backward pass
  under `checkpoint`. Eagerly (not under `torch.compile` or `vmap`), the
  candidates of the clusters' triangles are cut to the real ones
  (`compact=True`). Compiled on a GPU in `float32`, they are about 1.5x to
  8x slower than the kernels; in `float64`, Inductor fuses the pair factors
  into the block kernel of an energy without gradient and forms them per
  triangle, slower than eagerly. On a CPU they are 1.5x to 5x faster than
  the triangles of a list were in PyTorch, from about 100 atoms.
- **tad-mctc's native sum** (`tad_mctc.neighbor.atm.atm_energy`), eagerly
  on a CPU where the extension is requested (`TAD_MCTC_NATIVE`), for the
  dampings of the kernels, not under `checkpoint` nor a `torch.func`
  transform (`threebody._dispersion_atm_native`, asked with
  `runs_natively` on the tiles' index): over the triangles of a neighbour
  list at the cutoff that it searches for at each call (`Triangles.build`
  of tad-mctc, a few percent of the sum), from the pair factors `u`, `g`,
  `z`, which torch forms (in chunks, again in the backward pass, by
  `_chunked`, about 40% less memory for forces of a large system) and
  autograd differentiates; `create_graph` goes through torch; with a
  gradient, one pass forms the energies and the sums of the backward pass
  for equal weights, which the forces' backward pass scales. About 4x to 8x
  faster than the blocks for energy and forces on one thread: until tad-mctc
  has a native kernel over tiles, this is the one place that still builds
  triangles of atoms. Nothing here selects it; `test_atm.py::test_native_*`
  opt in, and the whole suite also passes with `TAD_MCTC_NATIVE=1`.

The kernels' forward operator's sums for a gradient of ones are outputs,
saved for the backward operator, which leaves them as they are and returns
new gradients: overwriting them would save about 0.9 GB for forces of
41,000 atoms, but a second backward pass of a kept graph
(`retain_graph=True`, `gradcheck`) would then raise
(`test_tiles.py::test_retained_graph`). `set_materialize_grads(False)` keeps
autograd from forming zero gradients for them (about 1 GB for forces of
41,000 atoms). After a change to an operator's schema, clear Inductor's
cache (`/tmp/$USER/torchinductor_$USER`): a cached graph calls the old
schema. Under `create_graph=True` (a second derivative), the backward pass
of the operator runs no kernel: autograd differentiates the same energies
in the blocks in PyTorch (`threebody._kernel_energy`, of the kernels'
folded factors), with a graph of its own
(`torch.autograd.function.once_differentiable` would instead silently drop
the term from a Hessian: the incoming gradient of an energy needs none).
Atomic adds make their sums non-reproducible at the last bits. As on the
CPU, a forward pass whose factors need a gradient also forms the sums of
the backward pass for a gradient of ones, which the backward pass scales if
its gradient is the same on all atoms (that of a total energy).

`test/test_neighborlist/` checks the term over tiles: the blocks against
s-dftd3 for every system kind (`test_tiles.py::test_blocks_hold_every_triangle`,
`test_atm.py`), under every transform and in chunks; the kernels on a GPU
against the blocks (skipped without one or without Triton); and the reuse
of pairs over rebuilds (`test_reuse.py`). The index itself is tested in
tad-mctc, against brute force. Energies of cells, with the three-body term,
are in `test/test_periodic/test_energy.py`, those of molecules in
`test/test_disp/`; under `--cuda`, these run through the kernels.

The tests keep one s-dftd3 comparison per system kind (molecule, padded
batch, cell) and quantity, one test per transform and feature, and every
check that raises; a new sample or parametrization must reach code or a
case that no other test does.

Every path computes in the dtype of the positions, `float32` or `float64`,
with no mixed precision (no `float64` accumulation of `float32` terms).
Where many terms go into one atom's energy, they are spread over copies of
the energies that are summed at the end, which keeps `float32` within
about 1e-6 of `float64`: 32 per chunk on a GPU (`threebody._LANES_GPU`,
which also avoids atomic adds waiting on each other), 32 in the tiles'
kernels (`_ENERGY_LANES`) and 8 per thread in tad-mctc's native sum.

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
- Data-dependent work, such as building neighbour lists and tiles, happens
  eagerly outside the graph and is passed in (`pairs`). Only
  `Pairs.build`/`build_stacked` (and `D3Model` when no pairs are given)
  build them; the terms never search (but for tad-mctc's native sum on a
  CPU, eagerly, see above). Under `vmap` and `torch.compile` the pairs must
  be built beforehand; `jacrev`/`jacfwd` build them inline (tad-mctc
  unwraps the transform), `test_tiles.py::test_built_under_transforms`.
- A new feature needs a test under each transform where it applies (see
  `test/test_disp/test_compile.py`, `test/test_grad/`,
  `test/test_periodic/test_compile.py`).
- The three-body term runs the kernels eagerly and compiled (a custom
  operator), and the same blocks in PyTorch under a `torch.func` transform
  (also compiled) and to second order, `test_tiles.py::test_transforms`
  and `::test_second_derivative`.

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
`pairvalues`, `reference`, `threebody`, `tiles`, `twobody`.

The `tad_dftd3` command line (`cli/`) reuses tad-mctc's private
`tad_mctc.cli` timer and sections, so it depends on the exact tad-mctc pin.
It calls the steps of `D3Model` itself, in the order of `D3Model.__call__`,
each in its own timed stage (and with `--compile` compiled once), over pairs
built by the same `Pairs.build` (with its `stage` hook). So the order of the steps is written out twice, in `__call__` and in
the CLI; `test/test_cli/` checks the CLI's printed numbers against `dftd3`,
which catches the two drifting apart. The library has no timing hook.

The dispersion energy is assembled as a pipeline, each stage its own module.
`D3Model.__call__` runs it step by step in s-dftd3's order (`environment`,
`weights`, `coefficients`, `dispersion2`, `dispersion3`), each step a plain public method that can be called on its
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
   reference table into per-atom factors (`AtomicC6`), which the terms take;
   `dense()` (= `model.atomic_c6`) is the `(nat, nat)` matrix.
4. **Damping** — a `damping.Damping` pairs a `TwoBodyDamping` (one class per
   s-dftd3 variant, e.g. `RationalTwoBody`, `ZeroTwoBody`) with an optional
   `ThreeBodyDamping`; both read one `DampingParam` through `value()`, which
   supplies the variant's defaults and raises for a missing parameter. The
   two-body damping is called per pair with a `PairData`. The three-body
   damping is separable over the three pairs of a triple, as every one of
   dftd's (`get_3b_damp`): `factors(PairData)` gives one or more factors
   per pair and `__call__(products)` the damping of a triple (`s9`
   included) from their products over its three pairs. This is what makes
   the term fast: `threebody.pair_factors` forms everything that costs
   (square roots, powers, the switch, the cutoff as `g = 0`) once per pair
   of the list, and `threebody.atm_term` only multiplies the factors of a
   triple's three pairs (about 1.3x faster than gathering distances and
   radii per triple, and less memory for the backward pass). A new
   three-body damping must be separable in this way. The kernels own only
   geometry, masks and cutoffs. The damping is called through one kernel
   per term, `twobody.pair_term` per pair and `threebody.pair_factors` /
   `threebody.atm_term` for the triples, so a change to how a pair or
   triple is damped is made once. `ZeroThreeBodyD3` is the only
   three-body damping of s-dftd3 (dftd's `zero_avg` on D3's `rvdw` radii).
   `PairData` carries two radii per pair, and each damping reads the one
   it is defined with: `rvdw` (s-dftd3's zero, mzero, `ZeroThreeBodyD3`) or the
   model radius `rdamp = sqrt(3 r4r2_i r4r2_j)`, as in D4 (the dampings
   ported from the Fortran `dftd` project, which scale it to
   `a1 * rdamp + a2` with dftd's defaults 1 and 0). This prepares a general
   tad-dftd where each model supplies `rdamp`. The C6 and radii of the pairs
   are formed in one module, `pairvalues`, for both terms: `slot_values` for
   the slots of a list (with its conventions: flat batch, phantom atom).
   The radii stay a named `PairRadii` up to `PairData`; never
   stack them into an unnamed axis. dftd is work in progress: its
   ports have no reference values and Koide is untested, on purpose; tests
   must not depend on dftd output yet.
5. **Assembly** — `disp.dispersion` (from given C6) runs the term steps of
   `D3Model`: `dispersion2` and, if the damping has a three-body part,
   `dispersion3`; `disp.dftd3` (= `D3Model()(...)`) runs all steps. Each term
   lives in its own module next to its kernel: `twobody`
   (`dispersion2`, over a list) and `threebody` (`dispersion_atm`, over
   `Tiles`). There is one function per term,
   without a suffix for how it is evaluated. `disp` is the flow only. `damping/` holds only
   the dampings.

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
